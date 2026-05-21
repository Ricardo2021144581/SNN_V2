import numpy as np

# ─────────────────────────────────────────────
#  CONSTANTS  (tune these without touching logic)
# ─────────────────────────────────────────────

# STDP timing
STDP_A_PLUS        = 0.01    # Max potentiation per spike pair
STDP_A_MINUS       = 0.012   # Max depression per spike pair (slightly larger → stable)
STDP_TAU_PLUS      = 20      # Potentiation time window (timesteps)
STDP_TAU_MINUS     = 20      # Depression time window (timesteps)

# Plasticity multiplier (synaptic consolidation)
PLASTICITY_DECAY   = 0.99999 # How fast a synapse consolidates (per update)
PLASTICITY_MIN     = 0.01    # Floor — synapses never fully freeze

# Eligibility trace
TRACE_DECAY        = 0.99    # How fast the trace fades between reward signals

# Homeostasis
TARGET_FIRING_RATE = 0.1     # Fraction of timesteps a neuron should fire
HOMEOSTASIS_RATE   = 0.001   # How aggressively threshold adapts
HOMEOSTASIS_EVERY  = 100     # Timesteps between homeostasis updates

# Synaptic scaling
SCALING_EVERY      = 200     # Timesteps between scaling passes
MAX_TOTAL_INPUT    = 5.0     # Max sum of absolute incoming weights per neuron

# Weight bounds
WEIGHT_MAX         = 2.0

# Neurogenesis
CONFIDENCE_THRESHOLD   = 0.2   # Below this → network has no strong opinion
SATURATION_THRESHOLD   = 0.7   # Above this fraction of neurons near max rate → full
REWARD_FAIL_THRESHOLD  = -0.5  # Below this recent avg reward → struggling
NEUROGENESIS_EVERY     = 500   # Timesteps between neurogenesis checks
CLUSTER_SIZE           = 4     # New neurons per spawn event
NEW_NEURON_CONNECTIONS = 5     # How many existing neurons each new neuron connects to
RECENT_REWARD_WINDOW   = 200   # Timesteps to average reward over

# Pruning
PRUNE_EVERY            = 1000  # Timesteps between pruning passes
PRUNE_WEIGHT_THRESHOLD = 0.02  # Synapses weaker than this are candidates
PRUNE_PLASTICITY_MAX   = 0.1   # Only prune old synapses (low plasticity)
PRUNE_INACTIVE_AGE     = 500   # Timesteps since last fire to consider pruning neuron
NEURON_MIN_AGE         = 1000  # Never prune neurons younger than this


# ─────────────────────────────────────────────
#  SYNAPSE
# ─────────────────────────────────────────────

class Synapse:
    def __init__(self, pre_id, post_id, weight):
        self.pre_id      = pre_id
        self.post_id     = post_id
        self.weight      = np.clip(weight, -WEIGHT_MAX, WEIGHT_MAX)
        self.plasticity  = 1.0   # Starts fully plastic, decays toward PLASTICITY_MIN
        self.trace       = 0.0   # Eligibility trace — holds candidate changes for reward gating
        self.last_active = 0     # Timestep this synapse last transmitted a spike


# ─────────────────────────────────────────────
#  NEURON
# ─────────────────────────────────────────────

class Neuron:
    def __init__(self, neuron_id, threshold=1.0, beta=0.9):
        self.id            = neuron_id
        self.voltage       = 0.0
        self.threshold     = threshold
        self.beta          = beta      # Membrane leak rate (0→no memory, 1→no leak)
        self.spiked        = False
        self.last_spike_t  = -9999     # Timestep of most recent spike
        self.spike_count   = 0         # Total spikes fired (for avg rate)
        self.age           = 0         # Timesteps this neuron has existed


# ─────────────────────────────────────────────
#  NOVELTY DETECTOR
#  Uses activation fingerprints to measure
#  how different the current state is from
#  recently visited states.
# ─────────────────────────────────────────────

class NoveltyDetector:
    def __init__(self, memory_size=1000, k_nearest=10):
        self.memory      = []           # Rolling buffer of past fingerprints
        self.memory_size = memory_size
        self.k           = k_nearest
        self.visit_count = {}           # Rough visit counter keyed by quantised state

    def get_novelty(self, firing_rates):
        """
        firing_rates: np.array of per-neuron firing rates (floats 0..1)
        Returns a novelty score in roughly 0..1 range.
        """
        fingerprint = np.array(firing_rates, dtype=np.float32)

        if len(self.memory) < self.k:
            self.memory.append(fingerprint)
            return 1.0  # Everything is novel at the start

        # Euclidean distance to k nearest stored fingerprints
        distances = [np.linalg.norm(fingerprint - m) for m in self.memory]
        distances.sort()
        raw_novelty = float(np.mean(distances[:self.k]))

        # Store and roll buffer
        self.memory.append(fingerprint)
        if len(self.memory) > self.memory_size:
            self.memory.pop(0)

        # Decay reward for repeated visits using a quantised key
        key = tuple((fingerprint * 10).astype(int))  # Coarse bucket
        self.visit_count[key] = self.visit_count.get(key, 0) + 1
        count = self.visit_count[key]

        return raw_novelty / np.sqrt(count)


# ─────────────────────────────────────────────
#  LAYERLESS SNN
# ─────────────────────────────────────────────

class LayerlessSNN:
    def __init__(self, input_size, output_size, audio_size=40):
        """
        input_size  : total encoded input vector size
                      = 128 (vision latent)
                      +   9 (physics: linear_vel×3 + angular_vel×3 + orientation×3)
                      +  40 (audio: mel frequency bins)
                      = 177
        audio_size  : number of mel frequency bins from the audio encoder (default 40)
        output_size : number of action outputs (e.g. 4)

        Input neurons are CONTINUOUS — they never spike or reset.
        Each tick their voltage is set directly to the input value,
        then multiplied by outgoing synapse weights before delivery.
        This preserves full input precision and makes all input
        connection weights learnable via STDP + reward.

        Output neurons are also CONTINUOUS — they accumulate voltage
        and are read as tanh(voltage) rather than spiking.

        Only hidden neurons spike and reset.
        """
        self.input_size  = input_size
        self.output_size = output_size
        self.audio_size  = audio_size
        self.timestep    = 0

        # --- Neuron populations ---
        # Input neurons : indices 0 .. input_size-1
        # Output neurons: indices input_size .. input_size+output_size-1
        # Hidden neurons: appended dynamically
        n_initial = input_size + output_size + 10  # Start with 10 hidden
        self.neurons    = [Neuron(i) for i in range(n_initial)]
        self.input_ids  = list(range(input_size))
        self.output_ids = list(range(input_size, input_size + output_size))

        # Sub-ranges within input_ids for clarity (informational only)
        # [0:128]       vision latent
        # [128:137]     physics
        # [137:177]     audio mel bins
        self.vision_input_ids  = list(range(0, 128))
        self.physics_input_ids = list(range(128, 137))
        self.audio_input_ids   = list(range(137, 137 + audio_size))

        # --- Synapses ---
        self.synapses = []  # List[Synapse]

        # Index: pre_id → list of synapses for fast lookup during propagation
        self._pre_index = {}   # {pre_id: [Synapse, ...]}

        # --- Learning state ---
        self.recent_rewards = []  # Rolling window for neurogenesis trigger
        self.novelty_detector = NoveltyDetector()

        # --- Stats for homeostasis / neurogenesis ---
        self._firing_history = {n.id: 0 for n in self.neurons}  # spike count per neuron


    # ─────────────────────────────────────────
    #  FORWARD PASS
    # ─────────────────────────────────────────

    def forward(self, input_values):
        """
        Run one timestep.
        input_values: list/array of floats, length == input_size
        Returns: list of floats in range -1..1 for each output neuron,
                 computed as tanh(voltage). Positive = excite, negative = inhibit.
                 Output neurons leak each tick but never spike or reset.
                 Their voltage reflects recent input only — not the entire
                 history of the run — preventing tanh saturation and paralysis.
        """
        t = self.timestep

        # 1. Set input neuron voltages directly to input values.
        #    Input neurons are continuous — they do not spike or reset.
        #    Their voltage IS the input signal each tick.
        #    Outgoing synapse weights scale how much of this signal
        #    reaches each downstream hidden neuron.
        for i, val in enumerate(input_values):
            self.neurons[self.input_ids[i]].voltage = float(val)

        # 2. Update each neuron — leak, threshold check, spike.
        #    Input neurons  : continuous, never spike, voltage set externally above.
        #    Output neurons : leak but never spike, voltage read as tanh() below.
        #                     FIX 1: outputs now leak so voltage doesn't saturate tanh.
        #    Hidden neurons : standard LIF — leak, threshold, spike, reset.
        spiking_ids = set()
        for n in self.neurons:
            n.age += 1

            # Input neurons: skip entirely, voltage already set in step 1
            if n.id in self.input_ids:
                n.spiked = False
                continue

            # Apply leak to BOTH hidden and output neurons
            n.voltage *= n.beta

            # Output neurons: leak but do not spike or reset
            if n.id in self.output_ids:
                n.spiked = False
                continue

            # Hidden neurons: spike and reset
            if n.voltage >= n.threshold:
                n.spiked       = True
                n.last_spike_t = t
                n.spike_count += 1
                n.voltage      = 0.0
                spiking_ids.add(n.id)
                self._firing_history[n.id] = self._firing_history.get(n.id, 0) + 1
            else:
                n.spiked = False

        # 3. Event-driven propagation + STDP eligibility trace accumulation.
        #    FIX 3: Use _pre_index to iterate only neurons that transmitted this tick
        #           (input neurons always transmit; hidden neurons only on spike).
        #           This avoids scanning the entire synapse list every timestep.
        #
        #    FIX 2: Immediate Hebbian weight changes removed entirely.
        #           forward() ONLY accumulates eligibility traces.
        #           All weight changes are deferred to apply_reward().
        #           This prevents unsupervised drift from fighting the reward signal.

        # Collect pre-synaptic neurons active this tick
        active_pre_ids = set(self.input_ids)   # Inputs always transmit
        active_pre_ids.update(spiking_ids)     # Hidden neurons that spiked

        for pre_id in active_pre_ids:
            synapses_from_pre = self._pre_index.get(pre_id, [])
            if not synapses_from_pre:
                continue

            pre = self.neurons[pre_id]

            for syn in synapses_from_pre:
                post = self.neurons[syn.post_id]

                # --- Propagate ---
                if pre_id in self.input_ids:
                    # Continuous input: transmit voltage * weight
                    post.voltage   += pre.voltage * syn.weight
                else:
                    # Hidden spike: transmit weight directly
                    post.voltage   += syn.weight
                syn.last_active = t

                # --- STDP eligibility trace (no weight changes here) ---
                if pre_id in self.input_ids:
                    # Input→hidden: simplified correlation trace
                    # Accumulate if post spiked while input was meaningfully active
                    if post.spiked and abs(pre.voltage) > 0.01:
                        syn.trace += STDP_A_PLUS * abs(pre.voltage)
                else:
                    # Hidden→hidden / hidden→output: standard STDP timing
                    delta = 0.0

                    # Pre fired, post fired recently → anti-causal → depression
                    if post.last_spike_t >= 0:
                        dt = t - post.last_spike_t
                        if dt >= 0:
                            delta -= STDP_A_MINUS * np.exp(-dt / STDP_TAU_MINUS)

                    # Post fired, pre fired recently → causal → potentiation
                    if post.spiked and pre.last_spike_t >= 0:
                        dt = t - pre.last_spike_t
                        if dt >= 0:
                            delta += STDP_A_PLUS * np.exp(-dt / STDP_TAU_PLUS)

                    if delta != 0.0:
                        syn.trace += delta

        # Decay all traces every timestep
        for syn in self.synapses:
            syn.trace *= TRACE_DECAY

        # 4. Periodic maintenance
        if t % HOMEOSTASIS_EVERY == 0:
            self._homeostasis()

        if t % SCALING_EVERY == 0:
            self._synaptic_scaling()

        if t % NEUROGENESIS_EVERY == 0 and t > 0:
            self._neurogenesis_check()

        if t % PRUNE_EVERY == 0 and t > 0:
            self._prune()

        self.timestep += 1

        # 5. Read output neurons as continuous tanh(voltage) signals
        return [float(np.tanh(self.neurons[oid].voltage)) for oid in self.output_ids]


    # ─────────────────────────────────────────
    #  REWARD SIGNAL
    #  Called externally by the training loop
    #  whenever a reward/punishment is received.
    # ─────────────────────────────────────────

    def apply_reward(self, reward):
        """
        reward: float, positive = reinforce, negative = suppress
        Commits eligibility traces to actual weight changes.
        """
        self.recent_rewards.append(reward)
        if len(self.recent_rewards) > RECENT_REWARD_WINDOW:
            self.recent_rewards.pop(0)

        for syn in self.synapses:
            if syn.trace == 0.0:
                continue
            change      = reward * syn.trace * syn.plasticity
            syn.weight  = np.clip(syn.weight + change, -WEIGHT_MAX, WEIGHT_MAX)

            # Consolidate: every reward event decays plasticity slightly
            syn.plasticity = max(
                PLASTICITY_MIN,
                syn.plasticity * PLASTICITY_DECAY
            )
            syn.trace = 0.0  # Trace consumed


    # ─────────────────────────────────────────
    #  NOVELTY REWARD
    #  Call this each step to get the intrinsic
    #  curiosity reward, then add it to the
    #  extrinsic reward before calling apply_reward
    # ─────────────────────────────────────────

    def get_novelty_reward(self, novelty_scale=0.05):
        """
        Returns a small positive reward based on how novel the current
        network activation state is.
        """
        rates = [
            self._firing_history.get(n.id, 0) / max(self.timestep, 1)
            for n in self.neurons
        ]
        novelty = self.novelty_detector.get_novelty(rates)
        return novelty_scale * float(np.tanh(novelty))


    # ─────────────────────────────────────────
    #  HOMEOSTASIS
    #  Keeps neurons from going silent or
    #  firing constantly.
    # ─────────────────────────────────────────

    def _homeostasis(self):
        for n in self.neurons:
            if n.age == 0:
                continue
            avg_rate = self._firing_history.get(n.id, 0) / n.age
            if avg_rate > TARGET_FIRING_RATE:
                n.threshold += HOMEOSTASIS_RATE   # Too active → raise bar
            elif avg_rate < TARGET_FIRING_RATE * 0.5:
                n.threshold -= HOMEOSTASIS_RATE   # Too quiet → lower bar
            n.threshold = max(0.1, n.threshold)   # Hard floor


    # ─────────────────────────────────────────
    #  SYNAPTIC SCALING
    #  Prevents runaway excitation by normalising
    #  total incoming weight per neuron.
    # ─────────────────────────────────────────

    def _synaptic_scaling(self):
        # Build incoming weight sum per post neuron
        incoming = {}
        for syn in self.synapses:
            incoming[syn.post_id] = incoming.get(syn.post_id, 0.0) + abs(syn.weight)

        for syn in self.synapses:
            total = incoming.get(syn.post_id, 0.0)
            if total > MAX_TOTAL_INPUT:
                scale       = MAX_TOTAL_INPUT / total
                syn.weight *= scale


    # ─────────────────────────────────────────
    #  NEUROGENESIS
    #  Spawns new neurons when the network is
    #  struggling to represent what it sees.
    # ─────────────────────────────────────────

    def _neurogenesis_check(self):
        # Signal 1: confidence — does any population fire strongly?
        recent_spikes = [n.spiked for n in self.neurons if n.id not in self.input_ids]
        if len(recent_spikes) == 0:
            return
        confidence = sum(recent_spikes) / len(recent_spikes)
        confidence_low = confidence < CONFIDENCE_THRESHOLD

        # Signal 2: saturation — are too many neurons near capacity?
        near_max = sum(
            1 for n in self.neurons
            if n.id not in self.input_ids and n.voltage > n.threshold * 0.8
        )
        saturation = near_max / max(len(self.neurons) - self.input_size, 1)
        network_saturated = saturation > SATURATION_THRESHOLD

        # Signal 3: sustained reward failure
        if len(self.recent_rewards) < 10:
            return
        avg_reward = float(np.mean(self.recent_rewards))
        learning_failing = avg_reward < REWARD_FAIL_THRESHOLD

        if confidence_low and network_saturated and learning_failing:
            self._spawn_cluster()


    def _spawn_cluster(self):
        # Find the most recently active neurons to seed connections
        active = sorted(
            [n for n in self.neurons if n.id not in self.input_ids],
            key=lambda n: n.last_spike_t,
            reverse=True
        )
        seed_neurons = active[:NEW_NEURON_CONNECTIONS] if active else self.neurons[:NEW_NEURON_CONNECTIONS]

        for _ in range(CLUSTER_SIZE):
            new_id = len(self.neurons)

            # Inherit threshold/beta from a nearby active neuron
            template = np.random.choice(seed_neurons) if seed_neurons else self.neurons[0]
            new_neuron = Neuron(
                new_id,
                threshold = template.threshold + np.random.uniform(-0.1, 0.1),
                beta      = np.clip(template.beta + np.random.uniform(-0.05, 0.05), 0.5, 0.99)
            )
            self.neurons.append(new_neuron)
            self._firing_history[new_id] = 0

            # Connect weakly to seed neurons (both directions, fully plastic)
            for seed in seed_neurons:
                # Incoming: seed → new
                self._add_synapse(seed.id, new_id, np.random.uniform(-0.1, 0.1))
                # Outgoing: new → seed (not if seed is input)
                if seed.id not in self.input_ids:
                    self._add_synapse(new_id, seed.id, np.random.uniform(-0.1, 0.1))


    def _add_synapse(self, pre_id, post_id, weight):
        syn = Synapse(pre_id, post_id, weight)
        self.synapses.append(syn)
        if pre_id not in self._pre_index:
            self._pre_index[pre_id] = []
        self._pre_index[pre_id].append(syn)


    # ─────────────────────────────────────────
    #  PRUNING
    #  Removes dead synapses and isolated neurons.
    # ─────────────────────────────────────────

    def _prune(self):
        t = self.timestep

        # --- Synapse pruning ---
        surviving = []
        for syn in self.synapses:
            weight_weak   = abs(syn.weight) < PRUNE_WEIGHT_THRESHOLD
            old_synapse   = syn.plasticity < PRUNE_PLASTICITY_MAX
            long_inactive = (t - syn.last_active) > PRUNE_INACTIVE_AGE

            if weight_weak and old_synapse and long_inactive:
                pass  # Drop it
            else:
                surviving.append(syn)

        self.synapses = surviving

        # Rebuild pre-index after pruning
        self._pre_index = {}
        for syn in self.synapses:
            if syn.pre_id not in self._pre_index:
                self._pre_index[syn.pre_id] = []
            self._pre_index[syn.pre_id].append(syn)

        # --- Neuron pruning ---
        # Collect connection counts
        connected_ids = set()
        for syn in self.synapses:
            connected_ids.add(syn.pre_id)
            connected_ids.add(syn.post_id)

        to_remove = set()
        for n in self.neurons:
            # Never remove input or output neurons
            if n.id in self.input_ids or n.id in self.output_ids:
                continue
            # Never remove young neurons
            if n.age < NEURON_MIN_AGE:
                continue

            never_fires   = (t - n.last_spike_t) > PRUNE_INACTIVE_AGE
            disconnected  = n.id not in connected_ids

            if never_fires and disconnected:
                to_remove.add(n.id)

        if to_remove:
            self.neurons = [n for n in self.neurons if n.id not in to_remove]


    # ─────────────────────────────────────────
    #  UTILITIES
    # ─────────────────────────────────────────

    def reset_voltages(self):
        """Reset membrane voltages and spike states. Does NOT reset weights."""
        for n in self.neurons:
            n.voltage = 0.0
            n.spiked  = False

    def get_stats(self):
        """Returns a dict of useful diagnostics for logging."""
        avg_plasticity = float(np.mean([s.plasticity for s in self.synapses])) if self.synapses else 0.0
        avg_weight     = float(np.mean([abs(s.weight) for s in self.synapses])) if self.synapses else 0.0
        firing_now     = sum(1 for n in self.neurons if n.spiked)
        recent_reward  = float(np.mean(self.recent_rewards)) if self.recent_rewards else 0.0
        return {
            "timestep"        : self.timestep,
            "neuron_count"    : len(self.neurons),
            "synapse_count"   : len(self.synapses),
            "avg_plasticity"  : avg_plasticity,
            "avg_weight"      : avg_weight,
            "firing_now"      : firing_now,
            "recent_reward"   : recent_reward,
        }