import pickle
import torch
import torch.optim as optim
import numpy as np
from mlagents_envs.environment import UnityEnvironment
from mlagents_envs.base_env import ActionTuple
from LayerlessSNN import LayerlessSNN
from VisionCompressor import VisionCompressor

# ─────────────────────────────────────────────
#  CONSTANTS
# ─────────────────────────────────────────────

# Input sizes
VISION_LATENT_SIZE = 128  # VisionCompressor encoder output
PHYSICS_SIZE       = 9    # linear_vel(3) + angular_vel(3) + orientation(3)
AUDIO_SIZE         = 40   # Mel frequency bins per tick
TOTAL_INPUT_SIZE   = VISION_LATENT_SIZE + PHYSICS_SIZE + AUDIO_SIZE  # 177

# Reward shaping
DISTANCE_REWARD_SCALE = 0.1   # Multiplier on distance delta
NOVELTY_SCALE         = 0.05  # Weight of curiosity reward

# VisionCompressor autoencoder training
VISION_LR             = 1e-4  # Learning rate for autoencoder
VISION_TRAIN_EVERY    = 10    # Train compressor every N steps
VISION_BUFFER_SIZE    = 2000  # FIX 6: Large buffer so random batches are decorrelated
VISION_BATCH_SIZE     = 64    # Frames sampled randomly from buffer each train step

# Autosave
SAVE_EVERY_STEPS      = 5000
SAVE_PATH             = "brain_checkpoint.pkl"
COMPRESSOR_SAVE_PATH  = "compressor_checkpoint.pt"

# Logging
LOG_EVERY_STEPS       = 100


# ─────────────────────────────────────────────
#  AUDIO ENCODER
#  Converts raw per-tick audio samples into
#  mel frequency bin magnitudes.
#  Runs in Python — Unity sends raw samples.
# ─────────────────────────────────────────────

class AudioEncoder:
    """
    Converts a buffer of raw audio samples into a fixed-size
    mel-frequency magnitude vector for the current tick.

    Unity sends the most recent audio_window samples each step.
    We apply an FFT and map to mel bins to get a frequency snapshot
    that captures phoneme-level speech information.
    """

    def __init__(self, sample_rate=22050, n_mels=40, audio_window=1024):
        self.sample_rate  = sample_rate
        self.n_mels       = n_mels
        self.audio_window = audio_window
        self.filterbank   = self._build_mel_filterbank()

    def _build_mel_filterbank(self):
        fft_bins   = self.audio_window // 2 + 1
        mel_min    = self._hz_to_mel(80.0)
        mel_max    = self._hz_to_mel(8000.0)
        mel_points = np.linspace(mel_min, mel_max, self.n_mels + 2)
        hz_points  = np.array([self._mel_to_hz(m) for m in mel_points])
        bin_points = np.floor(
            (self.audio_window + 1) * hz_points / self.sample_rate
        ).astype(int)

        filterbank = np.zeros((self.n_mels, fft_bins))
        for m in range(1, self.n_mels + 1):
            f_left   = bin_points[m - 1]
            f_center = bin_points[m]
            f_right  = bin_points[m + 1]
            for k in range(f_left, f_center):
                if f_center - f_left > 0:
                    filterbank[m - 1, k] = (k - f_left) / (f_center - f_left)
            for k in range(f_center, f_right):
                if f_right - f_center > 0:
                    filterbank[m - 1, k] = (f_right - k) / (f_right - f_center)
        return filterbank

    def _hz_to_mel(self, hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def _mel_to_hz(self, mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    def encode(self, samples):
        """
        samples: np.array of floats, length == audio_window
                 Raw audio amplitude values normalised to -1..1
        Returns: np.array of shape (n_mels,), values in 0..1
        """
        if len(samples) < self.audio_window:
            samples = np.pad(samples, (self.audio_window - len(samples), 0))

        windowed   = samples[-self.audio_window:] * np.hanning(self.audio_window)
        spectrum   = np.abs(np.fft.rfft(windowed))
        mel_energy = np.dot(self.filterbank, spectrum)
        mel_energy = np.log1p(mel_energy)

        # FIX 5: Only normalise if signal exceeds noise floor.
        # Without this threshold, pure silence (near-zero floats) gets scaled
        # up to a maximum of 1.0 — a false "white noise blast" every quiet tick.
        max_val = mel_energy.max()
        if max_val > 1e-4:
            mel_energy /= max_val
        else:
            mel_energy = np.zeros_like(mel_energy)  # True silence → all zeros

        return mel_energy.astype(np.float32)


# ─────────────────────────────────────────────
#  TRAINING MANAGER
# ─────────────────────────────────────────────

class TrainingManager:
    def __init__(self):
        # ── Vision ───────────────────────────
        self.compressor      = VisionCompressor()
        self.compressor_opt  = optim.Adam(self.compressor.parameters(), lr=VISION_LR)
        self._vision_buffer  = []

        # ── Audio ────────────────────────────
        self.audio_encoder   = AudioEncoder(n_mels=AUDIO_SIZE)

        # ── Brain ────────────────────────────
        # 128 (vision latent) + 9 (physics) + 40 (audio) = 177 inputs, 4 outputs
        # FIX 4: This brain is shared state — eligibility traces are global.
        #        Unity MUST be set to exactly 1 active agent (Max Agents = 1
        #        in BehaviorParameters) or traces from different agents will
        #        overwrite each other, corrupting credit assignment entirely.
        self.brain = LayerlessSNN(
            input_size  = TOTAL_INPUT_SIZE,
            output_size = 4,
            audio_size  = AUDIO_SIZE
        )

        # ── Unity ────────────────────────────
        print("Waiting for Unity environment...")
        self.env = UnityEnvironment(file_name=None)
        self.env.reset()
        self.behavior_name = list(self.env.behavior_specs)[0]
        print(f"Connected. Behavior: {self.behavior_name}")

        # ── State ────────────────────────────
        self._prev_distance = {}
        self.total_steps    = 0


    # ─────────────────────────────────────────
    #  MAIN TRAINING LOOP
    # ─────────────────────────────────────────

    def run(self):
        print("Training started. Press Ctrl+C to stop and save.\n")
        try:
            while True:
                self._step()
        except KeyboardInterrupt:
            print("\nTraining interrupted by user.")
        finally:
            self.save(SAVE_PATH)
            torch.save(self.compressor.state_dict(), COMPRESSOR_SAVE_PATH)
            print(f"Brain saved to {SAVE_PATH}")
            print(f"Compressor saved to {COMPRESSOR_SAVE_PATH}")
            self.env.close()


    # ─────────────────────────────────────────
    #  SINGLE ENVIRONMENT STEP
    # ─────────────────────────────────────────

    def _step(self):
        decision_steps, terminal_steps = self.env.get_steps(self.behavior_name)

        # --- Terminal agents ---
        for agent_id in terminal_steps.agent_id:
            idx             = list(terminal_steps.agent_id).index(agent_id)
            terminal_reward = float(terminal_steps.reward[idx])
            novelty         = self.brain.get_novelty_reward(NOVELTY_SCALE)
            self.brain.apply_reward(terminal_reward + novelty)
            self.brain.reset_voltages()
            self._prev_distance.pop(agent_id, None)

        # --- Decision agents ---
        if len(decision_steps) > 0:
            actions_list = []

            for i, agent_id in enumerate(decision_steps.agent_id):

                # 1. Vision → latent (128,)
                raw_frame = decision_steps.obs[0][i]
                # Reshape to (1, 3, 80, 80) regardless of incoming order.
                # raw_frame has 3*80*80 = 19200 values — just reshape directly.
                vis_tensor = torch.from_numpy(
                    raw_frame.reshape(3, 80, 80)
                ).unsqueeze(0).contiguous().float()   # (1, 3, 80, 80)
                latent_vision = self.compressor.encode(vis_tensor).detach().numpy()[0]

                # Buffer for autoencoder training
                self._vision_buffer.append(vis_tensor)
                if len(self._vision_buffer) > VISION_BUFFER_SIZE:
                    self._vision_buffer.pop(0)

                # 2. Split the flat vector observation (obs[1]) into its components.
                #    ML-Agents concatenates all vector obs into one flat array:
                #    [physics(9), audio(1024), goal_distance(1)] = 1034 floats
                flat_obs    = decision_steps.obs[1][i].astype(np.float32)
                physics_obs = flat_obs[0:9]
                raw_audio   = flat_obs[9:9+1024]
                goal_dist   = float(flat_obs[9+1024]) if len(flat_obs) >= 9+1024+1 else None

                # 3. Encode audio samples → mel bins (40,)
                audio_obs   = self.audio_encoder.encode(raw_audio)

                # 5. Full SNN input: vision(128) + physics(9) + audio(40) = 177
                full_input = np.concatenate([latent_vision, physics_obs, audio_obs])

                # 6. SNN forward pass → continuous actions in -1..1
                actions = self.brain.forward(full_input)

                # 7. Shaped reward + novelty → apply to brain
                shaped  = self._compute_shaped_reward(agent_id, goal_dist)
                novelty = self.brain.get_novelty_reward(NOVELTY_SCALE)
                self.brain.apply_reward(shaped + novelty)

                actions_list.append(np.array(actions, dtype=np.float32))

            self.env.set_actions(
                self.behavior_name,
                ActionTuple(continuous=np.array(actions_list, dtype=np.float32))
            )

        self.env.step()
        self.total_steps += 1

        # --- Train VisionCompressor (autoencoder) ---
        if self.total_steps % VISION_TRAIN_EVERY == 0:
            self._train_compressor()

        # --- Logging ---
        if self.total_steps % LOG_EVERY_STEPS == 0:
            self._log()

        # --- Autosave ---
        if self.total_steps % SAVE_EVERY_STEPS == 0:
            self.save(SAVE_PATH)
            torch.save(self.compressor.state_dict(), COMPRESSOR_SAVE_PATH)
            print(f"[Step {self.total_steps}] Autosaved.")


    # ─────────────────────────────────────────
    #  VISION COMPRESSOR TRAINING
    # ─────────────────────────────────────────

    def _train_compressor(self):
        if len(self._vision_buffer) < VISION_BATCH_SIZE:
            return

        # FIX 6: Sample randomly from the full buffer rather than using all
        # sequential frames. Sequential frames are nearly identical (same room,
        # same angle) which causes the autoencoder loss to oscillate on a
        # highly correlated batch. Random sampling decorrelates the batch.
        indices = np.random.choice(len(self._vision_buffer), VISION_BATCH_SIZE, replace=False)
        batch   = torch.cat([self._vision_buffer[i] for i in indices], dim=0)

        self.compressor_opt.zero_grad()
        latent, recon = self.compressor(batch)
        loss          = self.compressor.reconstruction_loss(batch, recon)
        loss.backward()
        self.compressor_opt.step()


    # ─────────────────────────────────────────
    #  SHAPED REWARD
    # ─────────────────────────────────────────

    def _compute_shaped_reward(self, agent_id, current_distance):
        if current_distance is None:
            return 0.0
        current_distance = float(current_distance)
        if agent_id not in self._prev_distance:
            self._prev_distance[agent_id] = current_distance
            return 0.0
        prev  = self._prev_distance[agent_id]
        delta = prev - current_distance  # Positive = closer, negative = farther
        self._prev_distance[agent_id] = current_distance
        return delta * DISTANCE_REWARD_SCALE


    # ─────────────────────────────────────────
    #  SAVE / LOAD
    # ─────────────────────────────────────────

    def save(self, path=SAVE_PATH):
        with open(path, "wb") as f:
            pickle.dump(self.brain, f)

    def load(self, path=SAVE_PATH, compressor_path=COMPRESSOR_SAVE_PATH):
        with open(path, "rb") as f:
            self.brain = pickle.load(f)
        if compressor_path:
            self.compressor.load_state_dict(torch.load(compressor_path))
        print(f"Brain loaded from {path}")
        print(f"Compressor loaded from {compressor_path}")


    # ─────────────────────────────────────────
    #  LOGGING
    # ─────────────────────────────────────────

    def _log(self):
        stats = self.brain.get_stats()
        print(
            f"[Step {self.total_steps:>7}] "
            f"Neurons: {stats['neuron_count']:>4} | "
            f"Synapses: {stats['synapse_count']:>5} | "
            f"Firing: {stats['firing_now']:>3} | "
            f"Plasticity: {stats['avg_plasticity']:.4f} | "
            f"|Weight|: {stats['avg_weight']:.4f} | "
            f"Reward: {stats['recent_reward']:>+.4f}"
        )


# ─────────────────────────────────────────────
#  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    manager = TrainingManager()

    # To resume from a checkpoint, uncomment:
    # manager.load("brain_checkpoint.pkl", "compressor_checkpoint.pt")

    manager.run()