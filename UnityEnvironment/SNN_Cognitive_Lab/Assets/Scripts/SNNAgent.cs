using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;
using UnityEngine;
using UnityEngine.InputSystem;

public class SNNAgent : Agent
{
    private Rigidbody rb;
    public Camera visionCamera;

    // Reads raw audio samples each decision step.
    // Assign in Inspector — should be on the same GameObject as AudioListener.
    public AudioSensorComponent audioSensor;

    // Set by the active RewardObject so we can send distance as an observation.
    // RewardObject calls agent.SetGoalDistance() each Update().
    [HideInInspector] public float currentGoalDistance = 0f;

    public override void Initialize()
    {
        rb = GetComponent<Rigidbody>();

        // Auto-find AudioSensorComponent if not assigned in Inspector
        if (audioSensor == null)
            audioSensor = GetComponentInChildren<AudioSensorComponent>();
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        // obs[0] — Camera, handled automatically by CameraSensorComponent
        // obs[1] — Physics (9 floats)
        // obs[2] — Audio (1024 floats, raw PCM samples)
        // obs[3] — Goal distance (1 float, reward shaping only)

        // 1. Linear velocity (3)
        sensor.AddObservation(rb.linearVelocity);

        // 2. Angular velocity (3)
        sensor.AddObservation(rb.angularVelocity);

        // 3. Orientation — euler angles normalised to 0..1 (3)
        //    eulerAngles returns 0..360 per axis.
        //    Dividing by 360 gives the SNN a consistent 0..1 float.
        Vector3 euler = transform.eulerAngles;
        sensor.AddObservation(euler.x / 360f);   // Pitch
        sensor.AddObservation(euler.y / 360f);   // Yaw
        sensor.AddObservation(euler.z / 360f);   // Roll

        // obs[2] — Audio (1024 raw PCM samples)
        //    Python's AudioEncoder converts these to 40 mel bins before the SNN.
        //    If no audio sensor is attached, send silence.
        if (audioSensor != null)
        {
            float[] samples = audioSensor.GetSnapshot();
            foreach (float s in samples)
                sensor.AddObservation(s);
        }
        else
        {
            for (int i = 0; i < 1024; i++)
                sensor.AddObservation(0f);
        }

        // obs[3] — Goal distance (1 float)
        //    Python computes distance delta reward from this each step.
        //    Never fed into the SNN directly.
        sensor.AddObservation(currentGoalDistance);
    }

    // Called by the active RewardObject every Update()
    public void SetGoalDistance(float distance)
    {
        currentGoalDistance = distance;
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        float pitch = actions.ContinuousActions[0]; // X rotation
        float yaw = actions.ContinuousActions[1]; // Y rotation
        float roll = actions.ContinuousActions[2]; // Z rotation
        float thrust = actions.ContinuousActions[3];

        // Apply rotations
        rb.AddRelativeTorque(new Vector3(pitch, yaw, roll) * 50f);

        // Apply thrust along local forward axis
        rb.AddRelativeForce(Vector3.forward * thrust * 25f);
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = actionsOut.ContinuousActions;
        if (Keyboard.current != null)
        {
            a[0] = Keyboard.current.wKey.isPressed ? 1f : (Keyboard.current.sKey.isPressed ? -1f : 0f);
            a[1] = Keyboard.current.dKey.isPressed ? 1f : (Keyboard.current.aKey.isPressed ? -1f : 0f);
            a[2] = Keyboard.current.qKey.isPressed ? 1f : (Keyboard.current.eKey.isPressed ? -1f : 0f);
            a[3] = Keyboard.current.spaceKey.isPressed ? 1f : (Keyboard.current.leftShiftKey.isPressed ? -1f : 0f);
        }
    }

    void FixedUpdate()
    {
        // Hard speed cap
        float maxSpeed = 5f;
        if (rb.linearVelocity.magnitude > maxSpeed)
            rb.linearVelocity = rb.linearVelocity.normalized * maxSpeed;
    }
}