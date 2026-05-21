using UnityEngine;

public class RewardObject : MonoBehaviour
{
    public Transform agentTransform;
    private SNNAgent agentScript;
    private bool isActive = true;

    void OnEnable()
    {
        isActive = true;
        if (agentTransform != null)
            agentScript = agentTransform.GetComponent<SNNAgent>();
    }

    void Update()
    {
        if (!isActive || agentTransform == null || agentScript == null) return;

        float currentDist = Vector3.Distance(transform.position, agentTransform.position);

        // Always update the agent's goal distance observation.
        // Python reads this each step to compute the shaped reward delta.
        agentScript.SetGoalDistance(currentDist);

        // NOTE: We no longer give shaped rewards from C# at all.
        // The distance delta reward/punishment is computed entirely in
        // TrainingManager.py using the goal distance observation above.
        // This keeps all learning logic on the Python side.
    }

    private void OnTriggerEnter(Collider other)
    {
        if (!isActive || other.transform != agentTransform) return;

        agentScript.AddReward(1.0f);
        isActive = false;

        // End the episode so Python receives a terminal step and
        // the agent resets. Without this Python times out waiting
        // for the next decision request.
        agentScript.EndEpisode();
    }
}