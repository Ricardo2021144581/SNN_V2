using UnityEngine;
using System.Reflection;
using System.Text;
using System.Collections.Generic;

public class AgentBodyDebugger : MonoBehaviour
{
    // List of properties that cause "Instantiating" errors in Edit Mode
    private readonly HashSet<string> forbiddenProps = new HashSet<string> { "mesh", "material", "materials" };

    [ContextMenu("Dump Agent Description")]
    public void DumpAgentDescription()
    {
        StringBuilder sb = new StringBuilder();
        sb.AppendLine($"=== Agent Body Description: {gameObject.name} ===");
        sb.AppendLine($"Tag: {gameObject.tag}");
        sb.AppendLine($"Layer: {LayerMask.LayerToName(gameObject.layer)}");
        sb.AppendLine("---");

        foreach (var comp in GetComponents<Component>())
        {
            if (comp == null) continue;
            sb.AppendLine($"Component: {comp.GetType().Name}");

            // 1. Fields
            foreach (var field in comp.GetType().GetFields(BindingFlags.Public | BindingFlags.Instance))
            {
                try { sb.AppendLine($"  - [F] {field.Name}: {field.GetValue(comp)}"); } catch { }
            }

            // 2. Properties (with Safety Checks)
            foreach (var prop in comp.GetType().GetProperties(BindingFlags.Public | BindingFlags.Instance))
            {
                if (!prop.CanRead || prop.GetIndexParameters().Length > 0) continue;

                // SKIP properties that cause leaks
                if (forbiddenProps.Contains(prop.Name)) continue;

                try
                {
                    object val = prop.GetValue(comp, null);
                    if (val != null) sb.AppendLine($"  - [P] {prop.Name}: {val}");
                }
                catch { }
            }
            sb.AppendLine();
        }

        Debug.Log(sb.ToString());
        GUIUtility.systemCopyBuffer = sb.ToString();
        Debug.Log("Full description copied to clipboard!");
    }
}