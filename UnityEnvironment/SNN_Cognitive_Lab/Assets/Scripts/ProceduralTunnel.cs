using UnityEngine;
using System.Collections.Generic;

[RequireComponent(typeof(MeshFilter), typeof(MeshRenderer), typeof(MeshCollider))]
public class ProceduralTunnel : MonoBehaviour
{
    public List<Vector3> pathPoints = new List<Vector3>();
    public float width = 5f;
    public float height = 5f;
    public Material tunnelMaterial;

    [ContextMenu("Generate Tunnel")]
    public void Generate()
    {
        if (pathPoints.Count < 2) return;

        Mesh mesh = new Mesh();
        List<Vector3> verts = new List<Vector3>();
        List<int> tris = new List<int>();

        for (int i = 0; i < pathPoints.Count; i++)
        {
            Vector3 p = pathPoints[i];
            Quaternion rotation;

            if (i == 0)
            {
                rotation = Quaternion.LookRotation(pathPoints[i + 1] - p);
            }
            else if (i == pathPoints.Count - 1)
            {
                rotation = Quaternion.LookRotation(p - pathPoints[i - 1]);
            }
            else
            {
                // THE HINGE LOGIC:
                // Find the direction from the previous point and to the next
                Vector3 dirIn = (p - pathPoints[i - 1]).normalized;
                Vector3 dirOut = (pathPoints[i + 1] - p).normalized;
                // Bisect the angle (The "Half Angle" hinge)
                rotation = Quaternion.LookRotation((dirIn + dirOut).normalized);
            }

            // Create the ring on the miter plane
            verts.Add(p + (rotation * new Vector3(-width, height, 0))); // 0
            verts.Add(p + (rotation * new Vector3(width, height, 0))); // 1
            verts.Add(p + (rotation * new Vector3(-width, -height, 0))); // 2
            verts.Add(p + (rotation * new Vector3(width, -height, 0))); // 3

            if (i > 0)
            {
                int c = i * 4; int pr = (i - 1) * 4;
                // Quad Stitching (Wound for Inward visibility)
                AddQuad(tris, pr + 0, c + 0, pr + 1, c + 1); // Ceiling
                AddQuad(tris, pr + 2, pr + 3, c + 2, c + 3); // Floor
                AddQuad(tris, pr + 0, pr + 2, c + 0, c + 2); // Left
                AddQuad(tris, pr + 1, c + 1, pr + 3, c + 3); // Right
            }
        }

        mesh.vertices = verts.ToArray();
        mesh.triangles = tris.ToArray();
        mesh.RecalculateNormals();
        GetComponent<MeshFilter>().mesh = mesh;
        GetComponent<MeshCollider>().sharedMesh = mesh;
    }

    void AddQuad(List<int> t, int v1, int v2, int v3, int v4)
    {
        t.Add(v1); t.Add(v2); t.Add(v3);
        t.Add(v2); t.Add(v4); t.Add(v3);
    }

    void SpawnCheckpoints()
    {
        // Delete old ones
        foreach (Transform child in transform) { UnityEditor.EditorApplication.delayCall += () => { if (child) DestroyImmediate(child.gameObject); }; }

        for (int i = 0; i < pathPoints.Count; i++)
        {
            GameObject cp = GameObject.CreatePrimitive(PrimitiveType.Sphere);
            cp.name = "Checkpoint_" + i;
            cp.transform.position = pathPoints[i];
            cp.transform.SetParent(this.transform);
            cp.GetComponent<SphereCollider>().isTrigger = true;
            cp.GetComponent<MeshRenderer>().enabled = false;

            RewardObject ro = cp.AddComponent<RewardObject>();
            // Use Tag to find agent in procedural scene
            GameObject agent = GameObject.FindGameObjectWithTag("Player");
            if (agent != null) ro.agentTransform = agent.transform;
        }
    }

    public void CreateRandomPath(int length)
    {
        pathPoints.Clear();
        Vector3 currentPos = Vector3.zero;
        pathPoints.Add(currentPos);

        for (int i = 0; i < length; i++)
        {
            // Randomly move forward, up/down (slope), and left/right (turn)
            currentPos += new Vector3(
                Random.Range(-5f, 5f), // Turn
                Random.Range(-2f, 2f), // Slope
                10f                    // Forward distance
            );
            pathPoints.Add(currentPos);
        }
        Generate(); // Call the mesh generation logic
    }
}