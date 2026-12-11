using System.Collections.Generic;
using UnityEngine;

// Occupancy grid over one arena (local coordinates 0..size on x and z).
// Provides A* paths, a geodesic distance field to the goal (Dijkstra), and free-cell sampling.
public class GridPlanner
{
    public readonly float cell;
    public readonly int n;
    public readonly float size;
    public readonly bool[] blocked;

    static readonly int[] DX = { 1, -1, 0, 0, 1, 1, -1, -1 };
    static readonly int[] DZ = { 0, 0, 1, -1, 1, -1, 1, -1 };
    static readonly float[] COST = { 1f, 1f, 1f, 1f, 1.41421356f, 1.41421356f, 1.41421356f, 1.41421356f };

    public GridPlanner(float size, float cell, List<Rect> shelves, float inflate)
    {
        this.size = size;
        this.cell = cell;
        n = Mathf.CeilToInt(size / cell);
        blocked = new bool[n * n];
        for (int ix = 0; ix < n; ix++)
        for (int iz = 0; iz < n; iz++)
        {
            Vector2 c = Center(ix, iz);
            bool b = c.x < inflate || c.y < inflate || c.x > size - inflate || c.y > size - inflate;
            if (!b)
                foreach (var r in shelves)
                    if (c.x > r.xMin - inflate && c.x < r.xMax + inflate && c.y > r.yMin - inflate && c.y < r.yMax + inflate) { b = true; break; }
            blocked[ix * n + iz] = b;
        }
    }

    public Vector2 Center(int ix, int iz) => new Vector2((ix + 0.5f) * cell, (iz + 0.5f) * cell);
    public int Index(int ix, int iz) => ix * n + iz;
    public bool InBounds(int ix, int iz) => ix >= 0 && iz >= 0 && ix < n && iz < n;

    public void CellOf(Vector2 p, out int ix, out int iz)
    {
        ix = Mathf.Clamp((int)(p.x / cell), 0, n - 1);
        iz = Mathf.Clamp((int)(p.y / cell), 0, n - 1);
    }

    public bool IsFree(Vector2 p)
    {
        CellOf(p, out int ix, out int iz);
        return !blocked[Index(ix, iz)];
    }

    // Nearest free cell to p (used when a point sits inside the inflated margin).
    public int NearestFreeIndex(Vector2 p)
    {
        CellOf(p, out int cx, out int cz);
        if (!blocked[Index(cx, cz)]) return Index(cx, cz);
        for (int r = 1; r < n; r++)
            for (int dx = -r; dx <= r; dx++)
            for (int dz = -r; dz <= r; dz++)
            {
                if (Mathf.Abs(dx) != r && Mathf.Abs(dz) != r) continue;
                int x = cx + dx, z = cz + dz;
                if (InBounds(x, z) && !blocked[Index(x, z)]) return Index(x, z);
            }
        return Index(cx, cz);
    }

    // Dijkstra distance (metres) from every free cell to the goal.
    public float[] DistanceField(Vector2 goal)
    {
        var dist = new float[n * n];
        for (int i = 0; i < dist.Length; i++) dist[i] = float.PositiveInfinity;
        int g = NearestFreeIndex(goal);
        dist[g] = 0f;
        var open = new SortedSet<(float, int)>();
        open.Add((0f, g));
        while (open.Count > 0)
        {
            var top = open.Min;
            open.Remove(top);
            int cur = top.Item2;
            if (top.Item1 > dist[cur]) continue;
            int ix = cur / n, iz = cur % n;
            for (int k = 0; k < 8; k++)
            {
                int x = ix + DX[k], z = iz + DZ[k];
                if (!InBounds(x, z)) continue;
                int ni = Index(x, z);
                if (blocked[ni]) continue;
                if (k >= 4 && (blocked[Index(ix + DX[k], iz)] || blocked[Index(ix, iz + DZ[k])])) continue; // no corner cutting
                float nd = dist[cur] + COST[k] * cell;
                if (nd < dist[ni])
                {
                    if (!float.IsInfinity(dist[ni])) open.Remove((dist[ni], ni));
                    dist[ni] = nd;
                    open.Add((nd, ni));
                }
            }
        }
        return dist;
    }

    public float Lookup(float[] field, Vector2 p)
    {
        CellOf(p, out int ix, out int iz);
        int i = Index(ix, iz);
        if (blocked[i]) i = NearestFreeIndex(p);
        return field[i];
    }

    // Follows the distance field downhill from p for `steps` cells and returns the point reached.
    public Vector2 Downhill(float[] field, Vector2 p, int steps)
    {
        int cur = blocked[IndexOf(p)] ? NearestFreeIndex(p) : IndexOf(p);
        for (int s = 0; s < steps; s++)
        {
            int ix = cur / n, iz = cur % n, best = cur;
            float bestD = field[cur];
            for (int k = 0; k < 8; k++)
            {
                int x = ix + DX[k], z = iz + DZ[k];
                if (!InBounds(x, z)) continue;
                int ni = Index(x, z);
                if (blocked[ni]) continue;
                if (k >= 4 && (blocked[Index(ix + DX[k], iz)] || blocked[Index(ix, iz + DZ[k])])) continue;
                if (field[ni] < bestD) { bestD = field[ni]; best = ni; }
            }
            if (best == cur) break;
            cur = best;
        }
        return Center(cur / n, cur % n);
    }

    int IndexOf(Vector2 p) { CellOf(p, out int ix, out int iz); return Index(ix, iz); }

    // A* path as a list of cell centres (start excluded, goal included). Empty if unreachable.
    public List<Vector2> AStar(Vector2 start, Vector2 goal)
    {
        int s = NearestFreeIndex(start), g = NearestFreeIndex(goal);
        var path = new List<Vector2>();
        if (s == g) { path.Add(goal); return path; }
        var gScore = new Dictionary<int, float> { [s] = 0f };
        var came = new Dictionary<int, int>();
        var open = new SortedSet<(float, int)> { (0f, s) };
        Vector2 gp = Center(g / n, g % n);
        while (open.Count > 0)
        {
            var top = open.Min;
            open.Remove(top);
            int cur = top.Item2;
            if (cur == g) break;
            int ix = cur / n, iz = cur % n;
            for (int k = 0; k < 8; k++)
            {
                int x = ix + DX[k], z = iz + DZ[k];
                if (!InBounds(x, z)) continue;
                int ni = Index(x, z);
                if (blocked[ni]) continue;
                if (k >= 4 && (blocked[Index(ix + DX[k], iz)] || blocked[Index(ix, iz + DZ[k])])) continue;
                float tentative = gScore[cur] + COST[k] * cell;
                if (!gScore.TryGetValue(ni, out float old) || tentative < old)
                {
                    if (gScore.ContainsKey(ni)) open.Remove((old + Vector2.Distance(Center(x, z), gp), ni));
                    gScore[ni] = tentative;
                    came[ni] = cur;
                    open.Add((tentative + Vector2.Distance(Center(x, z), gp), ni));
                }
            }
        }
        if (!came.ContainsKey(g)) return path;
        int c = g;
        while (c != s) { path.Add(Center(c / n, c % n)); c = came[c]; }
        path.Reverse();
        path[path.Count - 1] = goal;
        return path;
    }

    public Vector2 RandomFree(System.Random rng, float margin)
    {
        for (int t = 0; t < 2000; t++)
        {
            var p = new Vector2((float)(margin + rng.NextDouble() * (size - 2 * margin)), (float)(margin + rng.NextDouble() * (size - 2 * margin)));
            if (IsFree(p)) return p;
        }
        return new Vector2(size / 2, size / 2);
    }
}
