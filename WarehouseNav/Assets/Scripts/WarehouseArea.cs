using System.Collections.Generic;
using UnityEngine;

public enum Personality { Polite = 0, Oblivious = 1, Blocker = 2 }

// One scripted robot sharing the floor with the learning agent.
public class OtherRobot
{
    public Personality type;
    public Vector2 pos, vel;
    public float speed;
    public int blockSteps, coolSteps; // blocker: time spent blocking / waiting before it may block again
    public List<Vector2> path = new List<Vector2>();
    public int pathIdx;
    public Transform tf;
    public Renderer body;
}

// One warehouse arena: layout generation, scripted robots, goal, teacher policy and labels.
// All motion is simulated kinematically in 2D (x, z); transforms only mirror the state for rendering.
public class WarehouseArea : MonoBehaviour
{
    public const float RobotRadius = 0.35f;
    public const float AgentRadius = 0.35f;
    public const float Dt = 0.1f;
    public const int MaxRobots = 12;

    public int areaIndex;
    public float size = 20f;
    public Vector3 origin;
    public System.Random rng;

    public readonly List<Rect> shelves = new List<Rect>();
    public GridPlanner grid;
    public float[] goalField;
    public Vector2 goal;
    public readonly List<OtherRobot> robots = new List<OtherRobot>();
    public bool colorCoded;

    // visuals
    Transform floorTf, goalTf, arrowTf;
    Renderer floorR;
    readonly List<Transform> wallTfs = new List<Transform>();
    readonly List<Transform> shelfTfs = new List<Transform>();
    readonly List<OtherRobot> robotPool = new List<OtherRobot>();
    static Material MakeMat(Color c) { var m = new Material(Shader.Find("Unlit/Color")); m.color = c; return m; }
    public static readonly Color ShelfColor = new Color(0.42f, 0.44f, 0.48f);
    public static readonly Color OrangeColor = new Color(1.0f, 0.55f, 0.1f);
    public static readonly Color PoliteColor = new Color(0.2f, 0.45f, 1.0f);
    public static readonly Color BlockerColor = new Color(0.85f, 0.1f, 0.75f);
    Material shelfMat, wallMat;

    public void Build(int index, Vector3 originWorld, int seed)
    {
        areaIndex = index;
        origin = originWorld;
        rng = new System.Random(seed);
        layoutSeed = seed;
        shelfMat = MakeMat(ShelfColor);
        wallMat = MakeMat(new Color(0.25f, 0.27f, 0.3f));

        var floor = GameObject.CreatePrimitive(PrimitiveType.Cube);
        floor.name = "Floor"; floor.transform.SetParent(transform);
        Object.Destroy(floor.GetComponent<Collider>());
        floorTf = floor.transform; floorR = floor.GetComponent<Renderer>();
        floorR.material = MakeMat(new Color(0.86f, 0.86f, 0.84f));

        for (int i = 0; i < 4; i++)
        {
            var w = GameObject.CreatePrimitive(PrimitiveType.Cube);
            w.name = "Wall"; w.tag = "Shelf"; w.transform.SetParent(transform);
            w.GetComponent<Renderer>().material = wallMat;
            wallTfs.Add(w.transform);
        }
        for (int i = 0; i < 24; i++)
        {
            var s = GameObject.CreatePrimitive(PrimitiveType.Cube);
            s.name = "Shelf"; s.tag = "Shelf"; s.transform.SetParent(transform);
            s.GetComponent<Renderer>().material = shelfMat;
            s.SetActive(false);
            shelfTfs.Add(s.transform);
        }
        var g = GameObject.CreatePrimitive(PrimitiveType.Cube);
        g.name = "Goal"; g.transform.SetParent(transform);
        Object.Destroy(g.GetComponent<Collider>());
        g.GetComponent<Renderer>().material = MakeMat(new Color(0.15f, 0.75f, 0.3f));
        g.transform.localScale = new Vector3(1.2f, 0.06f, 1.2f);
        goalTf = g.transform;

        var a = GameObject.CreatePrimitive(PrimitiveType.Sphere);
        a.name = "GoalArrow"; a.transform.SetParent(transform);
        Object.Destroy(a.GetComponent<Collider>());
        a.GetComponent<Renderer>().material = MakeMat(new Color(0.15f, 0.9f, 0.3f));
        a.transform.localScale = new Vector3(0.7f, 0.1f, 0.7f);
        a.layer = 8; // hidden from the overview camera
        arrowTf = a.transform;

        for (int i = 0; i < MaxRobots; i++)
        {
            var r = new OtherRobot();
            var body = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
            body.name = "Robot"; body.tag = "Robot"; body.transform.SetParent(transform);
            body.transform.localScale = new Vector3(RobotRadius * 2, 0.5f, RobotRadius * 2);
            r.body = body.GetComponent<Renderer>();
            r.body.material = MakeMat(OrangeColor);
            var nose = GameObject.CreatePrimitive(PrimitiveType.Cube);
            Object.Destroy(nose.GetComponent<Collider>());
            nose.transform.SetParent(body.transform);
            nose.transform.localPosition = new Vector3(0, 0.6f, 0.32f);
            nose.transform.localScale = new Vector3(0.3f, 0.3f, 0.35f);
            nose.GetComponent<Renderer>().material = MakeMat(Color.white);
            r.tf = body.transform;
            body.SetActive(false);
            robotPool.Add(r);
        }
    }

    public Vector3 World(Vector2 p, float y) => origin + new Vector3(p.x, y, p.y);

    int layoutSeed, episodeIndex;

    // Generates a new random layout, goal, agent start and robots. Returns agent start pose.
    // The layout of episode k in arena i depends only on (seed, i, k), so every controller evaluated with the
    // same seed sees exactly the same maps (paired comparison). Robot motion uses the separate `rng` stream.
    public void ResetLayout(float arenaSize, int numRobots, bool colorCoded, out Vector2 agentStart, out float agentTheta)
    {
        var dynamicsRng = rng;
        rng = new System.Random(layoutSeed * 31 + episodeIndex * 7919 + 17);
        episodeIndex++;
        try { ResetLayoutInner(arenaSize, numRobots, colorCoded, out agentStart, out agentTheta); }
        finally { rng = dynamicsRng; }
    }

    // Length of the shortest any-angle path for the agent's disc (radius 0.35 m) from p to the goal region
    // (0.8 m radius): grid route from the distance field, then string-pulled with exact line-of-sight checks.
    public float ShortestPathLength(Vector2 p)
    {
        var pts = new List<Vector2> { p };
        Vector2 cur = p;
        for (int i = 0; i < 400; i++)
        {
            Vector2 next = grid.Downhill(goalField, cur, 1);
            if ((next - cur).sqrMagnitude < 1e-6f) break;
            pts.Add(next); cur = next;
        }
        pts.Add(goal);
        float len = 0f;
        int a = 0;
        while (a < pts.Count - 1)
        {
            int b = pts.Count - 1;
            while (b > a + 1 && !LineOfSight(pts[a], pts[b])) b--;
            len += Vector2.Distance(pts[a], pts[b]);
            a = b;
        }
        return Mathf.Max(0f, len - 0.8f);
    }

    bool LineOfSight(Vector2 a, Vector2 b)
    {
        int steps = Mathf.CeilToInt(Vector2.Distance(a, b) / 0.1f);
        for (int i = 0; i <= steps; i++)
            if (CircleHitsStatic(Vector2.Lerp(a, b, i / (float)Mathf.Max(1, steps)), AgentRadius)) return false;
        return true;
    }

    void ResetLayoutInner(float arenaSize, int numRobots, bool colorCoded, out Vector2 agentStart, out float agentTheta)
    {
        size = arenaSize;
        this.colorCoded = colorCoded;
        floorTf.position = World(new Vector2(size / 2, size / 2), -0.05f);
        floorTf.localScale = new Vector3(size, 0.1f, size);
        float tint = (float)(rng.NextDouble() * 0.08 - 0.04);
        floorR.material.color = new Color(0.86f + tint, 0.86f + tint, 0.84f + tint);
        // walls
        wallTfs[0].position = World(new Vector2(size / 2, -0.25f), 0.5f); wallTfs[0].localScale = new Vector3(size + 1, 1, 0.5f);
        wallTfs[1].position = World(new Vector2(size / 2, size + 0.25f), 0.5f); wallTfs[1].localScale = new Vector3(size + 1, 1, 0.5f);
        wallTfs[2].position = World(new Vector2(-0.25f, size / 2), 0.5f); wallTfs[2].localScale = new Vector3(0.5f, 1, size + 1);
        wallTfs[3].position = World(new Vector2(size + 0.25f, size / 2), 0.5f); wallTfs[3].localScale = new Vector3(0.5f, 1, size + 1);

        for (int attempt = 0; attempt < 50; attempt++)
        {
            GenerateShelves();
            grid = new GridPlanner(size, 0.5f, shelves, AgentRadius + 0.15f);
            agentStart = grid.RandomFree(rng, 1.0f);
            float minGoal = size * 0.25f, maxGoal = size * 0.95f;
            bool ok = false;
            for (int t = 0; t < 200 && !ok; t++)
            {
                goal = grid.RandomFree(rng, 1.0f);
                goalField = grid.DistanceField(goal);
                float d = grid.Lookup(goalField, agentStart);
                ok = !float.IsInfinity(d) && d >= minGoal && d <= maxGoal;
            }
            if (!ok) continue;
            agentTheta = (float)(rng.NextDouble() * Mathf.PI * 2);
            goalTf.position = World(goal, 0.03f);
            SpawnRobots(numRobots, agentStart);
            return;
        }
        // fallback: open arena
        shelves.Clear();
        ApplyShelfVisuals();
        grid = new GridPlanner(size, 0.5f, shelves, AgentRadius + 0.15f);
        agentStart = new Vector2(2, 2); agentTheta = 0;
        goal = new Vector2(size - 2, size - 2); goalField = grid.DistanceField(goal);
        goalTf.position = World(goal, 0.03f);
        SpawnRobots(numRobots, agentStart);
    }

    void GenerateShelves()
    {
        shelves.Clear();
        int target = Mathf.RoundToInt(size * size / 50f); // ~8 shelves for 20x20, ~50 capped for big arenas
        target = Mathf.Min(target, shelfTfs.Count);
        for (int t = 0; t < 400 && shelves.Count < target; t++)
        {
            float len = (float)(3 + rng.NextDouble() * 3);
            bool vertical = rng.NextDouble() < 0.5;
            float w = vertical ? 1f : len, h = vertical ? len : 1f;
            float x = (float)(2.0 + rng.NextDouble() * (size - 4.0 - w));
            float z = (float)(2.0 + rng.NextDouble() * (size - 4.0 - h));
            var r = new Rect(x, z, w, h);
            bool clash = false;
            foreach (var o in shelves)
                if (r.xMin < o.xMax + 2.2f && r.xMax > o.xMin - 2.2f && r.yMin < o.yMax + 2.2f && r.yMax > o.yMin - 2.2f) { clash = true; break; }
            if (!clash) shelves.Add(r);
        }
        ApplyShelfVisuals();
    }

    void ApplyShelfVisuals()
    {
        for (int i = 0; i < shelfTfs.Count; i++)
        {
            bool on = i < shelves.Count;
            shelfTfs[i].gameObject.SetActive(on);
            if (!on) continue;
            var r = shelves[i];
            shelfTfs[i].position = World(r.center, 0.5f);
            shelfTfs[i].localScale = new Vector3(r.width, 1f, r.height);
        }
    }

    void SpawnRobots(int count, Vector2 agentStart)
    {
        robots.Clear();
        count = Mathf.Clamp(count, 0, MaxRobots);
        for (int i = 0; i < robotPool.Count; i++)
        {
            var r = robotPool[i];
            bool on = i < count;
            r.tf.gameObject.SetActive(on);
            if (!on) continue;
            r.type = (Personality)rng.Next(3);
            r.speed = r.type == Personality.Polite ? 1.2f : r.type == Personality.Oblivious ? 1.4f : 1.1f;
            Vector2 p = agentStart;
            for (int t = 0; t < 100; t++)
            {
                p = grid.RandomFree(rng, 1.0f);
                if (Vector2.Distance(p, agentStart) > 4f && Vector2.Distance(p, goal) > 1.5f) break;
            }
            r.pos = p; r.vel = Vector2.zero;
            r.path.Clear(); r.pathIdx = 0;
            r.blockSteps = 0; r.coolSteps = 0;
            Color c = !colorCoded ? OrangeColor : r.type == Personality.Polite ? PoliteColor : r.type == Personality.Oblivious ? OrangeColor : BlockerColor;
            r.body.material.color = c;
            robots.Add(r);
            SyncRobot(r);
        }
    }

    void SyncRobot(OtherRobot r)
    {
        r.tf.position = World(r.pos, 0.5f);
        if (r.vel.sqrMagnitude > 1e-4f)
            r.tf.rotation = Quaternion.Euler(0, Mathf.Atan2(r.vel.x, r.vel.y) * Mathf.Rad2Deg, 0);
    }

    public bool CircleHitsStatic(Vector2 p, float radius)
    {
        if (p.x < radius || p.y < radius || p.x > size - radius || p.y > size - radius) return true;
        foreach (var r in shelves)
        {
            float cx = Mathf.Clamp(p.x, r.xMin, r.xMax), cz = Mathf.Clamp(p.y, r.yMin, r.yMax);
            float dx = p.x - cx, dz = p.y - cz;
            if (dx * dx + dz * dz < radius * radius) return true;
        }
        return false;
    }

    // Moves robots one step. agentPos/agentVel are the agent's current state.
    public void StepRobots(Vector2 agentPos, Vector2 agentVel)
    {
        var newVel = new Vector2[robots.Count];
        var neighbors = new List<OrcaNeighbor>(robots.Count + 1);
        for (int i = 0; i < robots.Count; i++)
        {
            var r = robots[i];
            Vector2 pref;
            float distToAgent = Vector2.Distance(r.pos, agentPos);
            if (r.coolSteps > 0) r.coolSteps--;
            bool blocking = r.type == Personality.Blocker && distToAgent < 7f && r.coolSteps == 0;
            if (blocking && ++r.blockSteps > 30) { r.blockSteps = 0; r.coolSteps = 50; blocking = false; }
            if (blocking)
            {
                // move into the agent's path (a point ahead of it) and hold there; never drive into it
                Vector2 heading = agentVel.sqrMagnitude > 0.01f ? agentVel.normalized : (r.pos - agentPos).normalized;
                Vector2 target = agentPos + heading * 2.0f;
                Vector2 d = target - r.pos;
                pref = (distToAgent < 1.3f || d.magnitude < 0.2f) ? Vector2.zero : d.normalized * Mathf.Min(r.speed, d.magnitude / Dt);
            }
            else
            {
                if (r.pathIdx >= r.path.Count || r.path.Count == 0)
                {
                    var g = grid.RandomFree(rng, 1.0f);
                    r.path = grid.AStar(r.pos, g);
                    r.pathIdx = 0;
                }
                while (r.pathIdx < r.path.Count - 1 && Vector2.Distance(r.pos, r.path[r.pathIdx]) < 0.6f) r.pathIdx++;
                if (r.path.Count == 0) pref = Vector2.zero;
                else
                {
                    Vector2 d = r.path[r.pathIdx] - r.pos;
                    if (r.pathIdx == r.path.Count - 1 && d.magnitude < 0.4f) { r.pathIdx = r.path.Count; pref = Vector2.zero; }
                    else pref = d.normalized * r.speed;
                }
            }

            neighbors.Clear();
            for (int j = 0; j < robots.Count; j++)
            {
                if (j == i) continue;
                var o = robots[j];
                if (Vector2.Distance(o.pos, r.pos) > 6f) continue;
                neighbors.Add(new OrcaNeighbor { pos = o.pos, vel = o.vel, radius = RobotRadius, responsibility = 0.5f });
            }
            if (r.type == Personality.Polite && distToAgent < 6f)
                neighbors.Add(new OrcaNeighbor { pos = agentPos, vel = agentVel, radius = AgentRadius + 0.1f, responsibility = 1.0f });
            newVel[i] = Orca.ComputeVelocity(r.pos, r.vel, RobotRadius, pref, r.speed, neighbors, 2.0f, Dt);
        }
        for (int i = 0; i < robots.Count; i++)
        {
            var r = robots[i];
            Vector2 v = newVel[i];
            Vector2 np = r.pos + v * Dt;
            if (CircleHitsStatic(np, RobotRadius))
            {
                Vector2 nx = new Vector2(np.x, r.pos.y), nz = new Vector2(r.pos.x, np.y);
                if (!CircleHitsStatic(nx, RobotRadius)) { np = nx; v = new Vector2(v.x, 0); }
                else if (!CircleHitsStatic(nz, RobotRadius)) { np = nz; v = new Vector2(0, v.y); }
                else { np = r.pos; v = Vector2.zero; r.pathIdx = r.path.Count; }
            }
            r.pos = np; r.vel = v;
            SyncRobot(r);
        }
    }

    // Privileged teacher: geodesic route to the goal + ORCA against the true robot states.
    // Returns the joystick command (throttle, steer) for a differential-drive robot.
    public Vector2 TeacherAction(Vector2 pos, float theta, Vector2 vel, float vmax, float wmax)
    {
        Vector2 target = grid.Downhill(goalField, pos, 4);
        if (Vector2.Distance(pos, goal) < 2.0f) target = goal;
        Vector2 d = target - pos;
        float distGoal = Vector2.Distance(pos, goal);
        float speed = Mathf.Min(vmax, 0.8f + distGoal);
        Vector2 pref = d.magnitude > 1e-3f ? d.normalized * speed : Vector2.zero;
        var neighbors = new List<OrcaNeighbor>();
        foreach (var r in robots)
            if (Vector2.Distance(r.pos, pos) < 7f)
                neighbors.Add(new OrcaNeighbor { pos = r.pos, vel = r.vel, radius = RobotRadius + 0.3f, responsibility = 1.0f });
        Vector2 vDes = Orca.ComputeVelocity(pos, vel, AgentRadius, pref, vmax, neighbors, 3.0f, Dt);
        return VelocityToJoystick(vDes, theta, vmax, wmax);
    }

    public static Vector2 VelocityToJoystick(Vector2 vDes, float theta, float vmax, float wmax)
    {
        if (vDes.magnitude < 0.05f) return Vector2.zero;
        float desired = Mathf.Atan2(vDes.x, vDes.y);
        float err = Mathf.DeltaAngle(theta * Mathf.Rad2Deg, desired * Mathf.Rad2Deg) * Mathf.Deg2Rad;
        float steer = Mathf.Clamp(err / (wmax * Dt * 2f), -1f, 1f);
        float throttle = Mathf.Abs(err) > 1.2f ? 0f : Mathf.Clamp01(vDes.magnitude / vmax * Mathf.Cos(err));
        return new Vector2(throttle, steer);
    }

    // Goal hint for the camera: if the goal is outside the agent's view, put a marker at the view edge.
    public void UpdateGoalArrow(Vector2 agentPos, float theta, float halfWidth, float back, float front)
    {
        Vector2 rel = goal - agentPos;
        float s = Mathf.Sin(theta), c = Mathf.Cos(theta);
        // agent frame: x right, z forward
        float lx = rel.x * c - rel.y * s, lz = rel.x * s + rel.y * c;
        bool inside = lx > -halfWidth && lx < halfWidth && lz > -back && lz < front;
        arrowTf.gameObject.SetActive(!inside);
        if (inside) return;
        float hw = halfWidth - 0.6f, bk = back - 0.6f, fr = front - 0.6f;
        float t = float.MaxValue;
        if (lx > 1e-4f) t = Mathf.Min(t, hw / lx);
        if (lx < -1e-4f) t = Mathf.Min(t, -hw / lx);
        if (lz > 1e-4f) t = Mathf.Min(t, fr / lz);
        if (lz < -1e-4f) t = Mathf.Min(t, -bk / lz);
        float px = lx * t, pz = lz * t;
        // back to world frame
        Vector2 w = new Vector2(px * c + pz * s, -px * s + pz * c);
        arrowTf.position = World(agentPos + w, 0.05f);
    }

    public string RobotTypeName(int i) => robots[i].type.ToString();
}
