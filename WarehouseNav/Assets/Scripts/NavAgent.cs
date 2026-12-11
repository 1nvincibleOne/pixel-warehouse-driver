using System.IO;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Sensors;

public enum Controller { Policy = 0, Teacher = 1, Random = 2 }

// The learning robot: differential drive controlled by a 2-axis joystick (throttle, steer).
public class NavAgent : Agent
{
    public WarehouseArea area;
    public Controller controller = Controller.Policy;
    public bool rayMode;
    public float vmax = 2.0f, wmax = 2.5f;
    public int fixedRobots = -1;   // >=0 overrides the curriculum parameter
    public int fixedColor = -1;    // 0/1 overrides the color_coded parameter
    public float fixedSize = -1f;  // >0 overrides arena_size
    public static StreamWriter log;
    public static string logTag = "";
    static int episodeCounter;

    // state
    public Vector2 pos;
    public float theta;
    public float v, w;
    public Vector2 Vel => new Vector2(Mathf.Sin(theta), Mathf.Cos(theta)) * v;
    float prevPhi, pathLen, shortest, minSep;
    int wallHits;
    bool inContact;
    int robotsThisEpisode;
    System.Random actRng;
    Transform cameraRig;
    public Transform bodyTf;

    const float ShapingScale = 0.2f;

    public override void Initialize()
    {
        actRng = new System.Random(1000 + area.areaIndex);
        cameraRig = transform.Find("AgentCamera");
    }

    public override void OnEpisodeBegin()
    {
        var p = Academy.Instance.EnvironmentParameters;
        float size = fixedSize > 0 ? fixedSize : p.GetWithDefault("arena_size", 20f);
        int nRobots = fixedRobots >= 0 ? fixedRobots : Mathf.RoundToInt(p.GetWithDefault("num_robots", 4f));
        bool color = fixedColor >= 0 ? fixedColor == 1 : p.GetWithDefault("color_coded", 0f) > 0.5f;
        robotsThisEpisode = nRobots;
        MaxStep = Mathf.RoundToInt(20 * size);
        area.ResetLayout(size, nRobots, color, out pos, out theta);
        v = 0; w = 0;
        shortest = area.ShortestPathLength(pos); // any-angle shortest path, for SPL
        prevPhi = -ShapingScale * area.grid.Lookup(area.goalField, pos);
        pathLen = 0; wallHits = 0; inContact = false; minSep = float.MaxValue;
        Sync();
    }

    void Sync()
    {
        transform.position = area.World(pos, 0.5f);
        transform.rotation = Quaternion.Euler(0, theta * Mathf.Rad2Deg, 0);
        area.UpdateGoalArrow(pos, theta, 6f, 3f, 9f);
    }

    public override void CollectObservations(VectorSensor sensor)
    {
        // goal "compass" (direction + geodesic distance) and own speed; shelves and robots are only in the image or rays
        Vector2 rel = area.goal - pos;
        float s = Mathf.Sin(theta), c = Mathf.Cos(theta);
        float lx = rel.x * c - rel.y * s, lz = rel.x * s + rel.y * c;
        float m = Mathf.Max(rel.magnitude, 1e-3f);
        sensor.AddObservation(lx / m);
        sensor.AddObservation(lz / m);
        sensor.AddObservation(Mathf.Clamp01(area.grid.Lookup(area.goalField, pos) / (area.size * 1.5f)));
        sensor.AddObservation(v / vmax);
        sensor.AddObservation(w / wmax);
    }

    public override void Heuristic(in ActionBuffers actionsOut)
    {
        var a = area.TeacherAction(pos, theta, Vel, vmax, wmax);
        var ca = actionsOut.ContinuousActions;
        ca[0] = a.x; ca[1] = a.y;
    }

    public override void OnActionReceived(ActionBuffers actions)
    {
        float throttle, steer;
        if (controller == Controller.Teacher)
        {
            var a = area.TeacherAction(pos, theta, Vel, vmax, wmax);
            throttle = a.x; steer = a.y;
        }
        else if (controller == Controller.Random)
        {
            throttle = (float)(actRng.NextDouble() * 2 - 1);
            steer = (float)(actRng.NextDouble() * 2 - 1);
        }
        else
        {
            throttle = Mathf.Clamp(actions.ContinuousActions[0], -1f, 1f);
            steer = Mathf.Clamp(actions.ContinuousActions[1], -1f, 1f);
        }

        // differential-drive (unicycle) kinematics
        w = wmax * steer;
        v = vmax * (throttle >= 0 ? throttle : 0.5f * throttle);
        theta += w * WarehouseArea.Dt;
        Vector2 fwd = new Vector2(Mathf.Sin(theta), Mathf.Cos(theta));
        Vector2 np = pos + fwd * v * WarehouseArea.Dt;
        if (area.CircleHitsStatic(np, WarehouseArea.AgentRadius))
        {
            if (!inContact) { wallHits++; AddReward(-0.2f); }
            inContact = true;
            v = 0;
        }
        else
        {
            inContact = false;
            pathLen += Vector2.Distance(pos, np);
            pos = np;
        }

        area.StepRobots(pos, Vel);
        Sync();

        // collisions with robots
        for (int i = 0; i < area.robots.Count; i++)
        {
            float sep = Vector2.Distance(area.robots[i].pos, pos) - WarehouseArea.AgentRadius - WarehouseArea.RobotRadius;
            minSep = Mathf.Min(minSep, sep);
            if (sep < 0f)
            {
                AddReward(-1f);
                Finish("collision", area.robots[i].type.ToString());
                return;
            }
        }

        if (Vector2.Distance(pos, area.goal) < 0.8f)
        {
            AddReward(1f);
            Finish("goal", "");
            return;
        }

        // potential-based shaping on the geodesic distance to the goal (telescopes to at most
        // ShapingScale * start distance per episode), plus a small time cost
        float phi = -ShapingScale * area.grid.Lookup(area.goalField, pos);
        AddReward(phi - prevPhi);
        prevPhi = phi;
        AddReward(-0.001f);

        if (StepCount >= MaxStep - 1)
        {
            Finish("timeout", "");
        }
    }

    void Finish(string outcome, string hitType)
    {
        bool success = outcome == "goal";
        float spl = success ? shortest / Mathf.Max(pathLen, shortest) : 0f;
        var stats = Academy.Instance.StatsRecorder;
        stats.Add("Nav/Success", success ? 1 : 0);
        stats.Add("Nav/Collision", outcome == "collision" ? 1 : 0);
        stats.Add("Nav/Timeout", outcome == "timeout" ? 1 : 0);
        stats.Add("Nav/SPL", spl);
        if (log != null)
        {
            int ep = System.Threading.Interlocked.Increment(ref episodeCounter);
            var ci = System.Globalization.CultureInfo.InvariantCulture;
            log.WriteLine(string.Join(",", logTag, area.areaIndex, ep, area.size.ToString(ci), robotsThisEpisode,
                area.colorCoded ? 1 : 0, outcome, hitType, StepCount, pathLen.ToString("F3", ci), shortest.ToString("F3", ci),
                spl.ToString("F4", ci), (minSep == float.MaxValue ? -1f : minSep).ToString("F3", ci), wallHits));
            log.Flush();
        }
        if (outcome == "timeout") EpisodeInterrupted(); else EndEpisode();
    }

    public static string LogHeader => "tag,area,episode,arena_size,num_robots,color_coded,outcome,hit_type,steps,path_len,shortest,spl,min_sep,wall_hits";

    // Ground-truth labels for analysis only (never given to the policy): 3 nearest robots.
    public void WriteLabels(float[] buf)
    {
        System.Array.Clear(buf, 0, buf.Length);
        var order = new System.Collections.Generic.List<int>();
        for (int i = 0; i < area.robots.Count; i++) order.Add(i);
        order.Sort((a, b) => Vector2.Distance(area.robots[a].pos, pos).CompareTo(Vector2.Distance(area.robots[b].pos, pos)));
        float s = Mathf.Sin(theta), c = Mathf.Cos(theta);
        for (int k = 0; k < 3 && k < order.Count; k++)
        {
            var r = area.robots[order[k]];
            Vector2 rel = r.pos - pos, rv = r.vel - Vel;
            float lx = rel.x * c - rel.y * s, lz = rel.x * s + rel.y * c;
            float vx = rv.x * c - rv.y * s, vz = rv.x * s + rv.y * c;
            int o = k * 9;
            buf[o] = 1f;
            buf[o + 1] = (lx > -6f && lx < 6f && lz > -3f && lz < 9f) ? 1f : 0f;
            buf[o + 2 + (int)r.type] = 1f;
            buf[o + 5] = lx; buf[o + 6] = lz; buf[o + 7] = vx; buf[o + 8] = vz;
        }
    }
}

// Exposes WriteLabels as a separate observation so evaluation scripts can read it.
public class LabelSensorComponent : SensorComponent
{
    public NavAgent agent;
    public override ISensor[] CreateSensors() => new ISensor[] { new LabelSensor(agent) };
}

public class LabelSensor : ISensor
{
    readonly NavAgent agent;
    readonly float[] buf = new float[27];
    public LabelSensor(NavAgent a) { agent = a; }
    public ObservationSpec GetObservationSpec() => ObservationSpec.Vector(27);
    public int Write(ObservationWriter writer)
    {
        agent.WriteLabels(buf);
        for (int i = 0; i < buf.Length; i++) writer[i] = buf[i];
        return buf.Length;
    }
    public byte[] GetCompressedObservation() => null;
    public void Update() { }
    public void Reset() { }
    public CompressionSpec GetCompressionSpec() => CompressionSpec.Default();
    public string GetName() => "Labels";
}
