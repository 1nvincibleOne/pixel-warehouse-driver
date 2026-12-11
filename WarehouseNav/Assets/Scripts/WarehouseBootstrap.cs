using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;
using Unity.MLAgents;
using Unity.MLAgents.Actuators;
using Unity.MLAgents.Demonstrations;
using Unity.MLAgents.Policies;
using Unity.MLAgents.Sensors;

// Builds the whole scene at runtime from command-line options, so the same executable serves
// training (pixels or rays), evaluation (teacher / random / trained policy), demo recording and the live demo.
//
//   --obs pixels|rays      observation type (default pixels)
//   --frames N             stacked frames (default 4)
//   --areas N              arenas per process (default 8)
//   --controller policy|teacher|random
//   --robots N --color 0|1 --size M   fixed values instead of curriculum parameters
//   --labels               add the ground-truth label observation (analysis only)
//   --log PATH --tag NAME  per-episode CSV log
//   --record N --demo-dir DIR         record N teacher steps per arena to .demo files, then quit
//   --demo                 windowed demo view (one arena, overview + agent camera inset)
//   --seed N
public class WarehouseBootstrap : MonoBehaviour
{
    static string Arg(string name, string def)
    {
        var a = Environment.GetCommandLineArgs();
        for (int i = 0; i < a.Length - 1; i++) if (a[i] == name) return a[i + 1];
        return def;
    }
    static bool Flag(string name) => Array.IndexOf(Environment.GetCommandLineArgs(), name) >= 0;

    readonly List<NavAgent> agents = new List<NavAgent>();
    int recordSteps;

    void Awake()
    {
        Physics.autoSyncTransforms = true;
        QualitySettings.vSyncCount = 0;
        Application.targetFrameRate = -1;
        Application.runInBackground = true;

        string obs = Arg("--obs", "pixels");
        int frames = int.Parse(Arg("--frames", "4"));
        bool demo = Flag("--demo");
        int areas = demo ? 1 : int.Parse(Arg("--areas", "8"));
        string ctrl = Arg("--controller", "policy");
        int seed = int.Parse(Arg("--seed", "1"));
        int robots = int.Parse(Arg("--robots", "-1"));
        int color = int.Parse(Arg("--color", "-1"));
        float size = float.Parse(Arg("--size", "-1"), System.Globalization.CultureInfo.InvariantCulture);
        bool labels = Flag("--labels");
        recordSteps = int.Parse(Arg("--record", "0"));
        string demoDir = Arg("--demo-dir", "");
        string logPath = Arg("--log", "");
        NavAgent.logTag = Arg("--tag", "run");
        float ts = float.Parse(Arg("--timescale", "-1"), System.Globalization.CultureInfo.InvariantCulture);
        if (ts > 0) { Time.timeScale = ts; Time.maximumDeltaTime = 1f; }

        if (logPath != "")
        {
            string port = Arg("--mlagents-port", "0");
            string path = logPath.Replace("{port}", port);
            bool fresh = !File.Exists(path);
            NavAgent.log = new StreamWriter(path, true);
            if (fresh) NavAgent.log.WriteLine(NavAgent.LogHeader);
        }

        for (int i = 0; i < areas; i++)
        {
            var areaGo = new GameObject("Area" + i);
            var area = areaGo.AddComponent<WarehouseArea>();
            area.Build(i, new Vector3(i * 80f, 0, 0), seed * 7919 + i * 104729);
            agents.Add(CreateAgent(area, obs, frames, ctrl, robots, color, size, labels, recordSteps > 0, demoDir, i));
        }

        // overview camera (what the window shows)
        var cam = new GameObject("Overview").AddComponent<Camera>();
        cam.orthographic = true;
        cam.transform.position = new Vector3(10f, 30f, 10f);
        cam.transform.rotation = Quaternion.Euler(90, 0, 0);
        cam.orthographicSize = 10.6f;
        cam.cullingMask = ~(1 << 8);
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = new Color(0.08f, 0.1f, 0.14f);
        cam.depth = 0;
        overview = cam;

        if (demo)
        {
            // inset: exactly what the agent's camera sees
            var src = agents[0].transform.Find("AgentCamera").GetComponent<Camera>();
            var inset = Instantiate(src.gameObject, src.transform.parent).GetComponent<Camera>();
            inset.enabled = true;
            inset.targetTexture = null;
            inset.rect = new Rect(0.74f, 0.02f, 0.25f, 0.25f * 16f / 9f);
            inset.depth = 1;
            inset.name = "AgentView";
            Screen.SetResolution(1280, 720, FullScreenMode.Windowed);
        }
    }

    Camera overview;
    int lastCapture = -1;

    void LateUpdate()
    {
        if (overview != null && agents.Count > 0)
        {
            float s = agents[0].area.size;
            overview.transform.position = agents[0].area.origin + new Vector3(s / 2, 40f, s / 2);
            overview.orthographicSize = s / 2 + 0.6f;
        }
        // --capture-dir DIR --capture-every N --capture-count M : save a frame sequence (backup demo video)
        string cap = Arg("--capture-dir", "");
        if (cap != "")
        {
            int every = int.Parse(Arg("--capture-every", "2")), count = int.Parse(Arg("--capture-count", "300"));
            int step = Academy.Instance.TotalStepCount;
            if (step > 0 && step % every == 0 && step / every <= count && step != lastCapture)
            {
                lastCapture = step;
                ScreenCapture.CaptureScreenshot(System.IO.Path.Combine(cap, $"frame_{step / every:D4}.png"));
            }
        }
        // --screenshot PATH --shot-step N : save the window at academy step N (slides), then quit
        string shot = Arg("--screenshot", "");
        if (shot != "")
        {
            int at = int.Parse(Arg("--shot-step", "60"));
            if (Academy.Instance.TotalStepCount == at) ScreenCapture.CaptureScreenshot(shot);
            if (Academy.Instance.TotalStepCount > at + 20) Application.Quit();
        }
        if (recordSteps > 0 && Academy.Instance.TotalStepCount >= recordSteps)
        {
            foreach (var a in agents) { var r = a.GetComponent<DemonstrationRecorder>(); if (r != null) r.Close(); }
            Application.Quit();
        }
    }

    NavAgent CreateAgent(WarehouseArea area, string obs, int frames, string ctrl, int robots, int color, float size,
        bool labels, bool record, string demoDir, int index)
    {
        var go = new GameObject("Agent");
        go.SetActive(false);
        go.transform.SetParent(area.transform);

        // body
        var body = GameObject.CreatePrimitive(PrimitiveType.Cylinder);
        UnityEngine.Object.Destroy(body.GetComponent<Collider>());
        body.transform.SetParent(go.transform, false);
        body.transform.localScale = new Vector3(0.7f, 0.5f, 0.7f);
        var mat = new Material(Shader.Find("Unlit/Color")) { color = new Color(0.1f, 0.75f, 0.7f) };
        body.GetComponent<Renderer>().material = mat;
        var nose = GameObject.CreatePrimitive(PrimitiveType.Cube);
        UnityEngine.Object.Destroy(nose.GetComponent<Collider>());
        nose.transform.SetParent(body.transform, false);
        nose.transform.localPosition = new Vector3(0, 0.6f, 0.32f);
        nose.transform.localScale = new Vector3(0.3f, 0.3f, 0.35f);
        nose.GetComponent<Renderer>().material = new Material(Shader.Find("Unlit/Color")) { color = Color.white };

        // egocentric top-down camera: 12 m x 12 m, 3 m behind to 9 m ahead, forward = image up
        var camGo = new GameObject("AgentCamera");
        camGo.transform.SetParent(go.transform, false);
        camGo.transform.localPosition = new Vector3(0, 12f, 3f);
        camGo.transform.localRotation = Quaternion.Euler(90, 0, 0);
        var cam = camGo.AddComponent<Camera>();
        cam.orthographic = true;
        cam.orthographicSize = 6f;
        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = Color.black;
        cam.nearClipPlane = 0.1f; cam.farClipPlane = 30f;
        cam.enabled = false;

        var bp = go.AddComponent<BehaviorParameters>();
        bp.BehaviorName = "WarehouseNav";
        bp.BrainParameters.VectorObservationSize = 5;
        bp.BrainParameters.NumStackedVectorObservations = obs == "rays" ? frames : 1;
        bp.BrainParameters.ActionSpec = ActionSpec.MakeContinuous(2);
        bp.BehaviorType = record ? BehaviorType.HeuristicOnly : BehaviorType.Default;

        if (obs == "pixels")
        {
            var cs = go.AddComponent<CameraSensorComponent>();
            cs.Camera = cam;
            cs.SensorName = "Camera";
            cs.Width = 84; cs.Height = 84;
            cs.Grayscale = false;
            cs.ObservationStacks = frames;
            cs.CompressionType = SensorCompressionType.PNG;
        }
        else
        {
            var rs = go.AddComponent<RayPerceptionSensorComponent3D>();
            rs.SensorName = "Rays";
            rs.DetectableTags = new List<string> { "Shelf", "Robot" };
            rs.RaysPerDirection = 12;
            rs.MaxRayDegrees = 180;
            rs.SphereCastRadius = 0.15f;
            rs.RayLength = 10f;
            rs.ObservationStacks = frames;
            rs.StartVerticalOffset = 0f; rs.EndVerticalOffset = 0f;
        }

        var agent = go.AddComponent<NavAgent>();
        agent.area = area;
        agent.rayMode = obs == "rays";
        agent.controller = ctrl == "teacher" ? Controller.Teacher : ctrl == "random" ? Controller.Random : Controller.Policy;
        agent.fixedRobots = robots; agent.fixedColor = color; agent.fixedSize = size;
        agent.bodyTf = body.transform;

        if (labels)
        {
            var ls = go.AddComponent<LabelSensorComponent>();
            ls.agent = agent;
        }

        var dr = go.AddComponent<DecisionRequester>();
        dr.DecisionPeriod = 1;
        dr.TakeActionsBetweenDecisions = false;

        if (record)
        {
            var rec = go.AddComponent<DemonstrationRecorder>();
            rec.DemonstrationName = "teacher_a" + index;
            rec.DemonstrationDirectory = demoDir;
            rec.Record = true;
        }

        go.SetActive(true);
        return agent;
    }
}
