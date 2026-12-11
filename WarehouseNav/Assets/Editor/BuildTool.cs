using System.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;

// Batch-mode build: Unity.exe -batchmode -quit -projectPath ... -executeMethod BuildTool.Build
public static class BuildTool
{
    public static void Build()
    {
        AddTags("Shelf", "Robot");
        IncludeShader("Unlit/Color");

        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        new GameObject("Bootstrap").AddComponent<WarehouseBootstrap>();
        System.IO.Directory.CreateDirectory("Assets/Scenes");
        EditorSceneManager.SaveScene(scene, "Assets/Scenes/Warehouse.unity");

        PlayerSettings.runInBackground = true;
        PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
        PlayerSettings.defaultScreenWidth = 640;
        PlayerSettings.defaultScreenHeight = 360;
        PlayerSettings.resizableWindow = true;
        PlayerSettings.visibleInBackground = true;
        PlayerSettings.forceSingleInstance = false;
        PlayerSettings.usePlayerLog = true;

        var opts = new BuildPlayerOptions
        {
            scenes = new[] { "Assets/Scenes/Warehouse.unity" },
            locationPathName = BuildPath(),
            target = BuildTarget.StandaloneWindows64,
            options = BuildOptions.None
        };
        var report = BuildPipeline.BuildPlayer(opts);
        Debug.Log("BUILD RESULT: " + report.summary.result + " errors=" + report.summary.totalErrors);
        if (report.summary.result != UnityEditor.Build.Reporting.BuildResult.Succeeded) EditorApplication.Exit(1);
    }

    // -buildPath <exe> overrides the default ../Build/WarehouseNav.exe
    static string BuildPath()
    {
        var a = System.Environment.GetCommandLineArgs();
        for (int i = 0; i < a.Length - 1; i++) if (a[i] == "-buildPath") return a[i + 1];
        return "../Build/WarehouseNav.exe";
    }

    static void AddTags(params string[] tags)
    {
        var tagManager = new SerializedObject(AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/TagManager.asset")[0]);
        var prop = tagManager.FindProperty("tags");
        foreach (var t in tags)
        {
            bool exists = false;
            for (int i = 0; i < prop.arraySize; i++) if (prop.GetArrayElementAtIndex(i).stringValue == t) exists = true;
            if (exists) continue;
            prop.InsertArrayElementAtIndex(prop.arraySize);
            prop.GetArrayElementAtIndex(prop.arraySize - 1).stringValue = t;
        }
        tagManager.ApplyModifiedProperties();
    }

    static void IncludeShader(string name)
    {
        var shader = Shader.Find(name);
        var gs = AssetDatabase.LoadAssetAtPath<GraphicsSettings>("ProjectSettings/GraphicsSettings.asset");
        var so = new SerializedObject(gs);
        var arr = so.FindProperty("m_AlwaysIncludedShaders");
        for (int i = 0; i < arr.arraySize; i++) if (arr.GetArrayElementAtIndex(i).objectReferenceValue == shader) return;
        arr.InsertArrayElementAtIndex(arr.arraySize);
        arr.GetArrayElementAtIndex(arr.arraySize - 1).objectReferenceValue = shader;
        so.ApplyModifiedProperties();
    }
}
