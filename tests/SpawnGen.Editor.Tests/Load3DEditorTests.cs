using System.Text.Json.Nodes;
using SpawnGen.Engine.Nodes;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Editor.Tests;

/// <summary>Load 3D (Advanced) as ComfyUI's own workflows save it (its templates of 2026-12-24: the file, the viewport's state as an empty text, width, height).</summary>
public class Load3DEditorTests
{
    [Test]
    public void A_workflow_of_ComfyUI_opens_and_becomes_a_prompt()
    {
        const string json = """
        {"last_node_id":2,"last_link_id":1,"nodes":[
          {"id":1,"type":"Load3DAdvanced","pos":[0,0],"size":[400,500],"flags":{},"order":0,"mode":0,"inputs":[],"outputs":[{"name":"model_3d","type":"FILE_3D","links":[1]},{"name":"model_3d_info","type":"LOAD3D_MODEL_INFO","links":null},{"name":"camera_info","type":"LOAD3D_CAMERA","links":null},{"name":"width","type":"INT","links":null},{"name":"height","type":"INT","links":null}],"properties":{},"widgets_values":["frog.obj","",640,480]},
          {"id":2,"type":"SaveGLB","pos":[500,0],"size":[200,100],"flags":{},"order":1,"mode":0,"inputs":[{"name":"mesh","type":"FILE_3D","link":1}],"outputs":[],"properties":{},"widgets_values":["3d/x",""]}],
         "links":[[1,1,0,2,0,"FILE_3D"]],"groups":[],"config":{},"extra":{},"version":0.4}
        """;
        var doc = new EditorDocument(new NodeRegistry().AddAssembly(typeof(SaveGLB).Assembly)); var warnings = ComfyWorkflow.Load(json, doc); Assert.That(warnings, Is.Empty);
        var node = doc.Graph.FindNode(1)!; Assert.That((node.Widgets["model_file"], Convert.ToInt64(node.Widgets["width"]), Convert.ToInt64(node.Widgets["height"])), Is.EqualTo(((object)"frog.obj", 640L, 480L)));
        var saved = JsonNode.Parse(ComfyWorkflow.Save(doc, t => t.Length * 7))!["nodes"]!.AsArray().First(n => (int)n!["id"]! == 1)!["widgets_values"]!.AsArray(); Assert.That(((string?)saved[0], (int?)saved[2], (int?)saved[3]), Is.EqualTo(("frog.obj", 640, 480)), "and is saved in the same places");
        var row = NodeLayout.Compute(node, doc.Registry.GetSchema("Load3DAdvanced")!, doc.Graph).Widgets.Single(w => w.Name == "viewport_state"); Assert.That((row.IsView3D, row.Label), Is.EqualTo((true, "Choose the view")));
        Assert.That(UploadWidget.ComboFor(doc.Registry.GetSchema("Load3DAdvanced")!)?.Name, Is.EqualTo("model_file")); Assert.That(UploadWidget.Accept("file"), Is.EqualTo(string.Join(",", Load3DAdvanced.Extensions)));
    }
}
