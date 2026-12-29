using System.Reflection;
using System.Reflection.Emit;
using SpawnGen.Engine.Nodes;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// A setting that no code reads changes nothing, and no run tells: "max faces" and "texture size" of Image to 3D stood in a comment from 2026-10-22 to 2026-12-29. This looks into the compiled
/// code of every node: each parameter of Execute / ExecuteAsync has to be loaded somewhere, also when an async method or a lambda keeps it in a field.
/// </summary>
public class NodeSettingsAreReadTests
{
    /// <summary>Settings that do nothing on purpose, "Type.parameter" with the reason. A new one needs a reason, too.</summary>
    static readonly Dictionary<string, string> OnPurpose = new()
    {
        ["CLIPLoader.device"] = "runs where the other models run; the tooltip says so",
        ["DualCLIPLoader.device"] = "as CLIPLoader",
        ["CreateVideo.codec"] = "the save node encodes; the tooltip says so",
        ["CameraAngle.image"] = "only ComfyUI's preview shows it; the tooltip says so",
        ["CameraAngle.view"] = "kept from ComfyUI's workflows; the tooltip says so",
        ["CreateCameraInfo.camera_info_state"] = "the state of ComfyUI's viewer",
        ["ControlNetApplyAdvanced.vae"] = "for ControlNets that take latents (SD3, FLUX); none of them loads here",
        ["EndLoop.outputValue"] = "the iterations' copies of it are evaluated",
        ["EndLoop.nextIterationValue"] = "as outputValue",
        ["EndLoop.terminations"] = "as outputValue",
        ["StartLoop.parentIteration"] = "the link places the loop inside another; its value says nothing",
        ["LoopIteration.reuseCache"] = "read by the engine (CacheWhen)",
        ["LoopProgress.results"] = "links that make it run last",
        ["LoopProgress.startId"] = "the run reports on the Start Loop",
        ["ImageCompare.compareView"] = "the editor's slider",
        ["MarkdownNote.text"] = "a note",
        ["Note.text"] = "a note",
        ["RemoveBackground.bgRemovalModel"] = "there is one model, and its loader refuses any other name",
        ["TextGenerate.mtp"] = "no effect without MTP weights, which no model here has; the tooltip says so",
        ["UnwrapMesh.segmenter"] = "both do the same here; the tooltip says so",
        ["VAEDecodeTiled.temporalSize"] = "for VAEs with time; the node takes picture VAEs",
        ["VAEDecodeTiled.temporalOverlap"] = "as temporalSize",
        ["VAEEncodeTiled.temporalSize"] = "as VAEDecodeTiled",
        ["VAEEncodeTiled.temporalOverlap"] = "as VAEDecodeTiled",
        ["VideoSlice.strictDuration"] = "changed nothing in ComfyUI in any measured case either",
    };

    static readonly OpCode[] One = new OpCode[256], Two = new OpCode[256];
    static NodeSettingsAreReadTests()
    {
        foreach (var f in typeof(OpCodes).GetFields(BindingFlags.Public | BindingFlags.Static))
            if (f.GetValue(null) is OpCode o) { ushort v = (ushort)o.Value; if (v < 0x100) One[v] = o; else if (v >> 8 == 0xFE) Two[v & 0xFF] = o; }
    }

    static List<(OpCode Op, int Arg, object? Field)> Read(MethodBase m)
    {
        var list = new List<(OpCode, int, object?)>(); var il = m.GetMethodBody()?.GetILAsByteArray(); if (il is null) return list;
        for (int p = 0; p < il.Length;)
        {
            var op = il[p] == 0xFE ? Two[il[p + 1]] : One[il[p]]; p += op.Size; int arg = 0; object? field = null;
            int size = op.OperandType switch
            {
                OperandType.InlineNone => 0, OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or OperandType.ShortInlineVar => 1, OperandType.InlineVar => 2,
                OperandType.InlineI8 or OperandType.InlineR => 8, OperandType.InlineSwitch => 4 + 4 * BitConverter.ToInt32(il, p), _ => 4,
            };
            if (size == 1) arg = il[p]; else if (size == 2) arg = BitConverter.ToUInt16(il, p); else if (size == 4) arg = BitConverter.ToInt32(il, p);
            if (op.OperandType == OperandType.InlineField)
                try { field = m.Module.ResolveField(arg, m.DeclaringType!.IsGenericType ? m.DeclaringType.GetGenericArguments() : null, m.IsGenericMethod ? m.GetGenericArguments() : null); } catch (ArgumentException) { }
            list.Add((op, arg, field)); p += size;
        }
        return list;
    }

    static int Loaded(OpCode op, int arg) => op == OpCodes.Ldarg_0 ? 0 : op == OpCodes.Ldarg_1 ? 1 : op == OpCodes.Ldarg_2 ? 2 : op == OpCodes.Ldarg_3 ? 3
        : op == OpCodes.Ldarg_S || op == OpCodes.Ldarg || op == OpCodes.Ldarga_S || op == OpCodes.Ldarga ? arg : -1;

    static string Key(FieldInfo f) => (f.DeclaringType!.IsGenericType ? f.DeclaringType.GetGenericTypeDefinition() : f.DeclaringType).FullName + "." + f.Name;

    static IEnumerable<Type> Nested(Type t) => t.GetNestedTypes(BindingFlags.Public | BindingFlags.NonPublic).SelectMany(n => Nested(n).Prepend(n));

    /// <summary>The parameters of <paramref name="run"/> that nothing reads.</summary>
    static List<string> Unread(MethodInfo run)
    {
        const BindingFlags All = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
        var type = run.DeclaringType!; var read = new HashSet<string>(); var copies = new List<(string From, string To)>();
        foreach (var m in Nested(type).Prepend(type).SelectMany(t => t.GetMethods(All).Cast<MethodBase>().Concat(t.GetConstructors(All))))
        {
            var code = Read(m);
            for (int i = 0; i < code.Count; i++)
            {
                if (code[i].Field is not FieldInfo f || code[i].Op != OpCodes.Ldfld && code[i].Op != OpCodes.Ldflda) continue;
                // from one keeper into the next (an async method's field into a lambda's) is not reading yet
                if (i + 1 < code.Count && code[i + 1].Op == OpCodes.Stfld && code[i + 1].Field is FieldInfo to && to.Name == f.Name && to != f) copies.Add((Key(f), Key(to))); else read.Add(Key(f));
            }
        }
        for (bool more = true; more;) { more = false; foreach (var (from, to) in copies) if (read.Contains(to) && read.Add(from)) more = true; }
        var body = Read(run); int first = run.IsStatic ? 0 : 1; var unread = new List<string>();
        foreach (var p in run.GetParameters())
        {
            if (p.ParameterType == typeof(NodeContext) || p.ParameterType == typeof(IServiceProvider)) continue;      // the engine's, not settings
            bool used = false;
            for (int i = 0; i < body.Count && !used; i++)
                if (Loaded(body[i].Op, body[i].Arg) == p.Position + first) used = i + 1 >= body.Count || body[i + 1].Op != OpCodes.Stfld || body[i + 1].Field is not FieldInfo keeper || !keeper.DeclaringType!.IsNested || read.Contains(Key(keeper));
            if (!used) unread.Add(p.Name!);
        }
        return unread;
    }

    static IEnumerable<MethodInfo> Runs() => new[] { typeof(SaveImage).Assembly, typeof(KSampler).Assembly }.SelectMany(a => a.GetTypes()).Where(t => t.GetCustomAttribute<NodeAttribute>() is not null)
        .SelectMany(t => t.GetMethods(BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly).Where(m => m.Name is "Execute" or "ExecuteAsync"));

    [Test]
    public void Every_setting_of_every_node_is_read_by_its_code()
    {
        var runs = Runs().ToList(); Assert.That(runs, Has.Count.GreaterThan(300));
        var found = runs.SelectMany(m => Unread(m).Select(p => $"{m.DeclaringType!.Name}.{p}")).Distinct().OrderBy(x => x, StringComparer.Ordinal).ToList();
        TestContext.Out.WriteLine($"{runs.Count} nodes, {runs.Sum(m => m.GetParameters().Length)} parameters; not read: {found.Count}\n" + string.Join("\n", found));
        Assert.That(found.Where(f => !OnPurpose.ContainsKey(f)), Is.Empty, "settings that change nothing");
        Assert.That(OnPurpose.Keys.Where(k => !found.Contains(k)), Is.Empty, "on the list, but read now");
    }

    sealed class Sample
    {
        public async Task<int> ExecuteAsync(int used, int unused, int inLambda, int lostInLambda) { await Task.Yield(); Func<int> f = () => inLambda; return used + f(); }
        public int Execute(int used, int unused) => used;
    }

    [Test]
    public void The_check_itself_finds_what_nobody_reads()
    {
        Assert.That(Unread(typeof(Sample).GetMethod("ExecuteAsync")!), Is.EqualTo(new[] { "unused", "lostInLambda" }));
        Assert.That(Unread(typeof(Sample).GetMethod("Execute")!), Is.EqualTo(new[] { "unused" }));
    }
}
