using SpawnDev.Hive;
using SpawnDev.SpawnJS.Cryptography;
using SpawnDev.Swarm.Coordination;
using SpawnDev.Swarm.Identity;
using SpawnDev.Swarm.Registry;
using SpawnDev.Swarm.Transport;
using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Hive;
using SpawnGen.Nodes.Core;
using SpawnGen.Nodes.ML;

namespace SpawnGen.Hive.Tests;

/// <summary>
/// Automatic placement (Hive M2 + M4): three devices in one process, every pair linked over REAL Swarm sessions, each with a
/// SwarmCoordinator, a HiveNode with SpawnGen's skill host, a SlicePeer and a SliceClient. The requester marks a node remote with a
/// HiveSliceRunner; the hive's planner picks the peer.
/// </summary>
[TestFixture(false), TestFixture(true)]
public class HivePlacementTests(bool relayed)
{
    // relayed: node and sessions as a browser's page has them, slices, host and router as its worker does

    static NodeRegistry Registry() => new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(HiveTestWait).Assembly);

    sealed class Member : IDisposable
    {
        public required string Name { get; init; }
        public required SwarmKey Key { get; init; }
        public required RegistryVerifier Verifier { get; init; }
        public required SwarmCoordinator Coordinator { get; init; }
        public required HiveNode Node { get; init; }
        public required SlicePeer? Peer { get; init; }
        public Dictionary<SwarmSession, SliceClient> Clients { get; } = [];
        public List<SwarmLink> Links { get; } = [];
        public required bool Relayed { get; init; }
        ISliceRouter? _router;
        public ISliceRouter Router => _router ??= !Relayed ? new HiveNodeRouter(Node, s => Clients.GetValueOrDefault(s))
            : new RelayedSliceRouter(Relays.Ask(new SliceRouterHost(new HiveNodeRouter(Node, _ => null)).AnswerAsync),
                id => Clients.FirstOrDefault(c => Convert.ToHexString(c.Key.PeerDevicePublicKey).Equals(id, StringComparison.OrdinalIgnoreCase)).Value);
        public string PeerId => Convert.ToHexString(Key.PublicKey).ToLowerInvariant();
        public void Dispose() { Node.Dispose(); Coordinator.Dispose(); foreach (var l in Links) l.Dispose(); }
    }

    /// <summary>A member with Cached null only requests: no host (Hive 0.1.1), so the planner never places on it.</summary>
    Task<List<Member>> HiveAsync(params (string Name, string[]? Cached)[] members) => HiveAsync(null, members);

    /// <param name="device">Per member name: the executor, backend and runtime its slice peer runs on (default: a CPU executor, "cpu").</param>
    async Task<List<Member>> HiveAsync(Func<string, (PromptExecutor Executor, string Backend, MlRuntime? Runtime)>? device, params (string Name, string[]? Cached)[] members)
    {
        var crypto = new DotNetCrypto();
        var root = await SwarmKey.GenerateAsync(crypto);
        var hive = await SwarmKey.HiveIdAsync(crypto, root.PublicKey);
        var keys = new List<SwarmKey>();
        foreach (var _ in members) keys.Add(await SwarmKey.GenerateAsync(crypto));
        long now = DateTimeOffset.UtcNow.ToUnixTimeMilliseconds();
        var registry = await SwarmRegistry.CreateSignedAsync(root, hive, 1,
            [.. keys.Select((k, i) => new SwarmMember(k.PublicKey, SwarmRole.Coordinator, 10, members[i].Name, now))], [new SwarmOwner(root.PublicKey, "root", now)], []);
        var list = new List<Member>();
        for (int i = 0; i < members.Length; i++)
        {
            var verifier = new RegistryVerifier(crypto, hive, root.PublicKey);
            Assert.That(await verifier.AcceptAsync(registry.ToWire()), Is.EqualTo(RegistryDecision.Accepted));
            SlicePeer? peer = null;
            SpawnGenSkillHost? host = null;
            if (members[i].Cached is { } cached)
            {
                var (executor, backend, runtime) = device?.Invoke(members[i].Name) ?? (new PromptExecutor(Registry()), "cpu", null);
                peer = new SlicePeer(executor, backend, runtime);
                host = new SpawnGenSkillHost(peer, 8L << 30, () => Task.FromResult<IReadOnlyList<string>>(cached), runtime);
            }
            var coordinator = new SwarmCoordinator(crypto, keys[i], verifier, TimeSpan.FromSeconds(2));
            var node = new HiveNode(coordinator, keys[i].PublicKey, host is not null && relayed ? Relays.Host(host) : host, new HiveNodeOptions
            {
                AdvertInterval = TimeSpan.FromSeconds(1), DemandInterval = TimeSpan.FromSeconds(1), PlanInterval = TimeSpan.FromSeconds(1),
                AdvertWait = TimeSpan.FromSeconds(1), RetryAfter = TimeSpan.FromSeconds(5), DirectiveResendAfter = TimeSpan.FromSeconds(3),
                PickTimeout = TimeSpan.FromSeconds(25), DemandWindow = TimeSpan.FromSeconds(30),
            });
            list.Add(new Member { Relayed = relayed, Name = members[i].Name, Key = keys[i], Verifier = verifier, Coordinator = coordinator, Node = node, Peer = peer });
        }
        void Wire(Member m, SwarmSession s)
        {
            m.Coordinator.Attach(s);
            m.Node.Attach(s);
            var slices = relayed ? Relays.Session(s) : new SwarmSliceSession(s);
            m.Peer?.Attach(slices);
            m.Clients[s] = new SliceClient(slices);
        }
        for (int i = 0; i < list.Count; i++)
            for (int j = i + 1; j < list.Count; j++)
            {
                var link = await SwarmLink.ConnectAsync(crypto, list[i].Key, list[i].Verifier, list[j].Key, list[j].Verifier);
                list[i].Links.Add(link); list[j].Links.Add(link);
                Wire(list[i], link.A); Wire(list[j], link.B);
                link.A.Start(); link.B.Start();
            }
        foreach (var m in list) { m.Coordinator.Start(); m.Node.Start(); }
        return list;
    }

    static PromptGraph Whole()
    {
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 64L), ("height", 48L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("a", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 4L), ("sigma", 1.9));
        g.Add("b", "ImageInvert", ("image", PromptInput.Link("a")));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("b")));
        return g;
    }

    static int Differ(float[] a, float[] b) => Enumerable.Range(0, a.Length).Count(i => BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i]));

    [Test, CancelAfter(240_000)]
    public async Task The_hive_sends_the_slice_to_the_peer_that_holds_its_models_and_fails_over_when_it_drops()
    {
        var registry = Registry();
        var plain = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "b"] })).Outputs["b"].Values[0]!;
        // the slice's "models": a 3 GB DiT and a 1 GB encoder, both on P1's disk, only the encoder on P2's, none on the requester's
        const string dit = "sha256:aa", encoder = "sha256:bb";
        var skill = SliceSkills.Of([(dit, 3L << 30), (encoder, 1L << 30)], "cpu");
        var members = await HiveAsync(("requester", null), ("p1", [dit, encoder]), ("p2", [encoder]));
        try
        {
            var (r, p1, p2) = (members[0], members[1], members[2]);
            var runner = new HiveSliceRunner(r.Router, skill, 1.0, new PromptExecutor(registry));
            var run = await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions
            {
                OutputNodeIds = ["out", "b"],
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = runner },
            });
            Assert.That(Differ(plain.Data, ((ImageBatch)run.Outputs["b"].Values[0]!).Data), Is.EqualTo(0), "the plain run's bytes");
            Assert.That(runner.Served.ToArray(), Is.EqualTo(new[] { p1.PeerId }), "the planner sent it to the peer holding both models");
            Assert.That(p1.Peer!.Completed, Is.EqualTo(1));

            // P1 drops while the next request is held: the runner excludes it and the hive serves it elsewhere, same bytes
            int before = HiveTestWait.Started;
            p1.Dispose();
            var again = await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions
            {
                OutputNodeIds = ["out", "b"],
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = runner },
            });
            Assert.That(Differ(plain.Data, ((ImageBatch)again.Outputs["b"].Values[0]!).Data), Is.EqualTo(0));
            var second = runner.Served.ToArray()[1];
            TestContext.Out.WriteLine($"first served by p1, after p1 dropped served by {(second == p2.PeerId ? "p2" : second == "local" ? "the requester itself" : second)}");
            Assert.That(second, Is.EqualTo(p2.PeerId), "the requester has no host, so the other peer serves it");
        }
        finally { foreach (var m in members) m.Dispose(); }
    }

    [Test, CancelAfter(240_000)]
    public async Task A_slice_whose_tensors_cost_more_to_move_than_to_run_stays_on_the_requester()
    {
        // The requester can run the slice itself (it hosts the skill, models on its disk) and so can p1. A slice with a large tensor going in
        // (32 MB: about 3 s at the router's default 10 MB/s link) against 0.1 s of work stays here: moving it costs more than it saves.
        var registry = Registry();
        const string dit = "sha256:aa", encoder = "sha256:bb";
        var skill = SliceSkills.Of([(dit, 3L << 30), (encoder, 1L << 30)], "cpu");
        var members = await HiveAsync(("requester", [dit, encoder]), ("p1", [dit, encoder]));
        try
        {
            var (r, p1) = (members[0], members[1]);
            var runner = new HiveSliceRunner(r.Router, skill, 0.1, new PromptExecutor(registry));
            var big = new ImageBatch(1, 1024, 2048, 4);   // 32 MB of floats provided into the slice
            var g = new PromptGraph();
            g.Add("pic", "EmptyImage", ("width", 2048L), ("height", 1024L), ("batch_size", 1L), ("color", 0L));
            g.Add("inv", "ImageInvert", ("image", PromptInput.Link("pic")));
            var provided = new Dictionary<string, NodeOutputs> { ["pic"] = new NodeOutputs([big], null) };
            Assert.That(runner.TransferBytes(PromptSlicer.Upstream(g, "inv"), provided), Is.GreaterThan(32L << 20));
            var outputs = await runner.RunAsync(PromptSlicer.Upstream(g, "inv"), ["inv"], provided, CancellationToken.None);
            Assert.That(outputs["inv"].Values[0], Is.TypeOf<ImageBatch>());
            TestContext.Out.WriteLine($"a 32 MB slice was served by {runner.Served.Last()}");
            Assert.That(runner.Served.Last(), Is.EqualTo("local"), "the transfer term keeps it on the requester");
            Assert.That(p1.Peer!.Completed, Is.EqualTo(0));
        }
        finally { foreach (var m in members) m.Dispose(); }
    }

    [Test]
    public async Task The_host_serves_a_skill_locally_only_with_its_models_on_disk_fitting_the_budget_on_its_backend()
    {
        var peer = new SlicePeer(new PromptExecutor(Registry()), "OpenCL/Ellesmere");
        var host = new SpawnGenSkillHost(peer, 8L << 30, () => Task.FromResult<IReadOnlyList<string>>(["sha256:aa", "sha256:bb"]));
        var both = SliceSkills.Of([("sha256:aa", 3L << 30), ("sha256:bb", 1L << 30)], "OpenCL/Ellesmere");
        Assert.That(host.CanServeLocally(both), Is.False, "nothing advertised yet: no claim");
        await host.GetStateAsync();
        Assert.That(host.CanServeLocally(both), Is.True);
        Assert.That(host.CanServeLocally(SliceSkills.Of([("sha256:aa", 3L << 30), ("sha256:cc", 1L << 30)], "OpenCL/Ellesmere")), Is.False, "a model not on this disk");
        Assert.That(host.CanServeLocally(SliceSkills.Of([("sha256:aa", 9L << 30)], "OpenCL/Ellesmere")), Is.False, "a model larger than the budget");
        Assert.That(host.CanServeLocally(SliceSkills.Of([("sha256:aa", 3L << 30)], "WebGPU/amd gcn-4")), Is.False, "another backend");
    }

    sealed class Services(params object[] instances) : IServiceProvider
    {
        public object? GetService(Type serviceType) => instances.FirstOrDefault(serviceType.IsInstanceOfType);
    }

    /// <summary>
    /// End to end on the GPU: an Anima graph whose sampler the requester's executor sends through the hive. The skill is the slice's REAL
    /// weights (ModelIdentity.ModelsAsync); "gpu" has them on its disk and runs on the RX 590, "bare" has none of them: the planner places
    /// the skill on "gpu", which then advertises the models as really loaded; the decoded picture is the plain run's bit for bit.
    /// </summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT with anima-preview3-base, qwen_3_06b_base, qwen_image_vae and a GPU."), CancelAfter(900_000)]
    public async Task The_hive_places_a_real_Anima_sampler_by_its_weights_and_the_picture_is_the_plain_runs()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        ModelFolders.Scan(root);
        var reg = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(SpawnGen.Nodes.ML.KSampler).Assembly);
        var source = new DesktopModelSource(root, MlRuntime.RepoFolders);
        PromptGraph Anima()
        {
            var g = new PromptGraph();
            g.Add("unet", "UNETLoader", ("unet_name", "anima-preview3-base.safetensors"), ("weight_dtype", "default"));
            g.Add("clip", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
            g.Add("vae", "VAELoader", ("vae_name", "qwen_image_vae.safetensors"));
            g.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", "masterpiece, best quality, anime, a girl with a red umbrella in the rain"));
            g.Add("neg", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", "worst quality, low quality, blurry"));
            g.Add("latent", "EmptyLatentImage", ("width", 256L), ("height", 256L), ("batch_size", 1L));
            g.Add("ks", "KSampler", ("model", PromptInput.Link("unet")), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("neg")),
                ("latent_image", PromptInput.Link("latent")), ("seed", 42L), ("steps", 4L), ("cfg", 4.0), ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0));
            g.Add("dec", "VAEDecode", ("samples", PromptInput.Link("ks")), ("vae", PromptInput.Link("vae")));
            g.Add("out", "PreviewAny", ("source", PromptInput.Link("dec")));
            return g;
        }
        static async Task<float[]> Picture(ExecutionResult r) { var t = (ImageBatch)r.Outputs["dec"].Values[0]!; await t.ToHostAsync(); return t.Data; }
        string[] outs = ["out", "dec"];

        using var mine = new MlRuntime(source);
        string backend = SliceBackend.Of(mine.Accelerator);
        var myExecutor = new PromptExecutor(reg, new Services(mine));
        float[] plain = await Picture(await myExecutor.ExecuteAsync(Anima(), new ExecutionOptions { OutputNodeIds = outs }));
        var models = await ModelIdentity.ModelsAsync(PromptSlicer.Upstream(Anima(), "ks"), source);
        Assert.That(models, Is.Not.Null.And.Count.EqualTo(2));
        var skill = SliceSkills.Of(models!, backend);

        using var gpuRuntime = new MlRuntime(source);
        if (!gpuRuntime.KeepsModelsByBudget) gpuRuntime.ModelMemoryBytes = 7L << 30;
        var members = await HiveAsync(name => name == "gpu" ? (new PromptExecutor(reg, new Services(gpuRuntime)), backend, gpuRuntime) : (new PromptExecutor(reg), backend, null),
            ("requester", null), ("gpu", [.. models!.Select(m => m.ContentId)]), ("bare", []));
        try
        {
            var (r, gpu, bare) = (members[0], members[1], members[2]);
            var runner = new HiveSliceRunner(r.Router, skill, 20.0, myExecutor);
            var placed = await myExecutor.ExecuteAsync(Anima(), new ExecutionOptions
            {
                OutputNodeIds = outs,
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["ks"] = runner },
            });
            int differ = Enumerable.Range(0, plain.Length).Count(i => BitConverter.SingleToInt32Bits(plain[i]) != BitConverter.SingleToInt32Bits((placed.Outputs["dec"].Values[0] as ImageBatch)!.Data[i]));
            TestContext.Out.WriteLine($"served by {(runner.Served.Last() == gpu.PeerId ? "gpu" : runner.Served.Last() == bare.PeerId ? "bare" : runner.Served.Last())}; picture values differing {differ} of {plain.Length}; executed here {string.Join(", ", placed.Executed)}");
            Assert.That(runner.Served.Last(), Is.EqualTo(gpu.PeerId), "the planner placed the skill on the device holding its weights");
            Assert.That(differ, Is.EqualTo(0), "the plain run's picture, bit for bit");
            Assert.That(placed.Remote, Is.EqualTo(new[] { "ks" }));
            Assert.That(gpu.Peer!.Completed, Is.EqualTo(1));
            Assert.That(bare.Peer!.Completed, Is.EqualTo(0));
        }
        finally { foreach (var m in members) m.Dispose(); }
    }

    /// <summary>
    /// The offload candidates: samplers (MODEL in, LATENT out) that feed no other sampler; a hi-res second pass takes its first pass with it; a
    /// sampler's only consumer that needs no other model (a decode with the checkpoint's own VAE) goes with it, one with its own VAE loader does not.
    /// </summary>
    [Test]
    public void The_offload_candidates_are_the_last_sampler_of_each_chain()
    {
        var reg = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(SpawnGen.Nodes.ML.KSampler).Assembly);
        var g = new PromptGraph();
        g.Add("ckpt", "CheckpointLoaderSimple", ("ckpt_name", "sd_turbo.safetensors"));
        g.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("ckpt", 1)), ("text", "a cat"));
        g.Add("neg", "CLIPTextEncode", ("clip", PromptInput.Link("ckpt", 1)), ("text", ""));
        g.Add("latent", "EmptyLatentImage", ("width", 512L), ("height", 512L), ("batch_size", 1L));
        foreach (var (id, latent, seed) in new[] { ("first", "latent", 1L), ("other", "latent", 2L) })
            g.Add(id, "KSampler", ("model", PromptInput.Link("ckpt")), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("neg")),
                ("latent_image", PromptInput.Link(latent)), ("seed", seed), ("steps", 1L), ("cfg", 1.0), ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0));
        g.Add("up", "LatentUpscaleBy", ("samples", PromptInput.Link("first")), ("upscale_method", "nearest-exact"), ("scale_by", 1.5));
        g.Add("second", "KSampler", ("model", PromptInput.Link("ckpt")), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("neg")),
            ("latent_image", PromptInput.Link("up")), ("seed", 3L), ("steps", 1L), ("cfg", 1.0), ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 0.5));
        g.Add("dec", "VAEDecode", ("samples", PromptInput.Link("second")), ("vae", PromptInput.Link("ckpt", 2)));
        g.Add("vae", "VAELoader", ("vae_name", "qwen_image_vae.safetensors"));
        g.Add("dec2", "VAEDecode", ("samples", PromptInput.Link("other")), ("vae", PromptInput.Link("vae")));
        var offload = new HiveOffload(null!, reg, null!, new PromptExecutor(reg), null);
        Assert.That(offload.Candidates(g), Is.EqualTo(new[] { "dec", "other" }),
            "the hi-res pass goes with its first pass, and its decode (the checkpoint's own VAE) with them; the decode with a VAE of its own stays here");
    }

    sealed class NamedRunner(PromptExecutor there, string name) : IRemoteSliceRunner, INamedRunner
    {
        public string DeviceName => name;
        public async Task<IReadOnlyDictionary<string, NodeOutputs>> RunAsync(PromptGraph slice, IReadOnlyList<string> outputNodeIds,
            IReadOnlyDictionary<string, NodeOutputs>? provided, CancellationToken cancellationToken, IExecutionObserver? observer = null) =>
            (await there.ExecuteAsync(slice, new ExecutionOptions { OutputNodeIds = outputNodeIds, ProvidedOutputs = provided }, observer, cancellationToken)).Outputs;
    }

    /// <summary>
    /// TJ (2026-12-07): label every node with the device it runs on. The labels are checked against a real run: a node labelled for another device
    /// does not execute here, every node labelled here does, and a node both sides need (the picture feeding the remote blur and a local invert)
    /// says both.
    /// </summary>
    [Test]
    public async Task Placements_name_where_each_node_really_runs()
    {
        var reg = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly);
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 32L), ("height", 24L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("blur", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 3L), ("sigma", 1.4));
        g.Add("inv", "ImageInvert", ("image", PromptInput.Link("blur")));
        g.Add("inv2", "ImageInvert", ("image", PromptInput.Link("pic")));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("inv")));
        g.Add("out2", "PreviewAny", ("source", PromptInput.Link("inv2")));
        var remote = new Dictionary<string, IRemoteSliceRunner> { ["blur"] = new NamedRunner(new PromptExecutor(reg), "GATEGAMER") };
        var reasons = new Dictionary<string, (string Device, bool Here, string Reason)> { ["blur"] = ("GATEGAMER", false, "sent to GATEGAMER: it finishes first") };
        var placements = HiveOffload.Placements(g, remote, reasons).ToDictionary(p => p.NodeId);

        Assert.That(placements["blur"], Is.EqualTo(new NodePlacement("blur", "GATEGAMER", false, "sent to GATEGAMER: it finishes first")));
        Assert.That(placements["pic"].Device, Is.EqualTo("this device, GATEGAMER"), "the picture feeds both the remote blur and the local invert");
        Assert.That(placements["pic"].Here, Is.True);
        foreach (var id in new[] { "inv", "inv2", "out", "out2" }) Assert.That(placements[id], Is.EqualTo(new NodePlacement(id, "this device", true, null)), id);

        var run = await new PromptExecutor(reg).ExecuteAsync(g, new ExecutionOptions { OutputNodeIds = ["out", "out2"], Remote = remote });
        foreach (var p in placements.Values)
            Assert.That(run.Executed.Contains(p.NodeId), Is.EqualTo(p.Here), $"{p.NodeId} is labelled {(p.Here ? "here" : p.Device)}; executed here: {string.Join(",", run.Executed)}");
        Assert.That(run.Remote, Is.EqualTo(new[] { "blur" }));
    }

    /// <summary>
    /// TJ (2026-12-07): the hive did nothing on the Examples, most of which are one-node models. A one-node model (BuiltInModels) is a candidate
    /// as a whole node, and a Load Image in a slice is computed HERE and sent (the other device has no such file in its input folder), for a
    /// model node and for an img2img sampler alike.
    /// </summary>
    [Test]
    public void Model_nodes_are_candidates_and_a_load_image_is_computed_here()
    {
        var reg = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(SpawnGen.Nodes.ML.KSampler).Assembly);
        var offload = new HiveOffload(null!, reg, null!, new PromptExecutor(reg), null);
        bool Modelish(PromptNode n) => n.ClassType is "LtxVideo" or "KSampler";

        var video = new PromptGraph();
        video.Add("img", "LoadImage", ("image", "example.png"));
        video.Add("ltx", "LtxVideo", ("prompt", "waves"), ("start_image", PromptInput.Link("img")), ("precision", "q8"));
        video.Add("save", "SaveAnimatedWEBP", ("images", PromptInput.Link("ltx")), ("filename_prefix", "v"));
        Assert.That(offload.Candidates(video), Is.EqualTo(new[] { "ltx" }), "the whole LTX-Video node may go");
        Assert.That(HiveOffload.ComputeHereFor(PromptSlicer.Upstream(video, "ltx"), "ltx", Modelish), Is.EqualTo(new[] { "img" }));
        Assert.That(SpawnGen.Nodes.ML.BuiltInModels.FilesOf(video.Nodes["ltx"]).Select(f => f.File),
            Does.Contain("ltx_vae_encoder_f16.safetensors"), "a start picture adds the VAE encoder to the slice's weights");

        var i2i = new PromptGraph();
        i2i.Add("ckpt", "CheckpointLoaderSimple", ("ckpt_name", "sd_turbo.safetensors"));
        i2i.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("ckpt", 1)), ("text", "a cat"));
        i2i.Add("neg", "CLIPTextEncode", ("clip", PromptInput.Link("ckpt", 1)), ("text", ""));
        i2i.Add("img", "LoadImage", ("image", "example.png"));
        i2i.Add("scaled", "ImageScale", ("image", PromptInput.Link("img")), ("upscale_method", "nearest-exact"), ("width", 512L), ("height", 512L), ("crop", "disabled"));
        i2i.Add("enc", "VAEEncode", ("pixels", PromptInput.Link("scaled")), ("vae", PromptInput.Link("ckpt", 2)));
        i2i.Add("ks", "KSampler", ("model", PromptInput.Link("ckpt")), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("neg")),
            ("latent_image", PromptInput.Link("enc")), ("seed", 1L), ("steps", 1L), ("cfg", 1.0), ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 0.6));
        Assert.That(HiveOffload.ComputeHereFor(PromptSlicer.Upstream(i2i, "ks"), "ks", Modelish), Is.EqualTo(new[] { "scaled" }),
            "the last model-free node before the VAE encode is computed here (it brings the Load Image with it); the encode needs the checkpoint");
        i2i.Add("keep", "SaveLatent", ("samples", PromptInput.Link("ks")), ("filename_prefix", "latents/x"));
        Assert.That(offload.Candidates(i2i), Is.EqualTo(new[] { "ks" }), "a sampler's only consumer that is an output node (Save Latent) stays here");
    }

    /// <summary>With a node computed here for a remote node: it runs here only, the other device takes its output, and the labels say so (real run).</summary>
    [Test]
    public async Task Placements_with_inputs_computed_here_match_a_real_run()
    {
        var reg = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly);
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 32L), ("height", 24L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("blur", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 3L), ("sigma", 1.4));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("blur")));
        var there = new PromptExecutor(reg);
        var remote = new Dictionary<string, IRemoteSliceRunner> { ["blur"] = new NamedRunner(there, "GATEGAMER") };
        var computeHere = new Dictionary<string, IReadOnlyList<string>> { ["blur"] = ["pic"] };
        var placements = HiveOffload.Placements(g, remote, new Dictionary<string, (string, bool, string)>(), computeHere).ToDictionary(p => p.NodeId);
        Assert.That((placements["pic"].Device, placements["pic"].Here), Is.EqualTo(("this device", true)));
        Assert.That((placements["blur"].Device, placements["blur"].Here), Is.EqualTo(("GATEGAMER", false)));
        var run = await new PromptExecutor(reg).ExecuteAsync(g, new ExecutionOptions { OutputNodeIds = ["out"], Remote = remote, RemoteComputeHere = computeHere });
        foreach (var p in placements.Values)
            Assert.That(run.Executed.Contains(p.NodeId), Is.EqualTo(p.Here), $"{p.NodeId} is labelled {p.Device}; executed here: {string.Join(",", run.Executed)}");

        // a second remote node that takes the same picture without it being computed here: the picture runs here (for blur) AND there (for blur2)
        g.Add("blur2", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 2L), ("sigma", 1.0));
        g.Add("out2", "PreviewAny", ("source", PromptInput.Link("blur2")));
        remote["blur2"] = new NamedRunner(there, "YODA");
        placements = HiveOffload.Placements(g, remote, new Dictionary<string, (string, bool, string)>(), computeHere).ToDictionary(p => p.NodeId);
        Assert.That((placements["pic"].Device, placements["pic"].Here), Is.EqualTo(("this device, YODA", true)));
        Assert.That((placements["blur2"].Device, placements["blur2"].Here), Is.EqualTo(("YODA", false)));
    }

    /// <summary>
    /// The offload planner end to end with real weights: the requester (no GPU host) queues nothing by hand; HiveOffload picks the Anima sampler,
    /// the hive places it on the device holding its weights, any backend (interactive); the picture is the plain run's.
    /// </summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT with anima-preview3-base, qwen_3_06b_base, qwen_image_vae and a GPU."), CancelAfter(900_000)]
    public async Task The_offload_planner_sends_the_sampler_to_the_device_with_its_weights()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        ModelFolders.Scan(root);
        var reg = new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(SpawnGen.Nodes.ML.KSampler).Assembly);
        var source = new DesktopModelSource(root, MlRuntime.RepoFolders);
        PromptGraph Anima()
        {
            var g = new PromptGraph();
            g.Add("unet", "UNETLoader", ("unet_name", "anima-preview3-base.safetensors"), ("weight_dtype", "default"));
            g.Add("clip", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
            g.Add("vae", "VAELoader", ("vae_name", "qwen_image_vae.safetensors"));
            g.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", "masterpiece, best quality, anime, a girl with a red umbrella in the rain"));
            g.Add("neg", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", "worst quality, low quality, blurry"));
            g.Add("latent", "EmptyLatentImage", ("width", 256L), ("height", 256L), ("batch_size", 1L));
            g.Add("ks", "KSampler", ("model", PromptInput.Link("unet")), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("neg")),
                ("latent_image", PromptInput.Link("latent")), ("seed", 42L), ("steps", 4L), ("cfg", 4.0), ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0));
            g.Add("dec", "VAEDecode", ("samples", PromptInput.Link("ks")), ("vae", PromptInput.Link("vae")));
            g.Add("out", "PreviewAny", ("source", PromptInput.Link("dec")));
            return g;
        }
        static async Task<float[]> Picture(ExecutionResult r) { var t = (ImageBatch)r.Outputs["dec"].Values[0]!; await t.ToHostAsync(); return t.Data; }
        string[] outs = ["out", "dec"];

        using var mine = new MlRuntime(source);
        string backend = SliceBackend.Of(mine.Accelerator);
        var myExecutor = new PromptExecutor(reg, new Services(mine));
        float[] plain = await Picture(await myExecutor.ExecuteAsync(Anima(), new ExecutionOptions { OutputNodeIds = outs }));
        var models = await ModelIdentity.ModelsAsync(PromptSlicer.Upstream(Anima(), "ks"), source);

        using var gpuRuntime = new MlRuntime(source);
        if (!gpuRuntime.KeepsModelsByBudget) gpuRuntime.ModelMemoryBytes = 7L << 30;
        var members = await HiveAsync(name => name == "gpu" ? (new PromptExecutor(reg, new Services(gpuRuntime)), backend, gpuRuntime) : (new PromptExecutor(reg), backend, null),
            ("requester", null), ("gpu", [.. models!.Select(m => m.ContentId)]), ("bare", []));
        try
        {
            var (r, gpu, bare) = (members[0], members[1], members[2]);
            var offload = new HiveOffload(r.Router, reg, source, myExecutor, backend: null, defaultSeconds: 20)
                { DeviceLabel = id => id == gpu.PeerId ? "gpu" : id == bare.PeerId ? "bare" : null };
            var plan = await offload.PlanWithPlacementsAsync(Anima());
            var remote = plan.Runners;
            Assert.That(remote.Keys, Is.EqualTo(new[] { "ks" }), "the planner sends the sampler");
            var ksPlace = plan.Placements.Single(p => p.NodeId == "ks");
            Assert.That((ksPlace.Device, ksPlace.Here), Is.EqualTo(("gpu", false)), "the sampler is labelled with the device it goes to: " + ksPlace.Reason);
            Assert.That(plan.Note, Is.Null);
            var placed = await myExecutor.ExecuteAsync(Anima(), new ExecutionOptions { OutputNodeIds = outs, Remote = remote, RemoteComputeHere = plan.ComputeHere });   // as PromptQueue does
            var served = offload.Last["ks"].Served.Last();
            int differ = Differ(plain, await Picture(placed));
            TestContext.Out.WriteLine($"served by {(served == gpu.PeerId ? "gpu" : served == bare.PeerId ? "bare" : served)}; picture values differing {differ} of {plain.Length}; executed here {string.Join(", ", placed.Executed)}");
            Assert.That(served, Is.EqualTo(gpu.PeerId), "placed on the device holding its weights");
            Assert.That(differ, Is.EqualTo(0), "the plain run's picture, bit for bit (the same GPU)");
            Assert.That(placed.Remote, Is.EqualTo(new[] { "ks" }));
            Assert.That(placed.Executed, Does.Not.Contain("ks").And.Not.Contain("unet"), "neither the sampler nor its model ran here");
            foreach (var p in plan.Placements)
                Assert.That(placed.Executed.Contains(p.NodeId) || placed.Cached.Contains(p.NodeId), Is.EqualTo(p.Here),
                    $"{p.NodeId} is labelled {p.Device} (ran here: {string.Join(",", placed.Executed)}; cached here: {string.Join(",", placed.Cached)})");
        }
        finally { foreach (var m in members) m.Dispose(); }
    }
}
