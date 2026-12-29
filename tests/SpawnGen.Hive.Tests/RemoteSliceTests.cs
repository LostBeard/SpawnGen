using SpawnDev.SpawnJS.Cryptography;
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

/// <summary>A node that waits until it is cancelled (for the cancel and peer-drop tests).</summary>
[Node("HiveTestWait", Category = "testing")]
public sealed class HiveTestWait
{
    public static int Started;
    public async Task<ImageBatch> ExecuteAsync(ImageBatch image, CancellationToken cancellationToken)
    {
        Interlocked.Increment(ref Started);
        await Task.Delay(Timeout.Infinite, cancellationToken);
        return image;
    }
}

/// <summary>A node that reports three steps of progress and a preview, then returns its picture (for the progress test).</summary>
[Node("HiveTestSteps", Category = "testing")]
public sealed class HiveTestSteps
{
    public ImageBatch Execute(ImageBatch image, NodeContext context)
    {
        for (int i = 1; i <= 3; i++) context.Progress(i, 3, $"step {i}");
        context.Preview([0x89, 0x50, 0x4E, 0x47, 7, 7]);
        return image;
    }
}

/// <summary>
/// Remote slices (Hive M4) over two REAL Swarm sessions in this process (SwarmLink: two RTC peer connections, real DTLS, the real
/// handshake against a signed registry): device A asks, device B runs. The slice's result spliced into the whole prompt must give the
/// plain run's bytes. Everything runs twice: with the sessions themselves, and with both sides behind a relay (<see cref="RelayedSliceSession"/>), as an engine
/// in a browser's worker is.
/// </summary>
[TestFixture(false), TestFixture(true)]
public class RemoteSliceTests(bool relayed)
{
    /// <summary>What the page does for its worker: every slice message handed on, one at a time, and the end of the connection.</summary>
    static ISliceSession Relay(SwarmSession session)
    {
        var held = new SwarmSliceSession(session);
        var relay = new RelayedSliceSession(held.PeerId, async (type, payload, channel, cancel) => { var copy = payload.ToArray(); await Task.Yield(); await held.SendAsync(type, copy, channel, cancel); });
        foreach (var type in SliceWire.MessageTypes) held.Register(type, async payload => { await Task.Yield(); await relay.DeliverAsync(type, payload); });
        _ = held.Closed.ContinueWith(t => relay.End(t.Result), TaskScheduler.Default);
        return relay;
    }

    ISliceSession Session(SwarmSession session) => relayed ? Relay(session) : new SwarmSliceSession(session);

    sealed class Services(params object[] instances) : IServiceProvider
    {
        public object? GetService(Type serviceType) => instances.FirstOrDefault(serviceType.IsInstanceOfType);
    }


    static NodeRegistry Registry() =>
        new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly).AddAssembly(typeof(KSampler).Assembly).AddAssembly(typeof(HiveTestWait).Assembly);

    /// <summary>Two enrolled devices linked over real RTC: A gets a <see cref="SliceClient"/>, B a <see cref="SlicePeer"/>; both sessions started.</summary>
    async Task<(SwarmLink Link, SliceClient Client, SlicePeer Peer)> LinkAsync(PromptExecutor peerExecutor, string peerBackend, Func<int>? queueAhead = null)
    {
        var crypto = new DotNetCrypto();
        var root = await SwarmKey.GenerateAsync(crypto);
        var hive = await SwarmKey.HiveIdAsync(crypto, root.PublicKey);
        var a = await SwarmKey.GenerateAsync(crypto);
        var b = await SwarmKey.GenerateAsync(crypto);
        var registry = await SwarmRegistry.CreateSignedAsync(root, hive, 1,
            [new SwarmMember(a.PublicKey, SwarmRole.Worker, 10, "requester", 1), new SwarmMember(b.PublicKey, SwarmRole.Worker, 10, "peer", 1)],
            [new SwarmOwner(root.PublicKey, "root", 1)], []);
        async Task<RegistryVerifier> Verifier()
        {
            var v = new RegistryVerifier(crypto, hive, root.PublicKey);
            Assert.That(await v.AcceptAsync(registry.ToWire()), Is.EqualTo(RegistryDecision.Accepted));
            return v;
        }
        var link = await SwarmLink.ConnectAsync(crypto, a, await Verifier(), b, await Verifier());
        var client = new SliceClient(Session(link.A));
        var peer = new SlicePeer(peerExecutor, peerBackend) { QueueAhead = queueAhead };
        peer.Attach(Session(link.B));
        link.A.Start();
        link.B.Start();
        return (link, client, peer);
    }

    // picture -> blur -> invert -> blur -> preview; the slice is the invert and what it reads
    static PromptGraph Whole()
    {
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 48L), ("height", 32L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("blur", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 3L), ("sigma", 1.7));
        g.Add("inv", "ImageInvert", ("image", PromptInput.Link("blur")));
        g.Add("blur2", "ImageBlur", ("image", PromptInput.Link("inv")), ("blur_radius", 2L), ("sigma", 0.9));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("blur2")));
        return g;
    }

    static int Differ(float[] a, float[] b) => Enumerable.Range(0, a.Length).Count(i => BitConverter.SingleToInt32Bits(a[i]) != BitConverter.SingleToInt32Bits(b[i]));

    [Test, CancelAfter(120_000)]
    public async Task A_slice_run_by_the_peer_and_spliced_back_gives_the_whole_prompts_bytes()
    {
        var registry = Registry();
        var plain = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "blur2"] })).Outputs["blur2"].Values[0]!;
        var (link, client, peer) = await LinkAsync(new PromptExecutor(registry), "cpu");
        using (link)
        {
            // the peer gets the slice AND a provided tensor (the blurred picture A already has): it runs only the invert
            var blurred = (await new PromptExecutor(registry).ExecuteAsync(PromptSlicer.Upstream(Whole(), "blur"), new ExecutionOptions { OutputNodeIds = ["blur"] })).Outputs["blur"];
            var remote = await client.RunAsync(PromptSlicer.Upstream(Whole(), "inv"), "cpu", ["inv"], new Dictionary<string, NodeOutputs> { ["blur"] = blurred });
            var spliced = await new PromptExecutor(registry).ExecuteAsync(Whole(),
                new ExecutionOptions { OutputNodeIds = ["out", "blur2"], ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["inv"] = remote["inv"] } });
            var got = (ImageBatch)spliced.Outputs["blur2"].Values[0]!;
            var inv = (ImageBatch)remote["inv"].Values[0]!;
            var localInv = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(PromptSlicer.Upstream(Whole(), "inv"), new ExecutionOptions { OutputNodeIds = ["inv"] })).Outputs["inv"].Values[0]!;
            TestContext.Out.WriteLine($"remote inv values differing from local {Differ(localInv.Data, inv.Data)}; spliced picture differing {Differ(plain.Data, got.Data)}; spliced executed {string.Join(", ", spliced.Executed)}");
            Assert.That(Differ(localInv.Data, inv.Data), Is.EqualTo(0), "the peer's result is the local slice's, bit for bit");
            Assert.That(Differ(plain.Data, got.Data), Is.EqualTo(0), "the spliced picture is the plain run's, bit for bit");
            Assert.That(spliced.Executed, Does.Not.Contain("inv"));
            Assert.That(spliced.Executed, Does.Contain("blur2"));
            Assert.That(peer.Completed, Is.EqualTo(1));
        }
    }

    [Test, CancelAfter(120_000)]
    public async Task The_peer_times_each_skill_without_its_first_run_and_the_client_measures_the_link()
    {
        var registry = Registry();
        var (link, client, peer) = await LinkAsync(new PromptExecutor(registry), "cpu");
        using (link)
        {
            Assert.That(client.BytesPerSecond, Is.Null, "nothing measured yet");
            var slice = PromptSlicer.Upstream(Whole(), "inv");
            await client.RunAsync(slice, "cpu", ["inv"], null, "skill-x");
            Assert.That(peer.MeasuredSeconds.ContainsKey("skill-x"), Is.False, "the first run (load, compile) is left out");
            await client.RunAsync(slice, "cpu", ["inv"], null, "skill-x");
            await client.RunAsync(slice, "cpu", ["inv"], null, "skill-x");
            await client.RunAsync(slice, "cpu", ["inv"]);   // no skill: not timed under any key
            Assert.That(peer.MeasuredSeconds.Keys, Is.EqualTo(new[] { "skill-x" }));
            Assert.That(peer.MeasuredSeconds["skill-x"], Is.GreaterThan(0).And.LessThan(30));
            Assert.That(client.BytesPerSecond, Is.GreaterThan(0));
            Assert.That(client.LastResultBytes, Is.GreaterThan(48 * 32 * 3 * 4), "an IMAGE of 48 x 32 came back");
            Assert.That(client.TransferSeconds(1_000_000), Is.GreaterThan(0));
            TestContext.Out.WriteLine($"skill-x {peer.MeasuredSeconds["skill-x"] * 1000:F1} ms per slice; link {client.BytesPerSecond / 1e6:F1} MB/s; last result {client.LastResultBytes} bytes");
        }
    }

    [Test, CancelAfter(120_000)]
    public async Task A_newer_peers_unknown_message_type_does_not_close_the_session()
    {
        var registry = Registry();
        var (link, client, peer) = await LinkAsync(new PromptExecutor(registry), "cpu");
        using (link)
        {
            // a message type a later SpawnGen might add (0x2FE), sent from the requester's side: the peer drops it and stays connected
            await link.A.SendAsync(0x2FE, new byte[] { 9, 9, 9 });
            var next = await client.RunAsync(PromptSlicer.Upstream(Whole(), "inv"), "cpu", ["inv"]).WaitAsync(TimeSpan.FromSeconds(30));
            Assert.That(next["inv"].Values[0], Is.TypeOf<ImageBatch>());
            Assert.That(link.B.Closed.IsCompleted, Is.False);
            Assert.That(link.B.IgnoredMessages, Is.EqualTo(1));
        }
    }

    sealed class Recorder : IExecutionObserver
    {
        public readonly List<string> Events = [];
        public readonly List<int> Threads = [];
        void Add(string e) { lock (Events) { Events.Add(e); Threads.Add(Environment.CurrentManagedThreadId); } }
        public void OnNodeExecuting(string nodeId) => Add($"executing {nodeId}");
        public void OnNodeProgress(string nodeId, double value, double max, string? message) => Add($"progress {nodeId} {value}/{max} {message}");
        public void OnNodePreview(string nodeId, byte[] png) => Add($"preview {nodeId} {png.Length}");
        public void OnNodeExecuted(string nodeId, NodeOutputs outputs) => Add($"executed {nodeId}");
    }

    /// <summary>
    /// Seven and Lore's two-machine run (2026-12-07): the slice waited behind the serving device's own prompt with nothing on the requester's
    /// screen, and the serving device said nothing about serving. Now the requester's node gets "waiting on the other device: N prompts of its
    /// own ahead" first, and the peer reports the slice (requester, node types) when it starts and when it ends (seconds, no error).
    /// </summary>
    [Test, CancelAfter(120_000)]
    public async Task The_requester_hears_that_its_slice_waits_and_the_peer_reports_what_it_serves()
    {
        var registry = Registry();
        var (link, client, peer) = await LinkAsync(new PromptExecutor(registry), "cpu", queueAhead: () => 2);
        using (link)
        {
            var served = new List<SlicePeer.ServedSlice>();
            peer.Serving += s => { lock (served) served.Add(s); };
            var g = new PromptGraph();
            g.Add("pic", "EmptyImage", ("width", 8L), ("height", 8L), ("batch_size", 1L), ("color", 0L));
            g.Add("steps", "HiveTestSteps", ("image", PromptInput.Link("pic")));
            g.Add("out", "PreviewAny", ("source", PromptInput.Link("steps")));
            var seen = new Recorder();
            await new PromptExecutor(registry).ExecuteAsync(g, new ExecutionOptions
            {
                OutputNodeIds = ["out"],
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["steps"] = new SwarmSliceRunner(client, "cpu") },
            }, seen);
            var progress = seen.Events.Where(e => e.StartsWith("progress steps")).ToList();
            TestContext.Out.WriteLine(string.Join(" | ", progress));
            Assert.That(progress[0], Does.Contain("waiting on the other device: 2 prompts of its own ahead"), "the wait comes first");
            Assert.That(served, Has.Count.EqualTo(2), "start and end");
            Assert.That(served[0].Seconds, Is.Null);
            Assert.That(served[1].Seconds, Is.GreaterThan(0));
            Assert.That(served[1].Error, Is.Null);
            Assert.That(served[1].NodeTypes, Does.Contain("HiveTestSteps"));
            Assert.That(served[1].RequesterId, Has.Length.EqualTo(64), "the requester's device id");
        }
    }

    [Test, CancelAfter(120_000)]
    public async Task A_remote_nodes_progress_and_previews_reach_the_requesters_observer_in_order()
    {
        var registry = Registry();
        var (link, client, _) = await LinkAsync(new PromptExecutor(registry), "cpu");
        using (link)
        {
            var g = new PromptGraph();
            g.Add("pic", "EmptyImage", ("width", 8L), ("height", 8L), ("batch_size", 1L), ("color", 0L));
            g.Add("steps", "HiveTestSteps", ("image", PromptInput.Link("pic")));
            g.Add("out", "PreviewAny", ("source", PromptInput.Link("steps")));
            var seen = new Recorder();
            await new PromptExecutor(registry).ExecuteAsync(g, new ExecutionOptions
            {
                OutputNodeIds = ["out"],
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["steps"] = new SwarmSliceRunner(client, "cpu") },
            }, seen);
            var remote = seen.Events.Where(e => e.Contains("steps")).ToList();
            TestContext.Out.WriteLine(string.Join(" | ", seen.Events));
            // progress travels on the control channel and previews on the bulk one (a big picture must not hold up a cancel): each channel is
            // ordered, the two are not ordered against each other
            Assert.That(remote[0], Is.EqualTo("executing steps"), "the node starts first");
            Assert.That(remote.Where(e => e.StartsWith("progress")), Is.EqualTo(new[] { "progress steps 1/3 step 1", "progress steps 2/3 step 2", "progress steps 3/3 step 3" }),
                "its progress, in order");
            Assert.That(remote.Where(e => e.StartsWith("preview")), Is.EqualTo(new[] { "preview steps 6" }), "and its preview");
            Assert.That(seen.Events.IndexOf("executing out"), Is.GreaterThan(seen.Events.IndexOf("progress steps 3/3 step 3")), "all of it before the next node runs");
        }
    }

    [Test, CancelAfter(120_000)]
    public async Task A_peer_on_another_backend_refuses_the_slice()
    {
        var (link, client, peer) = await LinkAsync(new PromptExecutor(Registry()), "OpenCL/Ellesmere");
        using (link)
        {
            var e = Assert.ThrowsAsync<RemoteSliceException>(async () => await client.RunAsync(PromptSlicer.Upstream(Whole(), "inv"), "WebGPU/amd gcn-4", ["inv"]));
            Assert.That(e!.Code, Is.EqualTo(SliceWire.Codes.Backend));
            Assert.That(e.Message, Does.Contain("OpenCL/Ellesmere").And.Contain("WebGPU/amd gcn-4"));
            Assert.That(peer.Completed, Is.EqualTo(0));
        }
    }

    static PromptGraph Waiting()
    {
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 8L), ("height", 8L), ("batch_size", 1L), ("color", 0L));
        g.Add("wait", "HiveTestWait", ("image", PromptInput.Link("pic")));
        return g;
    }

    [Test, CancelAfter(120_000)]
    public async Task Cancelling_stops_the_slice_on_the_peer()
    {
        var registry = Registry();
        var (link, client, peer) = await LinkAsync(new PromptExecutor(registry), "cpu");
        using (link)
        {
            int before = HiveTestWait.Started;
            using var cts = new CancellationTokenSource();
            var run = client.RunAsync(Waiting(), "cpu", ["wait"], cancellationToken: cts.Token);
            while (HiveTestWait.Started == before) await Task.Delay(20);
            cts.Cancel();
            Assert.That(async () => await run, Throws.InstanceOf<OperationCanceledException>());
            // the peer is free again: the next slice runs (the executor runs one prompt at a time, so a stuck one would block it)
            var next = await client.RunAsync(PromptSlicer.Upstream(Whole(), "inv"), "cpu", ["inv"]).WaitAsync(TimeSpan.FromSeconds(30));
            Assert.That(next["inv"].Values[0], Is.TypeOf<ImageBatch>());
            Assert.That(peer.Completed, Is.EqualTo(1));
        }
    }

    [Test, CancelAfter(120_000)]
    public async Task A_peer_that_drops_fails_the_pending_slice()
    {
        var (link, client, _) = await LinkAsync(new PromptExecutor(Registry()), "cpu");
        using (link)
        {
            int before = HiveTestWait.Started;
            var run = client.RunAsync(Waiting(), "cpu", ["wait"]);
            while (HiveTestWait.Started == before) await Task.Delay(20);
            link.PcB.Close();
            var e = Assert.ThrowsAsync<RemoteSliceException>(async () => await run.WaitAsync(TimeSpan.FromSeconds(30)));
            Assert.That(e!.Code, Is.EqualTo("closed"));
        }
    }

    [Test, CancelAfter(180_000)]
    public async Task The_executor_runs_two_branches_on_two_peers_and_gives_the_plain_bytes()
    {
        var registry = Registry();
        PromptGraph Two()
        {
            var g = new PromptGraph();
            g.Add("pic", "EmptyImage", ("width", 64L), ("height", 48L), ("batch_size", 1L), ("color", 0x3366CCL));
            g.Add("a", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 4L), ("sigma", 1.9));
            g.Add("b", "ImageInvert", ("image", PromptInput.Link("pic")));
            g.Add("b2", "ImageSharpen", ("image", PromptInput.Link("b")), ("sharpen_radius", 2L), ("sigma", 1.1), ("alpha", 0.7));
            g.Add("join", "ImageBlend", ("image1", PromptInput.Link("a")), ("image2", PromptInput.Link("b2")), ("blend_factor", 0.5), ("blend_mode", "normal"));
            g.Add("out", "PreviewAny", ("source", PromptInput.Link("join")));
            return g;
        }
        var plain = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(Two(), new ExecutionOptions { OutputNodeIds = ["out", "join"] })).Outputs["join"].Values[0]!;
        var (linkA, clientA, peerA) = await LinkAsync(new PromptExecutor(registry), "cpu");
        var (linkB, clientB, peerB) = await LinkAsync(new PromptExecutor(registry), "cpu");
        using (linkA)
        using (linkB)
        {
            var run = await new PromptExecutor(registry).ExecuteAsync(Two(), new ExecutionOptions
            {
                OutputNodeIds = ["out", "join"],
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = new SwarmSliceRunner(clientA, "cpu"), ["b2"] = new SwarmSliceRunner(clientB, "cpu") },
            });
            var got = (ImageBatch)run.Outputs["join"].Values[0]!;
            Assert.That(Differ(plain.Data, got.Data), Is.EqualTo(0), "the joined picture is the plain run's, bit for bit");
            Assert.That(run.Remote.Order(), Is.EqualTo(new[] { "a", "b2" }));
            Assert.That(run.Executed, Does.Contain("join").And.Not.Contain("b"));
            Assert.That((peerA.Completed, peerB.Completed), Is.EqualTo((1, 1)), "each peer ran its branch");
        }
    }

    // ---- the gate on the GPU ----

    const string Positive = "masterpiece, best quality, score_7, safe, anime, a girl with a red umbrella standing in the rain";
    const string Negative = "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts";

    /// <summary>
    /// M4's remote gate on one PC: an Anima KSampler slice (PromptSlicer) sent over a real Swarm session to the peer, which runs it on its
    /// own runtime; its LATENT comes back over the wire byte-identical to the same slice run locally, and spliced into the whole graph it
    /// gives the plain run's picture bit for bit.
    /// </summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT with anima-preview3-base, qwen_3_06b_base, qwen_image_vae and a GPU.")]
    public async Task The_sampler_slice_run_by_a_peer_over_a_swarm_session_gives_the_whole_graphs_bytes()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        ModelFolders.Scan(root);
        PromptGraph Anima()
        {
            var g = new PromptGraph();
            g.Add("unet", "UNETLoader", ("unet_name", "anima-preview3-base.safetensors"), ("weight_dtype", "default"));
            g.Add("clip", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
            g.Add("vae", "VAELoader", ("vae_name", "qwen_image_vae.safetensors"));
            g.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Positive));
            g.Add("neg", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Negative));
            g.Add("latent", "EmptyLatentImage", ("width", 256L), ("height", 256L), ("batch_size", 1L));
            g.Add("ks", "KSampler", ("model", PromptInput.Link("unet")), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("neg")),
                ("latent_image", PromptInput.Link("latent")), ("seed", 42L), ("steps", 4L), ("cfg", 4.0), ("sampler_name", "er_sde"),
                ("scheduler", "simple"), ("denoise", 1.0));
            g.Add("dec", "VAEDecode", ("samples", PromptInput.Link("ks")), ("vae", PromptInput.Link("vae")));
            g.Add("out", "PreviewAny", ("source", PromptInput.Link("dec")));
            return g;
        }
        static async Task<float[]> Host(object? v) { var t = (HostTensor)v!; await t.ToHostAsync(); return t.Data; }
        string[] outs = ["out", "dec"];
        var registry = Registry();

        // A's own runtime: the plain run, and the slice run locally (what the peer's answer must equal)
        using var runtime = new MlRuntime(new DesktopModelSource(root, MlRuntime.RepoFolders));
        string backend = SliceBackend.Of(runtime.Accelerator);
        var mine = new PromptExecutor(registry, new Services(runtime));
        float[] plain = await Host((await mine.ExecuteAsync(Anima(), new ExecutionOptions { OutputNodeIds = outs })).Outputs["dec"].Values[0]);
        float[] localLatent = await Host((await mine.ExecuteAsync(PromptSlicer.Upstream(Anima(), "ks"), new ExecutionOptions { OutputNodeIds = ["ks"] })).Outputs["ks"].Values[0]);

        // B: another runtime (loads the models itself), behind a real Swarm session
        using var peerRuntime = new MlRuntime(new DesktopModelSource(root, MlRuntime.RepoFolders));
        var (link, client, peer) = await LinkAsync(new PromptExecutor(registry, new Services(peerRuntime)), SliceBackend.Of(peerRuntime.Accelerator));
        using (link)
        {
            var slice = PromptSlicer.Upstream(Anima(), "ks");
            var sw = System.Diagnostics.Stopwatch.StartNew();
            var remote = await client.RunAsync(slice, backend, ["ks"]);
            sw.Stop();
            var latent = (LatentBatch)remote["ks"].Values[0]!;
            int latentDiffer = Differ(localLatent, latent.Data);
            // spliced on A's warm executor (its cache holds the plain run): the provided LATENT must be what is decoded
            var spliced = await mine.ExecuteAsync(Anima(), new ExecutionOptions { OutputNodeIds = outs, ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["ks"] = remote["ks"] } });
            int pictureDiffer = Differ(plain, await Host(spliced.Outputs["dec"].Values[0]));
            TestContext.Out.WriteLine($"{backend}: slice {slice.Nodes.Count} nodes, round trip {sw.Elapsed.TotalSeconds:F1} s; LATENT [{string.Join(",", latent.Shape)}] values differing {latentDiffer}; " +
                $"spliced picture values differing {pictureDiffer} of {plain.Length}; spliced run executed {string.Join(", ", spliced.Executed)}");
            Assert.That(latentDiffer, Is.EqualTo(0), "the peer's LATENT is the local slice's, byte for byte");
            Assert.That(pictureDiffer, Is.EqualTo(0), "the spliced picture is the plain run's");
            Assert.That(spliced.Executed, Does.Not.Contain("ks").And.Not.Contain("unet").And.Not.Contain("pos"));
            Assert.That(spliced.Executed, Does.Contain("dec"), "the provided LATENT is decoded, not the cached picture");
            Assert.That(peer.Completed, Is.EqualTo(1));

            // the same through the executor: the sampler marked remote, so A sends its slice by itself and only decodes here
            var placed = await mine.ExecuteAsync(Anima(), new ExecutionOptions
            {
                OutputNodeIds = outs,
                Remote = new Dictionary<string, IRemoteSliceRunner> { ["ks"] = new SwarmSliceRunner(client, backend) },
            });
            int placedDiffer = Differ(plain, await Host(placed.Outputs["dec"].Values[0]));
            TestContext.Out.WriteLine($"the executor placing the sampler on the peer: picture values differing {placedDiffer}; remote {string.Join(", ", placed.Remote)}; executed here {string.Join(", ", placed.Executed)}");
            Assert.That(placedDiffer, Is.EqualTo(0));
            Assert.That(placed.Remote, Is.EqualTo(new[] { "ks" }));
            Assert.That(placed.Executed, Does.Contain("dec").And.Not.Contain("ks"));
            Assert.That(peer.Completed, Is.EqualTo(2));
        }
    }

    /// <summary>
    /// The peer's hive host advertises what a real slice really loaded (ML 5.8.48's residency): an Anima sampler slice, its skill built from
    /// the slice's actual weights (ModelIdentity.ModelsAsync: content ids and sizes), runs on the peer; before it nothing is claimed, after it
    /// the skill's models are resident at the bytes the runtime measured; a second run is timed for the skill (the first is not).
    /// </summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT with anima-preview3-base, qwen_3_06b_base, qwen_image_vae and a GPU.")]
    public async Task The_peer_advertises_the_models_a_real_slice_loaded_at_their_measured_size()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        ModelFolders.Scan(root);
        var registry = Registry();
        var source = new DesktopModelSource(root, MlRuntime.RepoFolders);
        using var peerRuntime = new MlRuntime(source);
        if (!peerRuntime.KeepsModelsByBudget) peerRuntime.ModelMemoryBytes = 7L << 30;
        string backend = SliceBackend.Of(peerRuntime.Accelerator);
        var g = new PromptGraph();
        g.Add("unet", "UNETLoader", ("unet_name", "anima-preview3-base.safetensors"), ("weight_dtype", "default"));
        g.Add("clip", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
        g.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Positive));
        g.Add("neg", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Negative));
        g.Add("latent", "EmptyLatentImage", ("width", 256L), ("height", 256L), ("batch_size", 1L));
        g.Add("ks", "KSampler", ("model", PromptInput.Link("unet")), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("neg")),
            ("latent_image", PromptInput.Link("latent")), ("seed", 42L), ("steps", 2L), ("cfg", 4.0), ("sampler_name", "euler"), ("scheduler", "simple"), ("denoise", 1.0));
        var slice = PromptSlicer.Upstream(g, "ks");
        var models = await ModelIdentity.ModelsAsync(slice, source);
        Assert.That(models, Is.Not.Null.And.Count.EqualTo(2), "the DiT and the text encoder, by content");
        var skill = SliceSkills.Of(models!, backend);

        var peer = new SlicePeer(new PromptExecutor(registry, new Services(peerRuntime)), backend, peerRuntime);
        var host = new SpawnGenSkillHost(peer, 8L << 30, () => Task.FromResult<IReadOnlyList<string>>([.. models!.Select(m => m.ContentId)]), peerRuntime);
        Assert.That((await host.LoadAsync(skill, [.. skill.Models.Select(m => m.Key)], null, null, CancellationToken.None)).Status, Is.EqualTo(SpawnDev.Hive.Wire.HiveAckStatus.Ready));
        Assert.That((await host.GetStateAsync()).Resident, Is.Empty, "placed but not run: nothing is claimed as loaded");

        var crypto = new DotNetCrypto();
        var rootKey = await SwarmKey.GenerateAsync(crypto);
        var hive = await SwarmKey.HiveIdAsync(crypto, rootKey.PublicKey);
        var a = await SwarmKey.GenerateAsync(crypto);
        var b = await SwarmKey.GenerateAsync(crypto);
        var reg = await SwarmRegistry.CreateSignedAsync(rootKey, hive, 1, [new SwarmMember(a.PublicKey, SwarmRole.Worker, 10, "a", 1), new SwarmMember(b.PublicKey, SwarmRole.Worker, 10, "b", 1)],
            [new SwarmOwner(rootKey.PublicKey, "root", 1)], []);
        async Task<RegistryVerifier> V() { var v = new RegistryVerifier(crypto, hive, rootKey.PublicKey); await v.AcceptAsync(reg.ToWire()); return v; }
        using var link = await SwarmLink.ConnectAsync(crypto, a, await V(), b, await V());
        var client = new SliceClient(Session(link.A));
        peer.Attach(Session(link.B));
        link.A.Start(); link.B.Start();

        await client.RunAsync(slice, backend, ["ks"], null, skill.Key);
        var state = await host.GetStateAsync();
        var kept = peerRuntime.Residency.Resident.ToList();
        TestContext.Out.WriteLine($"{backend}: runtime keeps {string.Join(", ", kept.Select(k => $"{k.Key} {k.Bytes / 1e9:F2} GB"))}; host advertises " +
            string.Join(", ", state.Resident.Select(r => $"{r.Key[..15]}.. {r.Bytes} bytes")) + "; measured " +
            string.Join(", ", peerRuntime.Residency.Known.Select(k => $"{k.Key.Split(':')[0]} {k.DeviceBytes} bytes, first run {k.FirstRunSeconds:F2} s, peak {k.PeakRunBytes}")));
        // the DiT stays loaded (its key holds its weights); Anima's text encoder frees its weights after each encode, so it is on disk, not resident
        string ditId = models!.Single(m => m.Bytes > 2L << 30).ContentId, encoderId = models!.Single(m => m.Bytes < 2L << 30).ContentId;
        Assert.That(state.Resident.Select(r => r.Key), Is.EqualTo(new[] { ditId }), "only the model really kept on the device");
        var dit = state.Resident.Single();
        var ditKey = kept.Single(k => k.Key.Contains("anima-preview3-base", StringComparison.Ordinal));
        Assert.That(dit.Bytes, Is.EqualTo(peerRuntime.Residency.Known.Single(k => k.Key == ditKey.Key).DeviceBytes), "the bytes the runtime measured for the DiT's own key");
        Assert.That(dit.Bytes, Is.GreaterThan(1L << 30));
        Assert.That(state.Cached, Does.Contain(encoderId), "the encoder is advertised as on disk");
        Assert.That(state.MeasuredSecondsPerRequest.ContainsKey(skill.Key), Is.False, "the first run is not timed");
        await client.RunAsync(slice, backend, ["ks"], null, skill.Key);
        Assert.That((await host.GetStateAsync()).MeasuredSecondsPerRequest.ContainsKey(skill.Key), Is.True, "the second is");
    }

    /// <summary>
    /// Conditioning on the wire: the requester encodes the prompts itself and sends only the sampler, with its two CONDITIONINGs provided.
    /// The slice's skill (what runs there) is the DiT alone; the peer never leases the text encoder; the spliced picture is the plain run's.
    /// </summary>
    [Test, Explicit("Needs SPAWNGEN_MODELS_ROOT with anima-preview3-base, qwen_3_06b_base, qwen_image_vae and a GPU.")]
    public async Task A_sampler_sent_with_its_conditioning_needs_only_the_DiT_and_gives_the_plain_picture()
    {
        var root = Environment.GetEnvironmentVariable("SPAWNGEN_MODELS_ROOT");
        if (string.IsNullOrEmpty(root)) Assert.Ignore("SPAWNGEN_MODELS_ROOT is not set.");
        ModelFolders.Scan(root);
        var registry = Registry();
        var source = new DesktopModelSource(root, MlRuntime.RepoFolders);
        PromptGraph Anima()
        {
            var g = new PromptGraph();
            g.Add("unet", "UNETLoader", ("unet_name", "anima-preview3-base.safetensors"), ("weight_dtype", "default"));
            g.Add("clip", "CLIPLoader", ("clip_name", "qwen_3_06b_base.safetensors"), ("type", "stable_diffusion"), ("device", "default"));
            g.Add("vae", "VAELoader", ("vae_name", "qwen_image_vae.safetensors"));
            g.Add("pos", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Positive));
            g.Add("neg", "CLIPTextEncode", ("clip", PromptInput.Link("clip")), ("text", Negative));
            g.Add("latent", "EmptyLatentImage", ("width", 256L), ("height", 256L), ("batch_size", 1L));
            g.Add("ks", "KSampler", ("model", PromptInput.Link("unet")), ("positive", PromptInput.Link("pos")), ("negative", PromptInput.Link("neg")),
                ("latent_image", PromptInput.Link("latent")), ("seed", 42L), ("steps", 4L), ("cfg", 4.0), ("sampler_name", "er_sde"), ("scheduler", "simple"), ("denoise", 1.0));
            g.Add("dec", "VAEDecode", ("samples", PromptInput.Link("ks")), ("vae", PromptInput.Link("vae")));
            g.Add("out", "PreviewAny", ("source", PromptInput.Link("dec")));
            return g;
        }
        static async Task<float[]> Host(object? v) { var t = (HostTensor)v!; await t.ToHostAsync(); return t.Data; }
        string[] outs = ["out", "dec"];
        using var runtime = new MlRuntime(source);
        string backend = SliceBackend.Of(runtime.Accelerator);
        var mine = new PromptExecutor(registry, new Services(runtime));
        float[] plain = await Host((await mine.ExecuteAsync(Anima(), new ExecutionOptions { OutputNodeIds = outs })).Outputs["dec"].Values[0]);
        var encoded = await new PromptExecutor(registry, new Services(runtime)).ExecuteAsync(Anima(), new ExecutionOptions { OutputNodeIds = ["pos", "neg"] });
        var provided = new Dictionary<string, NodeOutputs> { ["pos"] = encoded.Outputs["pos"], ["neg"] = encoded.Outputs["neg"] };

        var slice = PromptSlicer.Upstream(Anima(), "ks");
        var runs = PromptSlicer.Runs(slice, ["ks"], provided.Keys);
        var models = await ModelIdentity.ModelsAsync(runs, source);
        Assert.That(models, Has.Count.EqualTo(1), "with its conditioning provided, the sampler needs only the DiT");
        var skill = SliceSkills.Of(models!, backend);

        using var peerRuntime = new MlRuntime(source);
        var peer = new SlicePeer(new PromptExecutor(registry, new Services(peerRuntime)), backend, peerRuntime);
        IReadOnlyList<string> leased = [];
        peer.SliceRan += (_, keys, _) => leased = keys;
        var crypto = new DotNetCrypto();
        var rk = await SwarmKey.GenerateAsync(crypto);
        var hive = await SwarmKey.HiveIdAsync(crypto, rk.PublicKey);
        var a = await SwarmKey.GenerateAsync(crypto);
        var b = await SwarmKey.GenerateAsync(crypto);
        var reg = await SwarmRegistry.CreateSignedAsync(rk, hive, 1, [new SwarmMember(a.PublicKey, SwarmRole.Worker, 10, "a", 1), new SwarmMember(b.PublicKey, SwarmRole.Worker, 10, "b", 1)],
            [new SwarmOwner(rk.PublicKey, "root", 1)], []);
        async Task<RegistryVerifier> V() { var v = new RegistryVerifier(crypto, hive, rk.PublicKey); await v.AcceptAsync(reg.ToWire()); return v; }
        using var link = await SwarmLink.ConnectAsync(crypto, a, await V(), b, await V());
        var client = new SliceClient(Session(link.A));
        peer.Attach(Session(link.B));
        link.A.Start(); link.B.Start();

        var remote = await client.RunAsync(slice, backend, ["ks"], provided, skill.Key);
        var spliced = await mine.ExecuteAsync(Anima(), new ExecutionOptions { OutputNodeIds = outs, ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["ks"] = remote["ks"] } });
        int differ = Enumerable.Range(0, plain.Length).Count(i => BitConverter.SingleToInt32Bits(plain[i]) != BitConverter.SingleToInt32Bits((spliced.Outputs["dec"].Values[0] as ImageBatch)!.Data[i]));
        TestContext.Out.WriteLine($"{backend}: request {client.LastRequestBytes} bytes (two CONDITIONINGs), the peer leased {string.Join(", ", leased)}; picture values differing {differ} of {plain.Length}");
        Assert.That(differ, Is.EqualTo(0), "the plain run's picture");
        Assert.That(leased, Has.None.Contains("qwen"), "the peer never loaded the text encoder");
        Assert.That(leased, Has.Some.Contains("anima-preview3-base"));

        // the same through the executor: the sampler marked remote with its prompts encoded HERE (RemoteComputeHere)
        leased = [];
        var placed = await mine.ExecuteAsync(Anima(), new ExecutionOptions
        {
            OutputNodeIds = outs,
            Remote = new Dictionary<string, IRemoteSliceRunner> { ["ks"] = new SwarmSliceRunner(client, backend) },
            RemoteComputeHere = new Dictionary<string, IReadOnlyList<string>> { ["ks"] = ["pos", "neg"] },
        });
        int placedDiffer = Enumerable.Range(0, plain.Length).Count(i => BitConverter.SingleToInt32Bits(plain[i]) != BitConverter.SingleToInt32Bits((placed.Outputs["dec"].Values[0] as ImageBatch)!.Data[i]));
        TestContext.Out.WriteLine($"through the executor: encoded here, sampled on the peer (it leased {string.Join(", ", leased)}); picture values differing {placedDiffer}");
        Assert.That(placedDiffer, Is.EqualTo(0));
        Assert.That(leased, Has.None.Contains("qwen"));
        Assert.That(leased, Has.Some.Contains("anima-preview3-base"), "the peer did run the sampler");
        Assert.That(placed.Remote, Is.EqualTo(new[] { "ks" }));
    }
}
