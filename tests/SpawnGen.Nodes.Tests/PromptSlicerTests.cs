using SpawnGen.Engine.Execution;
using SpawnGen.Engine.Graph;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;
using SpawnGen.Nodes.Core;

namespace SpawnGen.Nodes.Tests;

/// <summary>
/// The subgraph slicer (docs/PLANS.md, SpawnDev.Hive): a node and its upstream cut out as a prompt of its own, run on a second executor, its
/// outputs handed back to the whole prompt as provided outputs. The whole prompt then gives the same bytes as a plain run, and nothing upstream
/// of the provided node runs there.
/// </summary>
public class PromptSlicerTests
{
    static NodeRegistry Registry() => new NodeRegistry().AddAssembly(typeof(SaveImage).Assembly);

    // color picture -> blur -> invert -> (blur again) -> preview as text; the slice point is the invert.
    static PromptGraph Whole()
    {
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 24L), ("height", 16L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("blur", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 3L), ("sigma", 1.7));
        g.Add("inv", "ImageInvert", ("image", PromptInput.Link("blur")));
        g.Add("blur2", "ImageBlur", ("image", PromptInput.Link("inv")), ("blur_radius", 2L), ("sigma", 0.9));
        g.Add("side", "EmptyImage", ("width", 8L), ("height", 8L), ("batch_size", 1L), ("color", 0L));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("blur2")));
        return g;
    }

    [Test]
    public void The_slice_is_the_node_and_everything_it_reads_from()
    {
        var g = Whole();
        var slice = PromptSlicer.Upstream(g, "inv");
        Assert.That(slice.Nodes.Keys.Order(), Is.EqualTo(new[] { "blur", "inv", "pic" }), "downstream and unrelated nodes stay out");
        Assert.That(slice.Nodes["blur"].Inputs["blur_radius"].Literal, Is.EqualTo(3L));
        Assert.That(slice.Nodes["inv"].Inputs["image"].NodeId, Is.EqualTo("blur"), "links keep their ids");
        Assert.That(PromptSlicer.Readers(g, "inv"), Is.EqualTo(new[] { "blur2" }));
        Assert.That(() => PromptSlicer.Upstream(g, "nope"), Throws.ArgumentException);
        // The slice travels as ComfyUI API JSON and comes back the same.
        Assert.That(PromptJson.ToJson(PromptJson.Parse(PromptJson.ToJson(slice))), Is.EqualTo(PromptJson.ToJson(slice)));
    }

    /// <summary>A runner that runs the slice on its own executor, optionally after a gate opens (to see two slices in flight at once).</summary>
    sealed class LocalRunner(NodeRegistry registry, TaskCompletionSource? gate = null, Exception? fail = null) : IRemoteSliceRunner
    {
        public int Started, Cancelled;
        public IReadOnlyDictionary<string, NodeOutputs>? LastProvided;
        public IReadOnlyList<string> LastExecuted = [];
        public readonly TaskCompletionSource Running = new(TaskCreationOptions.RunContinuationsAsynchronously);
        public async Task<IReadOnlyDictionary<string, NodeOutputs>> RunAsync(PromptGraph slice, IReadOnlyList<string> outputNodeIds,
            IReadOnlyDictionary<string, NodeOutputs>? provided, CancellationToken cancellationToken, IExecutionObserver? observer = null)
        {
            Interlocked.Increment(ref Started);
            Running.TrySetResult();
            try
            {
                if (gate is not null) await gate.Task.WaitAsync(cancellationToken);
                if (fail is not null) throw fail;
                var json = PromptJson.ToJson(slice);   // as it would travel
                LastProvided = provided;
                var r = await new PromptExecutor(registry).ExecuteAsync(PromptJson.Parse(json), new ExecutionOptions { OutputNodeIds = outputNodeIds, ProvidedOutputs = provided }, cancellationToken: cancellationToken);
                LastExecuted = r.Executed;
                return r.Outputs;
            }
            catch (OperationCanceledException) { Interlocked.Increment(ref Cancelled); throw; }
        }
    }

    // two branches from one picture, each with its own invert / blur, joined at the end
    static PromptGraph TwoBranches()
    {
        var g = new PromptGraph();
        g.Add("pic", "EmptyImage", ("width", 24L), ("height", 16L), ("batch_size", 1L), ("color", 0x3366CCL));
        g.Add("a", "ImageBlur", ("image", PromptInput.Link("pic")), ("blur_radius", 3L), ("sigma", 1.7));
        g.Add("b", "ImageInvert", ("image", PromptInput.Link("pic")));
        g.Add("b2", "ImageBlur", ("image", PromptInput.Link("b")), ("blur_radius", 2L), ("sigma", 0.9));
        g.Add("join", "ImageBlend", ("image1", PromptInput.Link("a")), ("image2", PromptInput.Link("b2")), ("blend_factor", 0.5), ("blend_mode", "normal"));
        g.Add("out", "PreviewAny", ("source", PromptInput.Link("join")));
        return g;
    }

    [Test, CancelAfter(60_000)]
    public async Task Remote_nodes_run_their_slices_at_once_and_the_prompt_gives_the_plain_bytes()
    {
        var registry = Registry();
        var plain = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(TwoBranches(), new ExecutionOptions { OutputNodeIds = ["out", "join"] })).Outputs["join"].Values[0]!;
        // both slices are held until BOTH have started: the run only finishes if the executor started them together
        var gate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var peerA = new LocalRunner(registry, gate);
        var peerB = new LocalRunner(registry, gate);
        _ = Task.WhenAll(peerA.Running.Task, peerB.Running.Task).ContinueWith(_ => gate.TrySetResult());
        var run = await new PromptExecutor(registry).ExecuteAsync(TwoBranches(), new ExecutionOptions
        {
            OutputNodeIds = ["out", "join"],
            Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = peerA, ["b2"] = peerB },
        });
        var got = (ImageBatch)run.Outputs["join"].Values[0]!;
        Assert.That(got.Data, Is.EqualTo(plain.Data), "the same bytes as the plain run");
        Assert.That(run.Remote.Order(), Is.EqualTo(new[] { "a", "b2" }));
        Assert.That(run.Executed, Does.Contain("join").And.Not.Contain("a").And.Not.Contain("b").And.Not.Contain("b2"), "the remote nodes and what only they read did not run here");
        Assert.That((peerA.Started, peerB.Started), Is.EqualTo((1, 1)));
    }

    [Test, CancelAfter(60_000)]
    public async Task A_remote_nodes_chosen_inputs_are_computed_here_and_provided_to_its_slice()
    {
        var registry = Registry();
        var plain = (ImageBatch)(await new PromptExecutor(registry).ExecuteAsync(TwoBranches(), new ExecutionOptions { OutputNodeIds = ["out", "join"] })).Outputs["join"].Values[0]!;
        var peer = new LocalRunner(registry);
        var run = await new PromptExecutor(registry).ExecuteAsync(TwoBranches(), new ExecutionOptions
        {
            OutputNodeIds = ["out", "join"],
            Remote = new Dictionary<string, IRemoteSliceRunner> { ["b2"] = peer },
            RemoteComputeHere = new Dictionary<string, IReadOnlyList<string>> { ["b2"] = ["b"] },
        });
        Assert.That(((ImageBatch)run.Outputs["join"].Values[0]!).Data, Is.EqualTo(plain.Data), "the same bytes as the plain run");
        Assert.That(run.Executed, Does.Contain("b").And.Not.Contain("b2"), "b ran here, b2 on the peer");
        Assert.That(peer.LastProvided!.Keys, Is.EqualTo(new[] { "b" }), "the slice was given b");
        Assert.That(peer.LastExecuted, Is.EqualTo(new[] { "b2" }), "and ran only b2 (nothing upstream of b)");
        Assert.That(() => new PromptExecutor(registry).ExecuteAsync(TwoBranches(), new ExecutionOptions
        {
            Remote = new Dictionary<string, IRemoteSliceRunner> { ["b2"] = peer },
            RemoteComputeHere = new Dictionary<string, IReadOnlyList<string>> { ["b2"] = ["a"] },
        }), Throws.ArgumentException, "a node not upstream of the remote one");
    }

    [Test, CancelAfter(60_000)]
    public async Task A_failed_slice_fails_the_prompt_at_its_node_and_stops_the_others()
    {
        var registry = Registry();
        var stuck = new LocalRunner(registry, new TaskCompletionSource());   // never opens: runs until cancelled
        var broken = new LocalRunner(registry, fail: new InvalidOperationException("the peer's GPU was lost"));
        var e = Assert.ThrowsAsync<NodeExecutionException>(async () => await new PromptExecutor(registry).ExecuteAsync(TwoBranches(), new ExecutionOptions
        {
            OutputNodeIds = ["out"],
            Remote = new Dictionary<string, IRemoteSliceRunner> { ["a"] = broken, ["b2"] = stuck },
        }));
        Assert.That(e!.NodeId, Is.EqualTo("a"));
        Assert.That(e.InnerException!.Message, Is.EqualTo("the peer's GPU was lost"));
        Assert.That(stuck.Cancelled, Is.EqualTo(1), "the other slice was cancelled, not left running");
    }

    [Test, CancelAfter(60_000)]
    public async Task Cancelling_the_prompt_cancels_its_slices()
    {
        var registry = Registry();
        var stuck = new LocalRunner(registry, new TaskCompletionSource());
        using var cts = new CancellationTokenSource();
        var run = new PromptExecutor(registry).ExecuteAsync(TwoBranches(), new ExecutionOptions
        {
            OutputNodeIds = ["out"],
            Remote = new Dictionary<string, IRemoteSliceRunner> { ["b2"] = stuck },
        }, cancellationToken: cts.Token);
        await stuck.Running.Task;
        cts.Cancel();
        Assert.That(async () => await run, Throws.InstanceOf<OperationCanceledException>());
        Assert.That(stuck.Cancelled, Is.EqualTo(1));
        Assert.That(() => new PromptExecutor(registry).ExecuteAsync(TwoBranches(), new ExecutionOptions
        {
            Remote = new Dictionary<string, IRemoteSliceRunner> { ["ghost"] = stuck },
        }), Throws.ArgumentException);
    }

    [Test]
    public async Task A_provided_output_on_a_warm_executor_is_used_not_the_cache()
    {
        // The same executor first runs the whole prompt (its cache now holds blur2 computed from its own inv), then runs it again with a
        // DIFFERENT inv provided: blur2 must come from the provided picture.
        var executor = new PromptExecutor(Registry());
        var plain = (ImageBatch)(await executor.ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "blur2"] })).Outputs["blur2"].Values[0]!;
        var other = new ImageBatch(1, 16, 24, 3, Enumerable.Repeat(0.5f, 16 * 24 * 3).ToArray());
        var run = await executor.ExecuteAsync(Whole(), new ExecutionOptions
        {
            OutputNodeIds = ["out", "blur2"],
            ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["inv"] = new NodeOutputs([other], null) },
        });
        var got = (ImageBatch)run.Outputs["blur2"].Values[0]!;
        Assert.That(run.Executed, Does.Contain("blur2"), "blur2 ran on the provided picture, not taken from the cache");
        Assert.That(got.Data.All(v => Math.Abs(v - 0.5f) < 1e-6), Is.True, "a blur of a flat 0.5 picture is flat 0.5");
        Assert.That(got.Data, Is.Not.EqualTo(plain.Data));
        // and a plain run afterwards still reuses the plain results
        var again = await executor.ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "blur2"] });
        Assert.That(((ImageBatch)again.Outputs["blur2"].Values[0]!).Data, Is.EqualTo(plain.Data));
    }

    [Test]
    public async Task A_slice_run_elsewhere_and_spliced_back_gives_the_whole_prompts_bytes()
    {
        var registry = Registry();
        var plain = await new PromptExecutor(registry).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["out", "blur2"] });

        // The slice on a second executor (another device, in the hive); only the cut node's outputs come back.
        var slice = PromptSlicer.Upstream(Whole(), "inv");
        var remote = await new PromptExecutor(registry).ExecuteAsync(PromptJson.Parse(PromptJson.ToJson(slice)), new ExecutionOptions { OutputNodeIds = ["inv"] });

        // The whole prompt on a third executor with the cut node's outputs provided.
        var spliced = await new PromptExecutor(registry).ExecuteAsync(Whole(),
            new ExecutionOptions { OutputNodeIds = ["out", "blur2"], ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["inv"] = remote.Outputs["inv"] } });

        var want = (ImageBatch)plain.Outputs["blur2"].Values[0]!;
        var got = (ImageBatch)spliced.Outputs["blur2"].Values[0]!;
        Assert.That(got.Data, Is.EqualTo(want.Data), "the same bytes as the plain run");
        Assert.That(spliced.Executed, Does.Not.Contain("inv").And.Not.Contain("blur").And.Not.Contain("pic"), "nothing upstream of the provided node runs");
        Assert.That(spliced.Executed, Does.Contain("blur2"));
        Assert.That(remote.Executed.Order(), Is.EqualTo(new[] { "blur", "inv", "pic" }));
    }

    /// <summary>The cross-peer content key: the same work keys the same whatever the node ids; any value, upstream change, model identity, backend or run setting changes it.</summary>
    [Test]
    public void The_content_key_follows_the_work_not_the_node_ids()
    {
        var executor = new PromptExecutor(Registry());
        string K(PromptGraph g, string id, string backend = "webgpu", Func<PromptNode, string?>? identity = null, IReadOnlyDictionary<string, string>? settings = null) =>
            executor.ContentKey(g, id, backend, identity, settings)!;
        var g = Whole();
        string key = K(g, "inv");
        Assert.That(key, Has.Length.EqualTo(64));
        Assert.That(K(Whole(), "inv"), Is.EqualTo(key), "deterministic");

        // The same work under other node ids (another peer's prompt) keys the same.
        var renamed = new PromptGraph();
        renamed.Add("10", "EmptyImage", ("width", 24L), ("height", 16L), ("batch_size", 1L), ("color", 0x3366CCL));
        renamed.Add("11", "ImageBlur", ("image", PromptInput.Link("10")), ("sigma", 1.7), ("blur_radius", 3L));
        renamed.Add("12", "ImageInvert", ("image", PromptInput.Link("11")));
        Assert.That(K(renamed, "12"), Is.EqualTo(key), "ids and input order do not matter");
        // An int given as a float is the same value once coerced, as the cache's own signature treats it.
        renamed.Nodes["11"].Inputs["blur_radius"] = PromptInput.Value(3.0);
        Assert.That(K(renamed, "12"), Is.EqualTo(key));

        var changed = Whole();
        changed.Nodes["pic"].Inputs["color"] = PromptInput.Value(0x3366CDL);
        Assert.That(K(changed, "inv"), Is.Not.EqualTo(key), "an upstream value changes it");
        Assert.That(K(changed, "side"), Is.EqualTo(K(Whole(), "side")), "a node that does not read the change keeps its key");
        Assert.That(K(g, "inv", backend: "cuda"), Is.Not.EqualTo(key), "the backend is part of it");
        Assert.That(K(g, "inv", identity: n => n.ClassType == "EmptyImage" ? "file=a" : null), Is.Not.EqualTo(key), "a node's resolved identity is part of it");
        Assert.That(K(g, "inv", settings: new Dictionary<string, string> { [RunSettings.Ltx2ComfyFp8Lora] = "true" }), Is.Not.EqualTo(key), "run settings are part of it");
    }

    /// <summary>A model name resolves to where the file opens from, so peers that map one name to different files get different keys.</summary>
    [Test]
    public void A_model_name_keys_by_the_file_it_resolves_to()
    {
        string name = "slicer-test-" + Guid.NewGuid().ToString("N") + ".safetensors";
        var node = new PromptGraph().Add("u", "UNETLoader", ("unet_name", name), ("weight_dtype", "default"));
        Assert.That(SpawnGen.Nodes.ML.ModelIdentity.Of(node), Is.Null, "an unknown name adds nothing");
        SpawnGen.Nodes.ML.ModelFolders.AddHosted(SpawnGen.Nodes.ML.ModelFolders.DiffusionModels, name, "some-org/some-repo", "split/" + name);
        Assert.That(SpawnGen.Nodes.ML.ModelIdentity.Of(node), Is.EqualTo($"unet_name=diffusion_models:some-org/some-repo/split/{name}"));
    }

    /// <summary>
    /// A checkpoint name is the files its load opens: a single-file checkpoint that file, an ONNX checkpoint folder its text encoder, UNet (and
    /// its external data) and VAE decoder. Before 2026-11-30 a folder resolved to "" and the hive could not place any SD sampler.
    /// </summary>
    [Test]
    public void A_checkpoint_name_keys_by_the_files_its_load_opens()
    {
        static string? Of(string ckpt) => SpawnGen.Nodes.ML.ModelIdentity.Of(new PromptGraph().Add("c", "CheckpointLoaderSimple", ("ckpt_name", ckpt)));
        Assert.That(Of("sd_turbo"), Is.EqualTo("ckpt_name=checkpoints:schmuell/sd-turbo-ort-web/text_encoder/model.onnx;ckpt_name=checkpoints:schmuell/sd-turbo-ort-web/unet/model.onnx;ckpt_name=checkpoints:schmuell/sd-turbo-ort-web/vae_decoder/model.onnx"));
        Assert.That(Of("sd_v1-5"), Does.Contain("a420/stable-diffusion-v1-5_onnx/unet/model.onnx_data"), "the UNet's external data");
        Assert.That(Of("sd_turbo.safetensors"), Is.EqualTo("ckpt_name=checkpoints:stabilityai/sd-turbo/sd_turbo.safetensors"));
    }

    /// <summary>The desktop advertises the ids of downloaded weights too (its hub cache), not only its models folder's hashed files.</summary>
    [Test]
    public async Task The_desktop_knows_the_content_of_its_downloaded_models()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-hubids-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var source = new SpawnGen.Nodes.ML.DesktopModelSource(root, SpawnGen.Nodes.ML.MlRuntime.RepoFolders);
            var store = (SpawnDev.ILGPU.ML.Hub.FileModelStore)source.Remote.Store;
            string key = source.Remote.CacheKey("some-org/some-repo", "unet/model.onnx"), sha = new string('a', 64), other = new string('b', 64);
            await store.PutAsync(key, new MemoryStream([1, 2, 3]));
            await store.SetContentIdAsync(key, new SpawnDev.ILGPU.ML.Hub.ModelContentId(sha, null));
            string unrecorded = source.Remote.CacheKey("some-org/some-repo", "vae_decoder/model.onnx");
            await store.PutAsync(unrecorded, new MemoryStream([4, 5]));
            Assert.That(await source.KnownContentIdsAsync(), Is.EqualTo(new[] { "sha256:" + sha }), "the recorded download; nothing for the one without a record");
            Assert.That(await source.KnownContentIdsAsync(), Does.Not.Contain("sha256:" + other));
        }
        finally { try { Directory.Delete(root, true); } catch (IOException) { } }
    }

    /// <summary>
    /// Cross-peer identity is by content: a models-folder file's sha256 (hashed once, remembered by path, size and time, hashed again when it
    /// changes), and nothing to share with when a named model's content is unknown (a hosted file, for now).
    /// </summary>
    [Test]
    public async Task Sharing_keys_a_model_by_its_content_and_refuses_an_unknown_one()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-ids-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path.Combine(root, "diffusion_models"));
        try
        {
            string name = "ids-" + Guid.NewGuid().ToString("N")[..8] + ".safetensors";
            var path = Path.Combine(root, "diffusion_models", name);
            await File.WriteAllBytesAsync(path, [1, 2, 3, 4, 5]);
            SpawnGen.Nodes.ML.ModelFolders.Scan(root);
            var source = new SpawnGen.Nodes.ML.DesktopModelSource(root, SpawnGen.Nodes.ML.MlRuntime.RepoFolders);
            var (repo, file) = SpawnGen.Nodes.ML.ModelFolders.Locate(SpawnGen.Nodes.ML.ModelFolders.DiffusionModels, name);
            string want = "sha256:" + Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(new byte[] { 1, 2, 3, 4, 5 })).ToLowerInvariant();
            Assert.That(await source.GetContentIdAsync(repo, file), Is.EqualTo(want));
            Assert.That(File.ReadAllText(Path.Combine(root, ".spawngen-content-ids.json")), Does.Contain(want), "remembered");
            Assert.That(await source.GetContentIdAsync(repo, file), Is.EqualTo(want), "from the record");

            var g = new PromptGraph();
            g.Add("u", "UNETLoader", ("unet_name", name), ("weight_dtype", "default"));
            var identity = await SpawnGen.Nodes.ML.ModelIdentity.ForSharingAsync(g, source.GetContentIdAsync);
            Assert.That(identity, Is.Not.Null);
            Assert.That(identity!(g.Nodes["u"]), Is.EqualTo($"unet_name=diffusion_models:{want}"));

            // The same name with other bytes (another peer's file, or this one edited): another identity.
            await File.WriteAllBytesAsync(path, [9, 9, 9]);
            File.SetLastWriteTimeUtc(path, DateTime.UtcNow.AddMinutes(1));
            var edited = await SpawnGen.Nodes.ML.ModelIdentity.ForSharingAsync(g, source.GetContentIdAsync);
            Assert.That(edited!(g.Nodes["u"]), Is.Not.EqualTo(identity(g.Nodes["u"])));

            // A hosted file (no content id yet): nothing to share with.
            string hosted = "ids-hosted-" + Guid.NewGuid().ToString("N")[..8] + ".safetensors";
            SpawnGen.Nodes.ML.ModelFolders.AddHosted(SpawnGen.Nodes.ML.ModelFolders.DiffusionModels, hosted, "some-org/some-repo", hosted);
            var h = new PromptGraph();
            h.Add("u", "UNETLoader", ("unet_name", hosted), ("weight_dtype", "default"));
            Assert.That(await SpawnGen.Nodes.ML.ModelIdentity.ForSharingAsync(h, source.GetContentIdAsync), Is.Null);
        }
        finally { Directory.Delete(root, true); }
    }

    [Test]
    public async Task A_slices_models_are_named_by_content_and_size_for_the_hive()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-models-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(Path.Combine(root, "diffusion_models"));
        Directory.CreateDirectory(Path.Combine(root, "text_encoders"));
        try
        {
            string dit = "m-" + Guid.NewGuid().ToString("N")[..8] + ".safetensors", te = "t-" + Guid.NewGuid().ToString("N")[..8] + ".safetensors";
            await File.WriteAllBytesAsync(Path.Combine(root, "diffusion_models", dit), new byte[300]);
            await File.WriteAllBytesAsync(Path.Combine(root, "text_encoders", te), new byte[120]);
            SpawnGen.Nodes.ML.ModelFolders.Scan(root);
            var source = new SpawnGen.Nodes.ML.DesktopModelSource(root, SpawnGen.Nodes.ML.MlRuntime.RepoFolders);
            static string Sha(int n) => "sha256:" + Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(new byte[n])).ToLowerInvariant();
            var g = new PromptGraph();
            g.Add("u", "UNETLoader", ("unet_name", dit), ("weight_dtype", "default"));
            g.Add("c", "CLIPLoader", ("clip_name", te), ("type", "stable_diffusion"), ("device", "default"));
            g.Add("c2", "CLIPLoader", ("clip_name", te), ("type", "stable_diffusion"), ("device", "default"));   // the same file twice: once
            var models = await SpawnGen.Nodes.ML.ModelIdentity.ModelsAsync(g, source);
            Assert.That(models!.OrderBy(m => m.Bytes), Is.EqualTo(new[] { (Sha(120), 120L), (Sha(300), 300L) }));
            // a model whose content is unknown (hosted, not downloaded): no model set, so the slice is not placed
            string hosted = "h-" + Guid.NewGuid().ToString("N")[..8] + ".safetensors";
            SpawnGen.Nodes.ML.ModelFolders.AddHosted(SpawnGen.Nodes.ML.ModelFolders.DiffusionModels, hosted, "some-org/some-repo", hosted);
            g.Add("u2", "UNETLoader", ("unet_name", hosted), ("weight_dtype", "default"));
            Assert.That(await SpawnGen.Nodes.ML.ModelIdentity.ModelsAsync(g, source), Is.Null);
        }
        finally { Directory.Delete(root, true); }
    }

    /// <summary>
    /// A hosted file's content id (ML 5.8.44): downloaded through the desktop source into a fresh cache, it is the sha256 of the bytes OpenAsync
    /// returned. Needs the network (distilgpt2's config.json from Hugging Face, a few hundred bytes).
    /// </summary>
    [Test, Explicit("Downloads a small file from Hugging Face.")]
    public async Task A_downloaded_files_content_id_is_the_sha256_of_its_bytes()
    {
        var root = Path.Combine(Path.GetTempPath(), "spawngen-hosted-" + Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(root);
        try
        {
            var source = new SpawnGen.Nodes.ML.DesktopModelSource(root, new Dictionary<string, string>());
            byte[] bytes;
            await using (var s = await source.OpenAsync("distilbert/distilgpt2", "config.json"))
            using (var ms = new MemoryStream()) { await s.CopyToAsync(ms); bytes = ms.ToArray(); }
            string want = "sha256:" + Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(bytes)).ToLowerInvariant();
            var id = await source.GetContentIdAsync("distilbert/distilgpt2", "config.json");
            TestContext.Out.WriteLine($"{bytes.Length} bytes; content id {id}");
            Assert.That(id, Is.EqualTo(want));
        }
        finally { try { Directory.Delete(root, true); } catch { } }
    }

    [Test]
    public void Provided_outputs_for_a_node_not_in_the_prompt_are_refused()
    {
        var outputs = new PromptExecutor(Registry()).ExecuteAsync(Whole(), new ExecutionOptions { OutputNodeIds = ["inv"] }).Result.Outputs["inv"];
        Assert.That(async () => await new PromptExecutor(Registry()).ExecuteAsync(Whole(),
            new ExecutionOptions { ProvidedOutputs = new Dictionary<string, NodeOutputs> { ["ghost"] = outputs } }), Throws.ArgumentException);
    }
}
