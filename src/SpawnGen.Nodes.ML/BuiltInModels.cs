using SpawnDev.ILGPU.ML.Ltx;
using SpawnGen.Engine.Graph;

namespace SpawnGen.Nodes.ML;

/// <summary>
/// The model files a one-node model (LTX-Video, FLUX.2 Klein, ...) loads for its widget values, by node type. ModelIdentity counts them like a
/// loader's files, so the hive can name such a node's slice by the content of its weights and send the whole node to another device
/// (TJ, 2026-12-07: the hive did nothing on the Examples, most of which are one-node models). Each list is checked against the files the
/// library really opens (BuiltInModelsTests, a recording model source): a list that drifts from the library fails there.
/// </summary>
public static class BuiltInModels
{
    static readonly Dictionary<string, Func<PromptNode, IEnumerable<(string Repo, string File)>>> Lists = new(StringComparer.Ordinal)
    {
        ["LtxVideo"] = LtxVideoFiles,
        ["Flux2Klein"] = Flux2KleinFiles,
    };

    /// <summary>Whether <paramref name="classType"/> is a one-node model whose files are listed here.</summary>
    public static bool Has(string classType) => Lists.ContainsKey(classType);

    /// <summary>The files <paramref name="node"/> loads (repo, path in the repo); empty for a node type not listed here.</summary>
    public static IEnumerable<(string Repo, string File)> FilesOf(PromptNode node) =>
        Lists.TryGetValue(node.ClassType, out var list) ? list(node) : [];

    static string Text(PromptNode node, string input, string fallback) =>
        node.Inputs.TryGetValue(input, out var v) && !v.IsLink && v.Literal is string s && s.Length > 0 ? s : fallback;

    static bool Flag(PromptNode node, string input) =>
        node.Inputs.TryGetValue(input, out var v) && !v.IsLink && v.Literal is true;

    static bool Linked(PromptNode node, string input) => node.Inputs.TryGetValue(input, out var v) && v.IsLink;

    // LtxVideo.ExecuteAsync: LtxPaths.InRepo(DitFile(precision)); the VAE encoder only with a start or end picture, the upsampler only with upscale
    static IEnumerable<(string, string)> LtxVideoFiles(PromptNode node)
    {
        var paths = LtxPaths.InRepo(LtxPaths.DitFile(Text(node, "precision", "q8") == "bf16" ? "bf16" : "q8"));
        const string repo = LtxPipeline.DefaultRepo;
        yield return (repo, paths.TextEncoder);
        yield return (repo, paths.Tokenizer);
        yield return (repo, paths.Dit);
        yield return (repo, paths.Vae);
        if ((Linked(node, "start_image") || Linked(node, "end_image")) && paths.VaeEncoder is { } encoder) yield return (repo, encoder);
        if (Flag(node, "upscale") && paths.Upsampler is { } upsampler) yield return (repo, upsampler);
    }

    // Flux2Klein.ExecuteAsync: Flux2Pipeline.CreateAsync(..., Flux2Klein.Repo, ..., bits); the list was read from a recorded run (BuiltInModelsTests)
    static IEnumerable<(string, string)> Flux2KleinFiles(PromptNode node)
    {
        string q = Text(node, "weights", "4-bit") == "8-bit" ? "q8" : "q4";
        const string repo = Flux2Klein.Repo;
        yield return (repo, $"text_encoder_{q}.safetensors");
        yield return (repo, "tokenizer.json");
        yield return (repo, $"transformer_{q}.safetensors");
        yield return (repo, "vae_decoder.onnx");
        yield return (repo, "vae_norm.json");
        if (Linked(node, "reference_images")) yield return (repo, "vae_encoder.onnx");
    }
}
