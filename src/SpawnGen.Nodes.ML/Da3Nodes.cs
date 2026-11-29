using System.Collections;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU.ML.DepthAnything3;
using SpawnGen.Engine.Nodes;
using SpawnGen.Engine.Types;

namespace SpawnGen.Nodes.ML;

// Written clean-room (docs/CLEANROOM.md) from ComfyUI's /object_info entries for LoadDA3Model, DA3Inference and DA3Render and the black-box
// runs 17 / 18 (docs/PLANS.md, "Depth Anything 3"), with SpawnDev.ILGPU.ML's Da3Mono doing the model, the preprocessing and the renders (its
// rules are the measured ones: 8-bit truncation, one Lanczos step to the multiple-of-14 size, no sky fill in the inference, sky threshold 0.3,
// v2_style's bounds from quantiles, which ComfyUI samples at random).

/// <summary>DA3_MODEL: a Depth Anything 3 file from the geometry_estimation folder, loaded on first use.</summary>
[Socket("DA3_MODEL")]
public sealed class Da3ModelHandle(string name, string repo, string file)
{
    public string Name { get; } = name;
    public string Repo { get; } = repo;
    public string File { get; } = file;
}

/// <summary>
/// DA3_GEOMETRY: what Run Depth Anything 3 gives for one picture: depth and sky at the picture's size (on the device), and the picture. A tensor
/// collection, so the result cache frees its device buffers with it.
/// </summary>
[Socket("DA3_GEOMETRY")]
public sealed class Da3Geometry(MaskBatch depth, MaskBatch sky, ImageBatch image) : IEnumerable<HostTensor>
{
    public MaskBatch Depth { get; } = depth;
    public MaskBatch Sky { get; } = sky;
    public ImageBatch Image { get; } = image;
    public int Height => Depth.Height;
    public int Width => Depth.Width;

    public IEnumerator<HostTensor> GetEnumerator() { yield return Depth; yield return Sky; }
    IEnumerator IEnumerable.GetEnumerator() => GetEnumerator();
}

[Node("LoadDA3Model", Category = "model/loaders", DisplayName = "Load Depth Anything 3", OutputNames = ["DA3_MODEL"])]
public sealed class LoadDA3Model
{
    public static string[] ModelNames() => ModelFolders.Names(ModelFolders.GeometryEstimation);

    public Da3ModelHandle Execute([Input(Name = "model_name", OptionsProvider = nameof(ModelNames))] string modelName,
        [Input(Name = "weight_dtype", Options = ["default", "fp16", "bf16", "fp32"])] string weightDtype = "default")
    {
        if (weightDtype != "default")
            throw new NotSupportedException($"Load Depth Anything 3: weight_dtype '{weightDtype}' is not measured against ComfyUI yet; use 'default'.");
        var (repo, file) = ModelFolders.Locate(ModelFolders.GeometryEstimation, modelName);
        return new Da3ModelHandle(modelName, repo, file);
    }
}

/// <summary>
/// Run Depth Anything 3 (mono): depth and sky for the picture at its own size. Measured with ComfyUI (runs 17 / 18, depth_anything_3_mono_large,
/// 504, upper_bound_resize): the model input is ComfyUI's bit for bit, depth to ~1e-6. lower_bound_resize, multiview mode and batches of
/// more than one picture are refused until measured.
/// </summary>
[Node("DA3Inference", Category = "image/geometry estimation", DisplayName = "Run Depth Anything 3", OutputNames = ["da3_geometry"],
    Description = "Run Depth Anything 3 on an image. In multi-view mode each image is treated as a separate view of the same scene."), DeviceTensors]
public sealed class DA3Inference
{
    public static IEnumerable<DynamicOption> Modes() =>
    [
        new("mono"),
        new("multiview",
            DynamicInput.Combo("ref_view_strategy", ["saddle_balanced", "saddle_sim_range", "first", "middle"], "saddle_balanced",
                "Which view acts as the geometric anchor.\n- saddle_balanced: the view most 'average' across all others (best general choice).\n- saddle_sim_range: the view most visually distinct from the others.\n- first / middle: fixed positional picks."),
            DynamicInput.Combo("pose_method", ["cam_dec", "ray_pose"], "cam_dec",
                "How the camera field-of-view is estimated (for Small/Base models only).\n- cam_dec: learned from image features.\n- ray_pose: derived geometrically from the model's 3D ray output.\nAffects perspective correctness of the 3D output. Try both if results look distorted.")),
    ];

    public async Task<Da3Geometry> ExecuteAsync([Input(Name = "da3_model")] Da3ModelHandle da3Model, ImageBatch image, IServiceProvider services,
        [Input(Min = 140, Max = 2520, Step = 14, Tooltip = "Resolution the model runs at (longest side, multiple of 14).\nLower = faster / less VRAM.\nHigher = more detail.\nOutput is upsampled back to the original size.")]
        int resolution = 504,
        [Input(Name = "resize_method", Options = ["upper_bound_resize", "lower_bound_resize"], Tooltip = "upper_bound_resize: scale so the longest side = resolution (caps memory, default).\nlower_bound_resize: scale so the shortest side = resolution (preserves more detail on tall/wide images, uses more memory).")]
        string resizeMethod = "upper_bound_resize",
        [DynamicCombo(nameof(Modes)), Input(Tooltip = "mono: single view image (works with any model variant).\nmultiview: all images processed together for geometric consistency + camera pose (for Small/Base models only).")]
        DynamicChoice? mode = null)
    {
        if ((mode?.Key ?? "mono") != "mono") throw new NotSupportedException("Run Depth Anything 3: multiview mode is for Small/Base models, which SpawnGen does not run yet; use mono.");
        if (resizeMethod != "upper_bound_resize") throw new NotSupportedException("Run Depth Anything 3: lower_bound_resize is not measured against ComfyUI yet; use upper_bound_resize.");
        if (image.Batch != 1) throw new NotSupportedException($"Run Depth Anything 3: one picture at a time so far (this batch has {image.Batch}); how ComfyUI runs a batch in mono mode is not measured.");
        if (image.Channels != 3) throw new NotSupportedException($"Run Depth Anything 3 takes an RGB picture; this one has {image.Channels} channels.");
        var runtime = (MlRuntime)services.GetService(typeof(MlRuntime))!;
        var acc = runtime.Accelerator;
        var model = await runtime.GetOrLoadPipelineAsync($"da3:{da3Model.Repo}/{da3Model.File}", async () =>
        {
            await using var stream = await runtime.ModelSource.OpenAsync(da3Model.Repo, da3Model.File);
            return await Da3Mono.LoadAsync(acc, stream);
        });
        int H = image.Height, W = image.Width, plane = H * W;
        var pixels = await image.ToDeviceAsync(acc);
        var (depth, sky) = await model.EstimateAsync(pixels.SubView(0, 3L * plane), H, W, resolution);
        // the model's views are reused by its next call: copy them into buffers this geometry owns
        var depthBuffer = acc.Allocate1D<float>(plane);
        var skyBuffer = acc.Allocate1D<float>(plane);
        depthBuffer.View.CopyFrom(depth.SubView(0, plane));
        skyBuffer.View.CopyFrom(sky.SubView(0, plane));
        await acc.SynchronizeAsync();
        return new Da3Geometry(MaskBatch.FromDevice(1, H, W, depthBuffer), MaskBatch.FromDevice(1, H, W, skyBuffer), image);
    }
}

/// <summary>
/// Render Depth Anything 3: depth (v2_style or min_max, with or without the sky clip), depth through the Turbo colour map, or the sky mask, as an
/// IMAGE at the picture's size. Measured with ComfyUI (runs 17 / 18 / 19): min_max (grey and Turbo) and the sky mask exactly; v2_style to ComfyUI's own sampling
/// noise (its 1% / 99% bounds come from a random sample: two of its renders of one depth differ by up to 7e-4). The raw normalisation and the
/// confidence map (Small/Base models) are refused.
/// </summary>
[Node("DA3Render", Category = "image/geometry estimation", DisplayName = "Render Depth Anything 3", OutputNames = ["IMAGE"],
    Description = "Render a depth map, confidence map, or sky mask from Depth Anything 3 geometry data."), DeviceTensors]
public sealed class DA3Render
{
    const string NormalizationTip = "- v2_style: mean/std normalisation for perceptually balanced results (default).\n- min_max: stretches the full depth range to [0, 1] for maximum contrast.\n- raw: no scaling,preserves metric units for Metric model.";
    const string SkyClipTip = "Clip sky-region depth to the 99th percentile of foreground depth before normalisation. Requires a sky key in the da3_geometry input (for Mono/Metric models only).";

    public static IEnumerable<DynamicOption> Outputs() =>
    [
        new("depth", DynamicInput.Combo("normalization", ["v2_style", "min_max", "raw"], "v2_style", NormalizationTip), DynamicInput.Boolean("apply_sky_clip", false, SkyClipTip)),
        new("depth_colored", DynamicInput.Combo("normalization", ["v2_style", "min_max", "raw"], "v2_style", NormalizationTip), DynamicInput.Boolean("apply_sky_clip", false, SkyClipTip)),
        new("sky_mask", DynamicInput.Boolean("colored", false, "Apply the Turbo colormap to the sky mask.")),
        new("confidence", DynamicInput.Boolean("colored", false, "Apply the Turbo colormap to the confidence map.")),
    ];

    public async Task<ImageBatch> ExecuteAsync([Input(Name = "da3_geometry")] Da3Geometry da3Geometry, IServiceProvider services,
        [DynamicCombo(nameof(Outputs)), Input(Tooltip = "- depth: normalised greyscale depth image.\n- depth_colored: depth mapped through the Turbo colormap.\n- sky_mask: sky probability in [0, 1] (for Mono/Metric models only).\n- confidence: normalised depth confidence (for Small/Base models only).")]
        DynamicChoice output)
    {
        // what is not measured is refused before any GPU work (ComfyUI's own message for the confidence map)
        switch (output.Key)
        {
            case "depth" or "depth_colored":
                if (output.Get("normalization", "v2_style") is not ("v2_style" or "min_max") and var n)
                    throw new NotSupportedException($"Render Depth Anything 3: {output.Key} with '{n}' is not measured against ComfyUI yet.");
                break;
            case "sky_mask": break;
            case "confidence": throw new NotSupportedException("da3_geometry has no confidence output; run with Small/Base models.");
            default: throw new ArgumentException($"Unknown output '{output.Key}'.");
        }
        var runtime = (MlRuntime)services.GetService(typeof(MlRuntime))!;
        var acc = runtime.Accelerator;
        int plane = da3Geometry.Height * da3Geometry.Width;
        var depth = (await da3Geometry.Depth.ToDeviceAsync(acc)).SubView(0, plane);
        var sky = (await da3Geometry.Sky.ToDeviceAsync(acc)).SubView(0, plane);
        var result = acc.Allocate1D<float>(3L * plane);
        switch (output.Key)
        {
            case "depth" or "depth_colored":
            {
                string norm = output.Get("normalization", "v2_style");
                bool clip = output.Get("apply_sky_clip", false), turbo = output.Key == "depth_colored";
                // v2_style leaves the sky out of its bounds (and renders it 0) with or without the sky clip (measured, run 18); the clip option
                // only changes min_max (run 18 / 19).
                if (norm == "v2_style") await new Da3Renderer(acc).RenderV2Async(depth, result.View, plane, turbo, sky);
                else if (norm == "min_max") await new Da3Renderer(acc).RenderMinMaxAsync(depth, result.View, plane, clip ? sky : null, turbo);
                break;
            }
            default:   // sky_mask (checked above)
                new Da3Renderer(acc).RenderSkyMask(sky, result.View, plane, output.Get("colored", false));
                break;
        }
        await acc.SynchronizeAsync();
        return ImageBatch.FromDevice(1, da3Geometry.Height, da3Geometry.Width, 3, result);
    }
}
