# SpawnGen

A ComfyUI-class node-graph studio for generative ML, written in C#. ML runs on
[SpawnDev.ILGPU.ML](https://www.nuget.org/packages/SpawnDev.ILGPU.ML): **WebGPU in the browser, CUDA/OpenCL on the desktop**, no Python.
Extensibility is C# node packs instead of Python custom nodes.

**Try it in your browser (WebGPU): https://lostbeard.github.io/SpawnGen/** (the same build is mirrored on Hugging Face:
https://lostbeard-spawngen.static.hf.space/)
The page runs the whole engine locally in your browser; models download from Hugging Face on first use and are cached by the browser.
Reporting an issue? **Settings > Build** shows which build you ran (commit, build time, library versions); its *Copy build info* button
puts that and your browser on the clipboard, to paste into the report.

One editor, three ways to run it, the same ComfyUI workflow files on all of them:

| Where | How |
|---|---|
| Browser, nothing to install | the GitHub Pages build above (or `src/SpawnGen.Studio` served by any static host) |
| Desktop app | `src/SpawnGen.Desktop`: a Photino window over an in-process server, native CUDA/OpenCL |
| Server | `src/SpawnGen.Server`: ComfyUI-shaped HTTP + WebSocket API (`/prompt`, `/queue`, `/history`, `/object_info`, `/view`, `/upload/image`, `/userdata`, `/settings`, `/ws`, each also under `/api`); also serves the Studio |

How close to ComfyUI it is, feature by feature, is in [docs/PARITY.md](docs/PARITY.md); what comes next and what it waits on, in [docs/PLANS.md](docs/PLANS.md). Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## What it can do today

- **Image generation**: SD-Turbo, Stable Diffusion 1.5 (any Optimum-style ONNX export, listed in `checkpoints.json`), FLUX.2 Klein 4B and FLUX 3 Klein 5.6B (text to image and editing from reference pictures). 11 samplers, 6 schedulers,
  KSampler (Advanced), SamplerCustom and the sigma nodes, conditioning nodes (area, mask, combine ...), inpainting, latent upscale, prompt emphasis `(word:1.3)`, latent preview while sampling.
- **Video**: LTX-Video 2B (text to video and picture to video, the 0.9.8 two-pass upscale; long clips decode in tiles, e.g.
  1024x768 x 257 frames in the browser), LTX-2 (video with audio, ComfyUI's LTXV nodes), Wan 2.2; Create / Save / Load Video and
  animated WebP saves that match ComfyUI's files. Load Video reads VP9 and AV1 in WebM, MKV, MP4, MOV and IVF (with Opus, Vorbis or AAC
  sound) frame for frame as ComfyUI's LoadVideo does; Save Video writes VP9 or AV1 (with motion frames).
- **Vision**: upscale, background removal, depth (Depth Anything V2), style transfer, pose (MoveNet), object detection (YOLOv8n), image classification (MobileNetV2), CLIP label matching.
- **3D**: Image to 3D with TRELLIS.2 (a picture becomes a textured .glb, in the browser too; about 10 GB of weights the first time), Save / Preview 3D Model, a built-in 3D viewer, and tools for your own 3D files (GLB, OBJ, STL): merge, rotate, weld, smooth, close holes, take triangles away, remesh (also into one solid body for 3D printing).
- **Audio and text**: Kokoro text to speech, Parakeet speech to text, local LLM text generation (small GGUF chat models) whose output can feed a prompt.
- **Over 100 nodes in all, most of them plain host code**: image ops, masks, latents, strings, math, primitives, Reroute / Note / groups, Preview Any.
- **Editor**: node library sidebar, search, undo/redo, copy/paste, groups, colours, workflow tabs with autosave, minimap, settings (link style, snap to grid), history panel with sound and picture players,
  mask editor for Load Image, ComfyUI workflow import/export (PNGs carry their workflow, drop one on the canvas to open it).
- **Examples menu** with 17 ready workflows to start from (image, video, 3D, speech, LLM prompt, vision).
- **Custom nodes in C#**: [docs/CUSTOM_NODES.md](docs/CUSTOM_NODES.md), example pack in `samples/SpawnGen.SampleNodes`.
- **Hive: your devices share the work.** Browsers, the desktop app and the server join one hive (pair with a 6-digit code, or scan a QR
  code); a prompt's sampler runs on the device that finishes it first, the rest stays local. Devices meet through hub.spawndev.com (STUN, and a
  TURN relay when there is no direct path). Owners, co-owners and takeover keep the hive manageable if a device is lost.
  [docs/HIVE.md](docs/HIVE.md).

## Run it

```powershell
dotnet run --project src/SpawnGen.Server -c Release --urls http://localhost:8188
```

Open http://localhost:8188 for the Studio; the same address is the API. Models, inputs and results live under
`%LOCALAPPDATA%\SpawnGen` (`models`, `input`, `output`, `temp`, `custom_nodes`, and `user`: saved workflows and settings); change them with `SpawnGen__ModelsPath`, `SpawnGen__OutputPath`, `SpawnGen__InputPath`, `SpawnGen__TempPath`,
`SpawnGen__CustomNodesPath`, `SpawnGen__UserPath` (environment variables or `--SpawnGen:ModelsPath=...`). Models that are not on disk download from Hugging Face on first use into `models\hub`.
The Studio alone (the browser engine, no server) is static files: `dotnet publish src/SpawnGen.Studio -c Release -o out/studio`, then
serve `out/studio/wwwroot` with any static server (`node tools/serve-static.js out/studio/wwwroot 5280`).

To add another Stable Diffusion checkpoint, put a `checkpoints.json` in the models folder:

```json
{ "my_sd15": { "repo": "owner/some-sd15-onnx-export", "textWidth": 768, "unetData": "unet/model.onnx_data" } }
```

## Build and test

```powershell
dotnet test SpawnGen.slnx -c Release
```

Use Release for any real ML work: Debug and Release produce different ILGPU IR. Tests that need a GPU and model files are marked `Explicit` (run them by name with
`--filter "Name=..."` and set `SPAWNGEN_MODELS` to the models folder); they save pictures and sounds that are meant to be looked at.
`tools/studio-browser-test` drives the real page in headless Chrome (`npm install`, then `npm run test:...`; see its README).

Builds for people without .NET: `tools/package.sh [win-x64 linux-x64 osx-arm64]` publishes the desktop app (`SpawnGen.exe`, the Studio in a native
window) and the server (`SpawnGen.Server.exe`), self-contained, into `artifacts/`; each folder runs from anywhere. The "Package desktop builds" workflow
(run by hand in Actions) builds all three platforms. Linux's desktop app needs WebKitGTK (libwebkit2gtk-4.1); the macOS build is unsigned.

The browser build is compiled to native WebAssembly (AOT) for the hosted version: `dotnet publish src/SpawnGen.Studio -c Release -p:StudioAot=true` (needs `dotnet workload install wasm-tools`,
takes about an hour; the GitHub Pages workflow does it). An ordinary build interprets the C#, which is fine for development and far slower for big graphs.
After a package version change, delete `obj/` and `bin/` before a local AOT publish: an incremental AOT build can keep a stale AOT image of the old
assembly, and the page then dies at start-up (`aot-runtime.c ... mono_wasm_load_runtime () failed`). The hosted builds start from a clean checkout.
Deploying: the "Deploy Studio to GitHub Pages" workflow (run by hand), then `tools/hf-space/publish.sh <pages run id>` puts the same build on the
Hugging Face Space.

## Writing a node

```csharp
[Node(Category = "latent")]
public sealed class EmptyLatentImage
{
    public LatentBatch Execute(
        [Input(Min = 16, Max = 8192, Step = 8)] int width = 512,
        [Input(Min = 16, Max = 8192, Step = 8)] int height = 512,
        int batchSize = 1) => new(batchSize, 4, height / 8, width / 8);
}
```

The schema (widgets, ranges, socket types, output names) is derived from the signature. Register with
`new NodeRegistry().Add<EmptyLatentImage>()` or `.AddAssembly(assembly)`, then run a `PromptGraph` (or
`PromptJson.Parse(comfyApiJson)`) through a `PromptExecutor`.

## License

MIT. Model weights keep their own licences (FLUX.2 Klein is Apache-2.0; check each model's page).
