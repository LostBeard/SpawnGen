# Studio browser test

Drives the running Studio in headless Chrome with real pointer and keyboard events (drag, wheel zoom, double-click search, in-place
widget editing, save/open workflow, context menu) and checks the result through the toolbar status and the saved workflow JSON.
Screenshots go to `out/` (ignored by git).

```powershell
dotnet publish ../../src/SpawnGen.Studio -c Release -o ../../out/studio          # the Studio as static files (there is no dev server
node ../serve-static.js ../../out/studio/wwwroot 5280                            #   since the move to SpawnJS.RazorRenderer)
npm install                                                                      # once
npm test                                                                         # in another terminal
```

Environment: `STUDIO_URL` (default `http://localhost:5280/`), `CHROME_PATH` (default the Windows Chrome install path).
The click coordinates assume a 1600x900 viewport and the starter graph, so they are fixed in the script. Run `drive.js` against the Studio alone (5280) or the server-hosted one via `STUDIO_URL`.
`tools/serve-static.js <folder> <port>` serves a publish (a missing file is a 404, logged; it also serves an app from a subfolder, e.g. a
Pages layout under `/SpawnGen/`). The drives that use the server's API (`/prompt`, `/userdata`: drive-templates, drive-menus,
drive-workflows, drive-choices) need the Studio hosted by `SpawnGen.Server`; on a static host they fail on those requests.

## Drives

Each `drive-*.js` checks one area and prints PASS / FAIL lines; most also fail on any browser error. The ones run before a deploy:
drive.js, drive-tabs, drive-boot-retry, drive-appmode, drive-compositor, drive-upload, drive-text, drive-settings, drive-maskeditor,
drive-props, and `drive-site-examples.js` (every Examples entry run to the end; `ONLY` narrows it). The models live in the Chrome profile
`out/site-profile` (~200 GB, kept; see `out/README-KEEP.md`). Each origin (host:port) keeps its own copy of the models, so use the same
port for local checks.

`drive-example-variants.js` runs one example with changed settings (`EXAMPLE`, `SET` = a JSON list of node-id -> widget changes) and
records what the run did. Options:
- `NODETIMES=1`: per-node times; the run's own completion line marks it finished. `EXTRA_QUERY`: extra Studio switches
  (`unetwall=1`, `unetprofile=1`, `vaerelease=0`, `shadercache=clear`, ...; see PLANS.md's start-here notes).
- `KEEP_RESULTS=1`: result pictures to `out/results/`. `LONGTASK_FAIL_MS` (5000): a longer main-thread block fails the variant.
- `CPU_PROFILE=<n>`: a V8 CPU profile of variant n. `TRACE=<n>` (+ `TRACE_UNTIL`, `TRACE_CATEGORIES`): a Chrome trace incl. the GPU
  process. `GPU_COUNT=1`: WebGPU call counts and ILGPU's bind-group / deferred-pipeline counters per UNet call. `AFTER_JS`: a diagnostic
  in the page after the last variant.
GPU memory across a run: `tools/gpu-memory-sampler.ps1` beside a drive (read the whole timeline).

## Deploying

Run the "Deploy Studio to GitHub Pages" workflow, then `tools/hf-space/publish.sh <pages run id>` for the Hugging Face Space, then check
both: `window.spawngenBuild` (or Settings > Build) must show the new commit on each, then drive.js and the examples on both.

## End to end through the server

`npm run test:run` (against the server, default `http://localhost:8188/`) opens the Studio the server hosts, presses Queue, follows the run
and checks the server history. It needs a GPU and the SD-Turbo model, and takes about 40 s. Look at `out/run-3-done.png` afterwards: the
Save Image node should show the picture.
