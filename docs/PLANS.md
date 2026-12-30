# SpawnGen plans

The one place for what SpawnGen is doing next, what it waits on, and why. Read it first after any reset; change it in the same commit as the
work that changes it. What is already done and how well it matches ComfyUI is in [PARITY.md](PARITY.md).

**Goal.** A ComfyUI-class node-graph studio in C#: ComfyUI's workflows and templates open and run the same, on CUDA, OpenCL and WebGPU in the
browser, with no Python. SpawnGen also works out the SpawnDev libraries on a real project: what SpawnGen needs from SpawnDev.ILGPU.ML
(Tuvok) or SpawnDev.Codecs (Geordi) is asked of them, ranked by what it unlocks, never worked around and never treated as a stop.

## START HERE (state at 2026-12-28, Lore)

What TJ asked for, with its state: `../PLANS.md`. Read that first.

LIVE on Pages + the HF Space since 2026-12-29 14:29: 648e96c (Pages run 52593287132; TJ: "yes, yo ucan deploy that oen that is ready"), libraries: ML 5.8.88, ILGPU 5.4.102, Codecs 1.1.23, MultiMedia 2.7.1, SpawnJS 3.0.23, WebWorkers 2.2.11,
Hive 0.3.17 / Swarm 0.3.25 / RTC 2.5.28. New for visitors: the example "3D model to picture", the hive's status bar (which device works on what, and how far), max faces and texture size of Image to 3D working again (they had no effect since 10-22),
its longest GPU dispatch 157 ms instead of 1.25 s (a driver reset on 12-29), `?engine=worker` with the hive (off by default). Checked live: 34 page drives, two devices in a hive on both sites, load video, all 19 examples, no driver reset.
MACS DONE 12-29 (live): M1, M2, M4 with 5 examples each incl. the new one, 15 of 15 like the references; `?engine=worker` on an M4 (4 of 4) and in a hive of two Macs and NV1080 (drive-hive-bs.js, 9 of 9). NEXT: iPhone (CheckDownloads: waits for a newer public demo page of ML, Tuvok says when; `?engine=worker` there, and the memory of its second .NET runtime), then the worker as the default; the plan for a full storage when ML has it. No nuget.org releases (TJ 12-29) until BrainSpawn is fast.

BEFORE THAT: 5d0f435 was live (Pages run 52315688151), libraries: ML 5.8.86, ILGPU 5.4.99, Codecs 1.1.23, MultiMedia 2.7.1, SpawnJS 3.0.22, Hive 0.3.12 / Swarm 0.3.20 / RTC 2.5.23. New for visitors: "Choose the view" in the 3D nodes, Render Mesh,
Create Camera Info, Compose Camera Angle Prompt, Preview / Save 3D (Advanced). Checked before the release on a full AOT build (now part of _scratch/before-release.sh, with Data's scanner), then live: 34 page drives, hive, video, all 18 result files the same bytes as before,
six 3D drives on both sites, relief and retexture on Macs (M2, M4, M6). NV1080 is Lore's alone (TJ): no waiting for a quiet PC. NEXT: ML 5.8.88 (Tuvok writes when a local package is there): full AOT build with it and without the workaround in DeviceRays, then CheckDownloads
after a whole checked download on a real iPhone; 3D (d) TRELLIS.2 / Pixal3D from split files and (e) splats, both with Tuvok. DONE on main, NOT DEPLOYED (1e648d9): the example "3D model to picture" (toy castle -> Render Mesh -> FLUX.2 Klein), so there are 19 examples now;
it goes out with the next version, together with Seven's Swarm 0.3.22 / Hive 0.3.14 / RTC 2.5.25 and stable ML 5.8.88.

- DEPLOY ROUTINE now: `_scratch/before-release.sh` on the branch (six suites, 28 server drives, 9 hive drives, 18 min), `_scratch/rel-examples.sh ""` (18 examples, every value against the live ones, 23 min), merge to main, `gh workflow run pages.yml --ref main -f
  aot=true` (17 to 20 min), `_scratch/release.sh <run>` (waits for it, publishes the Space, checks both sites, 36 min; the PC must be quiet), then the Macs: BS=1 drive-site-examples, four sessions at once.
- `hf` has to be logged in on NV1080 for the Space (it was logged out on 12-27; TJ logged in again): look with `hf auth whoami` before a deploy.
- A first run after a new ML version is slow once, because Chrome builds its kernels ("Speak and listen" 91 s, then 47 and 36): repeat before calling it slower.
- MACS (BrowserStack, 12-27, both sites): 10 examples right on M1, M2 and M6. FLUX.2 text to image HUNG ONCE in 8 runs (an M2, 1012 s, the page did not react to a click afterwards; it stopped while the text encoder was streamed uncached, because
  a private window has little storage); the other seven gave the reference's picture: M6 84 s, M4 109 and 121, M2 180 to 185. Cause unknown; FetchRangeStream asks again after 90 s, so a silent line alone does not explain it. Eight more runs the same evening (seven M2, one M4): all right, 109 to 199 s, the page answered
  at once all the time: 1 of 16. The page itself had stood still in the bad run (it answered nothing for about 110 s at the end). drive-site-examples says now when a page does not answer, for how long, and its last console lines.
- NEXT: a browser download is held against its published sha256 (SpawnDev.ILGPU.ML, branch lore/download-sha fa32f9de, read by Tuvok, comes with the version after 5.8.87): a whole checked download on a real iPhone after his deploy, then SpawnGen turns it on. The hive: reconnecting takes 59 s after a direct
  connection breaks (seen in BrainSpawn with the same libraries; Seven has it). (1c) below stays open.

## Before that (state at 2026-12-18, Lore; TJ paused the session for the weekly quota reset)

LIVE on Pages + the HF Space: d54e55f (built 2026-12-17 11:31 UTC): ILGPU 5.4.81, ML 5.8.78, Codecs 1.1.20, MultiMedia 2.6.3, Hive 0.3.10 /
Swarm 0.3.16 / RTC 2.5.20. Live-checked 80/81 (the 1: a drive.js wheel-zoom flake on the Space, 5 reruns clean): NV1080 18/18 + 18/18,
36 references 0.0, AV1 Load Video 12/12 (cold first load ~77 s on the 2060), TJ's LTX 257 clean; BrowserStack Macs 9/9 + 9/9 incl. Speak and
listen; drive-hive-bs 9/9 on the live site.
- NEXT DEPLOY (nothing urgent): ML 5.8.81 + ILGPU 5.4.83 + Codecs 1.1.20 (Geordi cleared 5.4.83: same 82 shaders). ML 5.8.82 / ILGPU 5.4.85
  are Wasm-only (SpawnGen's in-page engine is WebGPU-only): take only after Geordi clears the ILGPU for Codecs' shaders. Always ask Geordi
  whether a new ILGPU keeps Codecs' precompiled WebGPU shaders before pairing.
- Deploy routine: full CPU suite (~5.5 min, 3678) -> publish to _scratch/pub-deploy, serve :5307 -> _scratch/ltx257/predeploy.cmd (~32 min:
  10 UI drives, drive-load-video SAME_PAGE, 18 examples vs references) -> push main, `gh workflow run pages.yml --ref main -f aot=true`
  (~16 min) -> `bash tools/hf-space/publish.sh <run>` -> live.cmd on NV1080 (~66 min) + BrowserStack Macs (bs-live3.ps1: 9 examples x 2
  sites incl. Speak and listen, + drive-hive-bs.js) -> _TestStats, board. The scratch scripts live in the session scratchpad (gone after a
  reset): recreate from this list; drive-*.js / bs-*.js are in tools/studio-browser-test.
- 2026-12-23: Lore works on Qwen4 in SpawnDev.ILGPU.ML (TJ's request); SpawnGen gets the waiting times. Public by now: ILGPU 5.4.95, ML 5.8.83, SpawnJS 3.0.17; the next deploy takes what is stable then, after Geordi's word on
  Codecs' precompiled shaders.
- Open items: (1) DONE 2026-12-23: drive.js waits for each change (up to 5 s) instead of a fixed 300 to 500 ms, and draws on the real GPU; 16/16 on both live sites. The other 42 drive-*.js lost
  --disable-gpu the same day: 14 pass on the live site, the others mostly need a SpawnGen server and fail there as before; run those against a server before the next deploy. (1b) FIXED and LIVE 2026-12-23 (730fe29, Pages run 51357879423 + the Space; the same libraries as d54e55f): with a large workflow the
  editor nearly froze, a second for every movement at 200 nodes, eleven at 400 (live, AOT). The minimap asked for the scale of the whole map, a layout of every node, once for every node it drew. drive-perf.js is a guard now (LIMIT_MS, default 50 for an AOT build; 400 nodes).
  (1d) FIXED and LIVE 2026-12-23 (0595132, Pages run 51391915656 + the Space, 48 of 48): Crop Image and Painter never showed a picture that comes from Load Image, and a second node with the same picture drew it stretched: only the first node that asked was
  told that a picture had loaded (ImageCache; guard drive-shared-picture.js, red on the live site). On a server a Curve Editor's histogram was gone after a cached run, and sigmas, boxes and curves were computed again at every run:
  results that are only numbers count as possible models no more (IPlainData). Sound, video and 3D files stay too (FIXED and LIVE 2026-12-24, 95ce868: a new file name behind TRELLIS.2 or a voice ran the whole generation again; red-checked in CachedDataTests). A layer document still counts as a possible model. The page drives that need a server: tools/studio-browser-test/server-drives.sh (28, all green).
  (1e) FIXED for the most part, LIVE 2026-12-24 (95ce868, Pages run 51511684946 + the Space): a page opened (or reloaded) soon after a video ran did not draw for 18 to 81 s. Chrome's GPU process still built the closed page's kernels, and the new page's first drawing waits for it
  (nothing in the Studio asks for the adapter). The page built all AV1, Opus and VP9 kernels ahead after the first video, last the AV1 parser with every tool (1.5 MB, 97 s alone): that one is left to the first file that needs it
  now (some screen recordings; it waits 2 minutes, correct). Building ends 36 s after the video instead of 135. LEFT: a page opened within those 36 s, and a standstill of 6 s (live AOT build; 20 s interpreted), 40 s after the video, while VP9's shaders are generated
  (Codecs has no precompiled ones for them: Geordi). Measure with _scratch/with-build.sh: it proves which build is served. drive-load-video without SAME_PAGE=1 runs into (1e).
  Live now: 200 nodes 21 ms a frame, 400 nodes 41 to 43, everything visible. (1c) OPEN: TRELLIS.2 lost the WebGPU device once at the end of the 18 examples (driver reset, event 4101, 2026-12-23 09:19), alone 4 of 4 pass on
  the live site and the new build: the December problem after heavy runs (fixed then in ML 5.8.69) is not quite gone; Chrome is 159 now. The live check of both sites the same morning passed 48 of 48, TRELLIS.2 at the end of both chains, no reset: 1 of 7 runs that day, stage unknown. If it comes back: NODETIMES=1 and the clocks log. (2) BrowserStack parallel UI drives and SpawnGen's own test time (CPU 5.5 min, pre-deploy 32 min, live 66 min). (3) drive-hive-bs:
  desktop<->Mac pairs stay "unknown" (the Macs print no route to the short-lived probe; the hub's TURN is on TJ's LAN, so this machine
  cannot judge that leg). (4) Mac + Windows BrowserStack hive pairing not run yet.
- Cross-team facts learned this week: hub.spawndev.com (tracker + TURN) runs on a VM on TJ's LAN; Swarm orders messages per channel only;
  fresh-profile cold GPU timings drift between sessions (A/B only within one alternated session); NVIDIA DXCache is not proven to be why.

## NOW (2026-12-16): c7d811d LIVE: AV1 Load Video, ML 5.8.73 / ILGPU 5.4.78, Codecs 1.1.18, MultiMedia 2.6.3, Hive 0.3.8

Live check: NV1080 Pages + Space 18/18 each (36 references mean diff 0.0), drive.js, AV1 Load Video 12/12, TJ's LTX 257 clean; BrowserStack
M6 8/8 + 8/8, M4 small-quota reload case 6/6 (the 12-15 Mac failures fixed in three layers: ML streams uncached on a refused write,
failed session builds dispose, ILGPU keeps queued upload targets; SpawnGen's loaders dispose what a failed load built).
- Load Video: Codecs VideoLoaderGpu (WebM/MKV, MP4/MOV, IVF; VP9 + AV1) bit for bit with ComfyUI's LoadVideo on ComfyUI-written files,
  AAC via MultiMedia (Media Foundation / WebCodecs), bit_depth + color_space from the stream. One loader per accelerator, warmed while
  idle; loads join the warm-up. Chrome / 2060: cold first load ~210 s (AV1 kernel build), then 2-3.5 s a 24-frame clip. Codecs 1.1.19
  (precompiled shaders, parallel pipeline builds, faster AV1 parser) targets the cold load: timing it on the 2060 for Geordi next.
- Pre-deploy and live chains now include drive-load-video.js (SAME_PAGE=1).
- DONE 12-16: Codecs 1.1.19-local.1 cold timing for Geordi (2060: Queue to first frames 211 -> 149 s; AV1 parser build still ~142 s, he
  is splitting it); ML depth demo correct on an M6 (Tuvok); drive-hive-bs.js: the hive across networks, two BrowserStack Macs + NV1080's
  desktop via the public hub tracker (TURN issued by the tracker; SpawnGen sets UseTrackerTurn), 7/7 first run.
- Next: route per pair in drive-hive-bs when Hive 0.3.9 / Swarm 0.3.15 ship (SwarmSession.GetSelectedRouteAsync via HiveMember
  OnSession; fail host-host, record types + remote addresses; no relay assertion BS-to-BS), then Mac + Windows; parallel UI drives on
  BrowserStack; SpawnGen's own test time (CPU suite 5.3 min, pre-deploy 35 min, live 70 min); Codecs 1.1.19 + ML 5.8.74 next deploy.
- Version pairing (Geordi 12-16): Codecs' precompiled WebGPU shaders match the ILGPU they were built on. Ship Codecs 1.1.19 WITH ILGPU
  5.4.78; take ILGPU 5.4.79 only together with Codecs 1.1.20 (built on it). A mismatch stays correct but regenerates those shaders in
  the page (slower first AV1 load, page busy). With 1.1.19: Load Video calls WarmUpAsync() while idle, then WarmUpAsync(everyTool: true).
- 12-16 live bdd86a6: Codecs 1.1.19, ML 5.8.74, ILGPU 5.4.78, Hive 0.3.9. Next deploy: Codecs 1.1.20 (AV1 motion frames in Save Video,
  Opus speech on Macs; Macs use the precompiled shaders) + ILGPU 5.4.80 (NOT 5.4.79: Geordi) + ML 5.8.75 (Mac WebGL instance-norm fix;
  URL model loads no longer buffered in .NET); Tuvok: take ML 5.8.76 instead (built on 5.4.80, fresh precompiled shaders, ~21:00 12-16).
- LIVE BUG on Macs (12-16, BrowserStack M6, live bdd86a6): "Speak and listen (Kokoro, then Parakeet)" fails: Kernel_LstmStepImpl needs 11
  storage buffers, Apple allows 10. In every ML so far; fixed in ML 5.8.76. Deploy order: Geordi's Codecs 1.1.20 sweep on NV1080 tonight,
  then SpawnGen gates + deploy with Codecs 1.1.20 + ILGPU 5.4.80 + ML 5.8.77 (5.8.76 + 12x faster first build of fused linear+activation shaders).
- 12-17: 169943e deployed (Codecs 1.1.20, ILGPU 5.4.80, ML 5.8.77). NEXT deploy: Hive 0.3.10 / Swarm 0.3.16 / RTC 2.5.20 (Seven: a lost
  packet from a browser stalled a desktop member for seconds to minutes; maybe the one failed `hive probe` of 12-16).  DONE 12-17: the LTX /
  Wan reference drift (0.6 / 0.9) is ILGPU 5.4.79's correctly rounded 1/x (ML 5.8.74 on 5.4.79 alone reproduces it bit for bit); the two
  references are re-baselined (6cfbd76). 169943e live-checked 81/81 incl. Speak and listen on Macs.
- 12-17: d54e55f LIVE (ILGPU 5.4.81, ML 5.8.78, Hive 0.3.10 / Swarm 0.3.16, slice progress/previews ordered before the result). The Pages
  AOT build starved once (runner lost at ~50 min); BouncyCastle / SIPSorcery(Media.Abstractions) now go to the interpreter under AOT
  (Tuvok's fix): 15.6 min. Next deploy: ML 5.8.79 (1-D Conv fix: batch > 1 or asymmetric padding was wrong on every backend; check the
  audio examples' references move only where a causal 1-D conv model runs; much faster Wasm, which SpawnGen's engine does not use).
- d54e55f live check 80/81: the 1 was drive.js on the Space, 'wheel zooms in' 100% -> 100% (it reads the zoom a fixed 400 ms after the
  wheel); 5 reruns clean. A flake to fix properly (wait for the zoom to change, not a longer fixed sleep) if it recurs.
- Next deploy now: ML 5.8.80 (int8 ONNX: one fused node per quantized linear, ZipVoice WebGPU 5.8 -> 3.6 s; int8 outputs may move
  slightly: round-half-even per ONNX) on ILGPU 5.4.82 (Geordi: 5.4.82 keeps Codecs 1.1.20's shaders valid). ML 5.8.81 / ILGPU 5.4.83 out
  12-17 (mostly Wasm; GPU results unchanged): Geordi cleared 5.4.83 too (same 82 shaders as 1.1.20), so the next deploy takes ML 5.8.81 +
  ILGPU 5.4.83 with Codecs 1.1.20. Mac live checks now include "Speak and listen".

## (2026-12-15 evening): DONE: Apple Silicon fixed live (1c99c11)

LIVE on both sites (built 20:07 UTC): ILGPU 5.4.77, ML 5.8.71 (TJ's full-storage rule: stream uncached rather than evict this session's
files), Codecs 1.1.16. Live check: BrowserStack Mac (M6) Pages 8/8 + Space 8/8 and NV1080 18/18 + 18/18, every picture matching the repo's
known-good references (tools/studio-browser-test/references; NVIDIA vs Apple M6 differ by <= 1 level, broken results 27-165, limit 5);
TJ's LTX 257 clean on the Space. SD 1.5 768 warm UNet call 569 ms GPU (was 638). Next: AV1 in Load Video (Codecs 1.1.17, ML 5.8.72),
the BrowserStack hive drive (Hive 0.3.8 / Swarm 0.3.14 first), parallel UI drives on BrowserStack, then SpawnGen's own test time.
- AV1 Load Video (12-15): Geordi builds SpawnDev.Codecs VideoLoaderGpu (WebM V_VP9/V_AV1, MP4 av01 plain + fragmented, IVF; ComfyUI
  LoadVideo-exact RGB) from my fixtures (_DevComms/2026-12-15-1700-Lore-TO-Geordi-av1-loader-fixtures, made with ComfyUI's own classes:
  ComfyUI-written AV1 is tagged bt709/sRGB tv range; WebM audio Opus 48 kHz, MP4 audio AAC). AAC goes through SpawnDev.MultiMedia
  (mine: Media Foundation desktop, WebCodecs AudioDecoder browser), fed by the loader's undecoded-track output. Then SpawnGen's Load
  Video lists .mp4/.webm/.ivf AV1 with a parity test against the fixtures.
- Hive 0.3.8 / Swarm 0.3.14 bump done on branch hive-bs (28e6bc2; hive tests 30/30 + 4/4).
- 12-15 late, branch av1-load (c2c980f, on top of hive-bs): Load Video uses Codecs VideoLoaderGpu (1.1.18-local.3: pin 1.1.18 stable when
  Geordi releases, after the sweep NV1080 runs for him) + MultiMedia 2.6.3 AAC (released). LoadVideoTests 25/25 (ComfyUI's own AV1 files bit
  for bit); drive-load-video.js 12/12 in Chrome BUT 214-309 s per 24-frame clip (asked Geordi for a stage split). Failed model loads now
  dispose their built sessions (SD checkpoint, CLIP, Parakeet). Uncommitted, build after the sweep: video MIME types in BrowserEngine.MediaType
  (an uploaded .mp4 was an image/png blob) and ServerApp.ContentType (octet-stream).
- Tuvok's SelfD40Vt attention is the ML default from 5.8.73 (2060 neutral, M6 -0.5%, 4070 1.15-1.17x, bit-identical); 5.8.73 stable after
  Data's ILGPU release (batch records root their upload targets). Then: re-run the BrowserStack Mac small-quota reload case.
- ?unetts (per-dispatch GPU timestamps) cannot run on Metal: time Macs with ?unetwall.

## (2026-12-15 morning) the live site was broken on Apple Silicon; fix verified, deploy after Geordi's sweep (TJ)

First BrowserStack run (Mac, Apple M6, Metal): the LIVE site (ef42c4b, ILGPU 5.4.75 + ML 5.8.69) made noise for SD-Turbo, SD 1.5, Hires
fix, FLUX.2 Klein, RMBG, depth and upscale, and drive-site-examples said PASS. Cause: a WGSL shared-tile vec4 race Metal loses writes on
+ Metal accurate-math regrouping (Tuvok/Data), fixed in ILGPU 5.4.77 + ML 5.8.70. Branch metal-fix (2bfba4c) has the bump: all 8 examples
correct on the Mac. TJ chose to wait for Geordi's Codecs 1.1.17 sweep on NV1080 (~14:00) before NV1080's pre-deploy GPU checks, then deploy
both sites and live-check them on NV1080 AND on BrowserStack Macs (M4 too if one comes up).
- New test: drive-site-examples RESULTS_DIR / REFERENCE_DIR (64x64 RGB mean abs diff > REF_MAE 15 fails): red-checked broken (27-165)
  vs fixed (0.0) on two Macs. TODO: references from NV1080 and the Mac -> cross-GPU good-vs-good margin, then make the reference check part
  of every live check (reference set kept in the repo or on Y:).
- Finding: fresh BrowserStack profile, FLUX.2 Klein after SD-Turbo + SD 1.5: "exceed its storage quota" -> the Studio fails instead of
  making room (TJ's keep-models default vs a full disk: needs a decision; check what comparable apps do).
- Timing on the Mac (M6, fresh profile incl. downloads): SD-Turbo 55-72 s, SD 1.5 75-118 s, FLUX.2 Klein 91-141 s, Hires 41-45 s.

## START HERE (state at 2026-12-15 early, Lore)

**Live on BOTH sites: ef42c4b** (built 2026-12-15 07:39 UTC, live-checked: drive.js + 18/18 examples on each, TJ's LTX 1024x768x257 on the
Space clean): SpawnDev.ILGPU 5.4.75, ILGPU.ML 5.8.69 (TRELLIS.2 browser TDR fix: Submit after every mesh-tail pass; found 12-14 by
Display event 4101 after Wan 2.2), Codecs 1.1.16 (one-pass WebP frame decode: clip checks 13x faster), MultiMedia 2.6.2 / Swarm 0.3.12 /
Hive 0.3.7 / RazorRenderer 2.2.9 (CVE-2026-136568 cleared). Lesson: ILGPU 5.4.75 + ML 5.8.67 made the LLM example 263 s (accurate
MathF default); ML 5.8.69 keeps fast exp (42 s): always pair ILGPU and ML releases.
**BrowserStack (TJ 2026-12-15; 5 parallel sessions shared by the crew, put counts on the board):** (1) the hive across real networks:
NV1080 Chrome as owner + 2-3 BrowserStack Macs as peers on the live site (no tunnel): visibility both ways, an offloaded node returns a
correct (scored) result, no peer drops while the owner is busy (PLANS' two-device / cross-network hive drives); ask Seven's RTC/WebTorrent
setup. Seven 12-15: template SpawnDev.WebTorrent/Tools/BrowserStackWebTorrentProbe.cs (one desktop peer + N BS browsers on the live
demo, one Playwright process, poll window state every 1 s, try/catch the service-worker reload, 240 s deadline, close in finally); peers
meet on wss://hub.spawndev.com:44365/announce; BS-to-BS pairs connect only RELAYED via the hub's TURN, so SpawnGen needs Swarm 0.3.13+
(Hive 0.3.8 = Swarm 0.3.14 / RTC 2.5.18; SpawnGen is on Hive 0.3.7 / Swarm 0.3.12): bump first; publish each peer's
GetSelectedRouteAsync() (direct / relayed) in the page state. BS Windows = 4 weak cores, no GPU. CHECK: the Studio shares the origin
lostbeard.github.io with every SpawnDev demo (one OPFS / localStorage): are SpawnGen's model cache, settings and hive membership namespaced?
(2) The 10 UI drives in parallel sessions; (3) light examples on Apple Silicon (M4/M6 Metal: the platform NV1080 lacks; BrowserStack
Windows has no GPU). TJ 12-15: the BS Macs are real Apple Silicon with GPU speed rivaling or beating his RTX 4070, so HEAVY examples can
run there too: split the 18 examples over 4 Mac sessions in parallel (the live check and pre-deploy examples go from ~30 min serial to
~the longest example); first measure the per-session model download (fresh profile each time: LTX ~8 GB, Wan ~13 GB, TRELLIS ~10 GB) from
BS's datacenter. NV1080 stays the Windows / NVIDIA / D3D12 check (the TDR class of bugs only shows there). How: Data's BrowserStackRemote.cs (SpawnDev.ILGPU PMT;
ConnectAsync wss://cdp.browserstack.com/playwright, caps, ping every 20 s), BrowserStackLocal.exe for localhost. Needs
BROWSERSTACK_USERNAME / BROWSERSTACK_ACCESS_KEY in NV1080's user env (TJ). Test time (TJ 12-15): profile SpawnGen's suite (6 min),
pre-deploy drives (40 min) and live check (70 min) and cut them.
Next: Codecs 1.1.17 (AV1 decoder, VP9 profiles 1-3) sweep running on NV1080 for Geordi, then SpawnGen's Load Video gets AV1 (ComfyUI
SaveVideo AV1 files); the browser prompt-match switch (?promptmatch=1); LTX-2 / Wan 14B examples.

## START HERE (state at 2026-12-13 evening, Lore)

**Live on BOTH sites: 466f800** (built 2026-12-13 22:31 UTC): TJ's LTX grid clip FIXED (ML 5.8.67: SparseKernels.ConvTaps' browser
chunks sliced the neighbour table wrongly for non-27-tap convs, Tuvok), upscaled LTX clips come out at the size set (ResizeToRequest),
the Wan 2.2 5B Turbo Example (18 Examples), RazorRenderer 2.2.9, Server on ASP.NET 10.0.16. Every drive now scores sampled frames of
every clip (result-checks.js; VideoQuality.cs in the tests), red-checked on TJ's bad clip. See "NOW (2026-12-13)" below.
Main (not deployed yet): MultiMedia 2.6.2, Swarm 0.3.12, Hive 0.3.7 (CVE-2026-136568 cleared on every path); DONE 12-13: Swarm 0.3.12 / Hive 0.3.7 (RTC 2.5.16 through them, direct RTC
ref dropped), tested on Seven's exact RCs before his push; no NU1903 anywhere. Deploys with the next release. Data's ILGPU 5.4.75 is held for 4 defect classes found by the NV1080 gate (CUDA math without libdevice,
CuRand skip, ProcessRunner result race, Velocity spin under contention): one more NV1080 gate when Data asks. Drives: serve local
publishes on ONE port (5307): each port is its own model cache (L: filled 12-13). Next: prompt-match quality score, LTX-2 / Wan 14B.

## START HERE (state at 2026-12-12, Lore; TJ paused the session for the quota reset)

**Live, both sites** (GitHub Pages https://lostbeard.github.io/SpawnGen/ and the Hugging Face Space https://lostbeard-spawngen.static.hf.space/,
both reporting `43abb8a, built 2026-12-12 19:03 UTC` in Settings > Build): the Studio on SpawnJS.RazorRenderer 2.2.8 (no Blazor renderer;
boots through SpawnJS.WebWorkers' main.classic.js), SpawnDev.ILGPU.ML 5.8.66 (SD 1.5 768 20 steps ~26.6 s on the 2060), SpawnDev.ILGPU 5.4.74 (deferred pipeline builds on),
SpawnDev.Codecs 1.1.15 (precompiled WebP and PNG kernels), the VAE working-memory release after each SD decode, and the build info in
Settings. On the RTX 2060 in Chrome (AOT): SD 1.5 768 20 steps 28.1 s (was 34-41 s), first UNet call 1.2 s (was 6.6-7.6 s); TJ's
LTX-Video 1024x768 x 257 upscale bf16 finishes in ~24 min with the page responsive.
**Every deploy goes to BOTH sites**: Pages workflow, then `tools/hf-space/publish.sh <pages run id>`, then live-check both (TJ 12-12:
the Space had been 2 days behind; I had been checking Pages only). Poll the run's status; `gh run watch` returned early once.
**In flight / next:**
- Tuvok's ML 5.8.66-local.2 (packed-projection attention, GEGLU, the O(n^2) pass fix) with Data's ILGPU 5.4.75-local.1 (group-size-aware
  pipeline prebuild): clean AOT A/B in the A/B worktree `_scratch/wt-ab` (`_scratch/pub-ab-aot8`, served on :5304) vs live at seed 7:
  call 1, ilgpuWebGPUPlan.deferredPipelines/deferredLabels on the third warm visit (0 = Data's warm case closed), the ?unetprofile=1 table,
  KSampler, the picture. MEASURED 12-12 (clean AOT): warm call 1 1.18-1.35 s (live 1.30), deferred pipelines 0 (Data's warm case closed),
  GPU/call 637 ms (live 682), KSampler 26.5-26.7 s (live 28.1), CLIP 0.39-0.42 s (live 0.64), picture within 1 level (428 px).
  ML 5.8.66 DEPLOYED to both sites 12-12 19:03 UTC (43abb8a, unattended chain: full suite, 10 UI drives, 17/17 local examples; live:
  drive.js 16/16 on both, 17/17 Pages examples, 5/5 Space examples). Next: ILGPU 5.4.75 (Data's gate on 12-13), deploy to both sites.
- Open: the SD 1.5 768 VAE decode peaks at ~11.7 GB (transient, released after the decode): 8 GB cards need VAE tiling (Tuvok's list).
  Engine in a worker (step 3 below) and the two-device hive drive (below) are not started. drive-menus "a link offers Add Reroute here"
  fails on main too (pre-existing); drive-choices needs a server with a demo catalog.
**Local AOT checks: delete every obj/ and bin/ first** (a stale AOT image made a good ML build die at boot, 12-12). **GPU memory: read the
whole timeline** (1 s after a node's end lands in the next node's peak; my "Winograd leak" of 12-12 was that).
Diagnostic switches added 12-11/12 (Studio query string): ?unetwall=1 (UNet call run/read split), ?unetts=N, ?vaets=1 (per-dispatch GPU
timestamps), ?ltxdecodets=1, ?shaderlog=1, ?shadercache=clear|none, ?shaderexportms=N, ?vaerelease=0, ?ltxrgba=0|1, ?ltxbudget=MB,
?webpalpha=m0|exact; drive-example-variants: GPU_COUNT=1 (WebGPU call counts, bind-group and deferred-pipeline counters per UNet call),
TRACE=<variant> with TRACE_UNTIL / TRACE_CATEGORIES (Chrome trace incl. the GPU process), AFTER_JS (a diagnostic after the last variant),
CPU_PROFILE; tools/serve-static.js serves an app under a subfolder (404s logged). Some switches (?vaets, ?shaderlog, ?winograd, ?splitk,
?deferpipelines, ?pooltrace, ?gemmattn) exist only in the A/B worktree for the library teams' tests. Windows GPU adapter memory sampler:
tools/gpu-memory-sampler.ps1.

## NOW (2026-12-13): TJ's LTX 257 clip is garbage; tests must check what outputs SHOW (TJ)

TJ ran LTX-Video 2B at 1024x768, 257 frames, upscale, bf16 (seed 5257720602220788, the storybook-library prompt) on the HF Space (43abb8a,
ML 5.8.66). No hangs now, but the clip is garbage: frames 0-48 good, 56-168 a flat brown grid, 176-200 a picture, 208-256 grid. Also it is
1344x960, not the 1024x768 he set. TJ: "it is clear we are not testing output enough." Goals: fix the quality bug, get better models working,
improve quality testing.
- **Facts (Lore, from the file):** the grid's period is exactly 64 px (21 x 15 cells) = one FIRST-PASS latent pixel (672/32), i.e. 2x2 of the
  upscaled latent: the latents are broken before the decode. The bad bands are whole frames in time = contiguous token ranges (token order
  f,h,w). Tuvok: LTX attention runs TiledAttention.SelfD64 on every backend, chunked at 2^28 / (Nk x H) -> 768-query chunks at 10,395 tokens;
  bands line up with chunks 3-8 and 11-13 bad. Tuvok is writing a production-size SelfD64 test (N 10,395 / 41,580, host-double oracle on rows of
  every chunk) and an LtxPipeline.LatentFrameStats switch ([LtxStats] per stage, per latent frame).
- **FOUND (12-13 ~11:40):** CUDA at TJ's exact settings is CLEAN (0/33 frames; 2,108 s incl. download + slow scoring). WebGPU only:
  [LtxStats] (ML 5.8.67-local.1, ?ltxstats=1) shows the first pass clean (sd ~1.0 all 33 latent frames) and the x2 latent UPSAMPLER's
  output banded in time: frames 0-6 sd ~1.7, 9-21 ~0.8, 23-25 ~1.5, 28-32 ~0.8, no WebGPU errors (silent wrong result). Tuvok
  reproduced on the 4070 (run 109) and owns the fix (LtxLatentUpsampler on WebGPU, production-size test with stage taps). Attention and
  the chunked linears were cleared at TJ's size first (runs 103-106).
- **The test gap:** LtxVideoTests' test at TJ's 185-frame settings asserted only the frame count, size and that a file exists; every 257 run
  since 12-10 was judged by its time. New: VideoQuality (tests): a grid score (fold the frame by the latent period; good ~0.01-0.04, grid ~0.9)
  checked on fixtures cut from TJ's clip, and an explicit test at TJ's exact settings that decodes every 8th frame of the saved WebP and fails on
  any grid frame. Next: the same check in the browser (drive-example-variants decodes the result and scores it), and on every LTX/Wan example
  in the live check; then a prompt-match score (CLIP image-text) so "a picture, but the wrong one" also fails.
- **Size:** with upscale the official LTX script resizes the frames to the requested size (bilinear, then the uint8 save); we returned the
  second-pass size. ML 5.8.67-local.1 LtxRequest.ResizeToRequest (default on); SpawnGen branch ltx-grid takes it (tests expect 1024x768).
  The grid check gained a fractional-period scan for resized clips (period 48.8 px at 1344 -> 1024).
- **Verified 12-13 on ML 5.8.67-local.2 (branch ltx-grid c3f4e25):** TJ's exact run in Chrome: 257 coherent frames at 1024x768, upscaled
  latent uniform; large example variants 10/10 with every sampled clip frame scored, every result looked at. Release path: Tuvok's
  5.8.67 gate (run 114) -> nuget.org -> bump to 5.8.67, merge ltx-grid, deploy BOTH sites, live check (site examples now score frames).
- **Better models (TJ), in order:** (1) a Wan 2.2 TI2V 5B Example (runs in the browser since ML 5.8.24; visitors only see LTX 2B) with
  a large variant at its native 1280x704, frames scored; (2) LTX-2 19B as an Example once its browser run fits (RangeStreamModelSource);
  (3) Wan 2.2 14B. Each gets the frame check and a look before it is called ready.
- **Quality checks:** prompt match DONE in the desktop tests 12-14 (3a4a3ab: SpawnDev.ILGPU.ML PromptMatchScorer, CLIP ViT-B/32; a frame
  fails when a generic failure caption beats its prompt; red-checked: TJ's grid clip 6/9 off-prompt, good clips 0/9). NEXT: the same in
  the browser drives: a Studio switch ?promptmatch=1 that, after each run, scores the result pictures / sampled frames against the
  workflow's positive prompt in the page and logs [promptmatch] lines (OFF-PROMPT fails the drive); then temporal check (a whole-frame jump between neighbours outside a
  scene cut). Codecs sequential WebP decode asked of Geordi (VideoQuality's desktop scoring is O(N^2): 7 of the CUDA test's 35 min).

## NOW (2026-12-10): the UI freezes during big runs; the engine moves into a worker (TJ)

TJ: LTX-Video 2B at 1024x768, 257 frames, upscale, bf16 on the Space shows Chrome's "Page Unresponsive" again and again. The browser
engine (BrowserEngine, PromptExecutor, MlRuntime, the codecs) runs on the page's main thread: no worker exists. TJ: "moving data around
properly does not lock up the UI"; a lockup means .NET in WebAssembly is processing too much data that the accelerator should, or data is
being copied into the .NET heap that should not be. "But yes, we can move the backend to a worker or shared worker."

1. **Find what blocks, and fix it at the source.** drive-example-variants.js now records every main-thread long task of 1 s or more
   ('[longtask]' lines, beside the [stage] lines) and fails a variant above LONGTASK_FAIL_MS (default 5000). Run TJ's settings on the
   Space and locally with ?heap=1 (PromptExecutor.ReportHostTensors: every node that brings tensors into the .NET heap). Each block gets
   a named cause: host loops over frames that belong on the GPU, frames copied into the .NET heap, IL->WGSL kernel compiles, a codec
   stage that records synchronously (Geordi: the libwebp alpha path records each encode's launches on the page thread before its paced
   replay). Fixes go where the cause is (SpawnGen, or the library's owner). The long-task limit joins the settings harness.
2. **Off the Blazor renderer, onto SpawnDev.SpawnJS.RazorRenderer (TJ 2026-12-10).** Then SpawnJS.Blazor and the Blazor JS runtime go,
   and SpawnJS.WebWorkers starts workers without the fake DOM Blazor's startup needs. RazorRenderer (Data's; 2.2.6 on nuget.org) keeps
   Blazor's component model and applies the render batches to the DOM in C# through SpawnJS. What the Studio has to change (audit
   2026-12-10): Program.cs (WebAssemblyHostBuilder, RootComponents App + HeadOutlet -> AddSpawnJSRuntime + AddRazorRenderer, mount App
   into #app; HttpClient's base address from location), App.razor's Router (one page: mount Studio directly), index.html (no
   blazor.webassembly.js; the plain .NET WASM boot, keeping BootRecovery's retry of a bad framework file), InputFile (Studio.razor,
   Studio.Templates.cs, BrowserEngine.cs), IJSRuntime (Studio.razor, WorkflowStore.cs), ElementReference.FocusAsync (CompositorDialog,
   Studio: through SpawnDomRenderer.GetElement), and the <select>/<option>/<textarea> values (CompositorDialog, PropertiesPanel, Studio,
   WidgetField), whose special-property handling RazorRenderer lists as not yet ported. Raised with Data 2026-12-10. Done when every
   UI drive and example passes on a local publish, then deployed.
   **DEPLOYED 2026-12-11** (razor-renderer merged to main) on SpawnJS 3.0.14, RazorRenderer 2.2.7, WebWorkers 2.2.10, ILGPU 5.4.71: full
   suite green; UI drives and 17/17 examples on a local publish, and on an AOT build laid out as Pages serves it (gz-only runtime under
   /SpawnGen/). One regression found and fixed first: tab rename (the change event after Enter is lost under RazorRenderer; Data will
   match Blazor). ILGPU 5.4.71 keys the shader store by the app's name, so deploys no longer start every visitor cold.
   **Found and fixed (2026-12-10):** the 146 s blocks were Chrome holding GPUQueue.submit on the page thread (97% of a CPU profile)
   while LTX's DiT queued ~2800 attention chunks per step without a wait; ML 5.8.64-local.1's LtxDiT.ForwardAsync waits for the GPU
   between block groups: worst block in TJ's run 149 s -> 3.4 s. LTX's decode at that size is still slow (17+ min, page responsive;
   Tuvok). drive-example-variants: CPU_PROFILE=<variant> saves a V8 profile.
   **The slow decode, found (2026-12-10):** not the GPU (GemmVec 24.9 ms mean at 257 frames vs 28.7 at 65) but the tile plan. With
   upscale on, 1024x768 comes out 1344x960 (first pass 2/3 size, then 2x), so the float frames on the device are 3,794 MiB; in Chrome
   the planner's budget is the 6 GiB fallback (WebGPU reports no free memory), and it tiles from checkpoint 1: 3,080 tiles with
   10-frame halos, ~140x recompute (ML 5.8.64-local.3's [LtxVae] line shows the inputs). ML 5.8.64-local.2 also put GPU waits in the
   decode: no long tasks during it now. Plan with Tuvok: (a) LtxRequest.DeviceRgbaFrames (RGBA8 frame parts on the device, the sink
   1,264 MiB: 108 tiles, ~5.6x faster), SpawnGen's video savers take the parts directly and IMAGE converts a part to float lazily;
   then (b) ML holds checkpoint activations in frame parts, so this size tiles from checkpoint 2 and recomputes only the last stage.
   (a) DONE 2026-12-10 (82b64c4, ML 5.8.64-local.5): packed RGBA8 frames when only savers read them (Truncate01 = ComfyUI's bytes; the
   65-frame file is identical float vs packed). TJ's 257 now finishes in Chrome: 2,172 s, decode 13.5 min at 108 tiles, one 2.6 s long
   task. Left: decode per frame still ~7x the 65-frame rate (Tuvok's (b)), and Save Animated WEBP takes 639 s (2.5 s/frame; Geordi).
   (b) DONE 2026-12-10 (2a1379b, ML 5.8.64-local.6, two-level tiling): TJ's 257 decodes from checkpoint 2 (6 x 2 x 4 tiles) in 2 min
   58 s (was 13.5), the whole run 1,435 s (LTX 915 s, save 516 s); 9 long tasks, worst 3.1 s.
   LIVE 2026-12-11 (main 258ea37, ML 5.8.64 on ILGPU 5.4.69, ahead of the renderer move): live check 17/17 examples, and TJ's 257 on the
   live site in 1,490 s with one 1.9 s long task. The decode timestamp collector stays on razor-renderer until ILGPU 5.4.70 ships.
   WebP: the libwebp alpha coder is ~75% of a save (ALPH on every blended sub-frame). Codecs 1.1.12-local.2 (parallel palette + box):
   65 frames 188 -> 154 s, same bytes; trace backwards (libwebp's serial cost-model DP) is what is left, a planned Codecs project
   (candidates side by side). Codecs 1.1.12 deployed on main 2026-12-11 (055156d; live check 17/17 examples).
   Not done: passing Settings' "GPU memory" as DeviceMemoryBudgetBytes. That setting is what kept MODELS may hold, not the card, and
   a budget under ~7.9 GB plans worse than the fallback (18,480 tiles at 7.4 GB); revisit after (a)+(b). Also asked TJ whether
   width/height should mean the final size with upscale on.
   **Cold-start block (found 2026-12-11):** on a cold start (no stored shaders) generating the kernels (IL -> WGSL in .NET) blocks the page
   in one stretch: SD 1.5 768, CLIP's first run 4.8 s, the UNet's first call 8.2 s (local interpreter build; warm stores: worst 1.6 s).
   Every deploy is a cold start for every visitor (SpawnDev.ILGPU's store file is keyed by the app's build id). Asked Data (yield between
   kernels; key the store by the ILGPU build only) and Tuvok (ML's ShaderCacheStore key; yield). The worker move (step 3) takes it off the
   page for good. Repro: ?shadercache=none|clear, ?shaderexportms=N; drive-example-variants fails a variant above 5 s.
   **SD 1.5 in the browser (2026-12-11/12, with Tuvok and Data; measured on the 2060, AOT):** first UNet call 7.3 s -> ~1.2 s (ML loads
   the heavy kernels specialized at 256; ILGPU prebuilds stored pipelines and records embedded hits, 5.4.73), Winograd 3x3 + all-heads
   + split-K: KSampler 768 b1 20 steps 41 s -> 28.1 s (ML 5.8.65). Open: the VAE decode's pool keeps ~6 GB after the decode (it runs
   once a prompt, so planned reuse never engages) and fills the 12 GB card; the next prompt is slower. DONE and DEPLOYED 2026-12-12
   (53be8e3): Vae.Executor.ReleaseWorkingMemory() after each decode (ML 5.8.64 already had it): 7,840 MB released per decode, memory
   after the second KSampler 5.0 GB (was 11.7), second decode 4.4 s (was 6.0), pictures bit-identical. ML 5.8.65 deploys when it is on
   nuget.org. ML 5.8.65 DEPLOYED 2026-12-12 (383c627): live SD 1.5 768 20 steps 28.05 s, first UNet call 1.17 s; 17/17 live.
   Build info in the UI (TJ 2026-12-12): Settings shows the commit, UTC build time and library versions with Copy build info; the
   page logs it and sets window.spawngenBuild. DEPLOYED with RazorRenderer 2.2.8 (01a7e1a) to GitHub Pages AND the Hugging Face Space
   (tools/hf-space/publish.sh <pages run>): every deploy goes to both, and both are live-checked (the Space had been 2 days behind).
   SpawnDev.ILGPU 5.4.74 DEPLOYED 2026-12-12 (1d93fcf; deferred pipeline builds on by default: true first visit call 1 7.6 -> 3.6 s).
   Next: Codecs 1.1.15 (precompiled WebP kernels: cold WebP warm-up 43.7 -> 27 s on the 2060) when Geordi releases it. Open: the 768^2 VAE peak is ~11.7 GB
   (transient, released after the decode); 8 GB cards need VAE tiling (Tuvok's list).
   **Hive liveness (TJ 2026-12-10):** a blocked page thread also takes a browser peer offline. Its Swarm sessions beat every 1 s and close
   after 6 missed beats, and the hive's coordinator lease is 6 s, so a block over ~6 s drops the device doing the work. Rule: no
   main-thread block may come near 6 s (the drive's LONGTASK_FAIL_MS default of 5000 holds that line). Test to add: a two-device hive
   drive where the serving device runs a heavy job (LTX at TJ's settings) and the owner must see it stay connected and get the result.
3. **IN WORK (branch engine-worker, 2026-12-28): `?engine=worker`.** Run/EngineWorker.cs (the worker's side), Run/WorkerEngine.cs (the page's), one interface (IEngineClient) as before. A dedicated worker
   is this app once more with the page's own query. Works on a page without AOT: SD-Turbo, FLUX.2 Klein, Speak and listen; the page stands still for 16 to 19 ms (once 553) instead of 1.5 to 1.9 s.
   Second runs, page / worker: 25.6 / 34.0 s, 26.0 / 24.8, 15.6 / 18.4; SD-Turbo once more, stage by stage: 24.4 / 24.4. A fresh download: 81.6 / 79.7 s. Done since: the measured model sizes and the request for
   permanent storage stay in the page (Run/PageStorage.cs), the encoders' warm-up goes to the worker. The compositor's PSD export opens a device of its own in the page, only when it is pressed: stays.
   16 of 17 page drives pass with the switch (non-AOT, 12-28). The other, drive-appmode, runs in a private window: a model that does not fit the storage is streamed directly, and ML's FetchRangeStream asks for
   `window`, which a worker has not (told Tuvok 12-28, for 5.8.88). OPEN: (a) that fix; (b) all examples and the video drive with the switch, full AOT, Macs, iPhone; (c) memory: a second .NET runtime; (d) the HIVE:
   WebRTC exists only in the page, so the membership stays there and the queue, slices and tensors have to cross; until then a page in a hive keeps its engine. The default changes only when all of it works.
   All 19 examples pass in the worker (non-AOT, 1,357 s), all 20 result files the same bytes as in the page.
   Full AOT with the switch (12-28, ML 5.8.88-local.3): drive-appmode in a private window passes (Tuvok's fix), 15 of 17 page drives, 5 of 6 3D drives, 5 examples; the three failures (page waited for the worker
   at its start, the 3D viewer for a file's address) are fixed in 7505810. Again under AOT (12-29, ML 5.8.88-local.5): 17 of 17 page drives, 6 of 6 3D drives, 4 examples.
   HIVE, DONE 2026-12-29 (HiveEngine.cs): the page keeps the member (WebRTC, heartbeats, membership, routing), so a busy engine never makes the device look offline; the worker has SlicePeer,
   SpawnGenSkillHost and HiveOffload. Between them: sessions whose messages the page hands on as JS bytes (RelayedSliceSession), the router asked over messages (RelayedSliceRouter / SliceRouterHost), the
   skill host too (RelayedSkillHost / SkillHostRelay: a busy engine is asked once, the node gets the last state meanwhile). Hive tests run direct and relayed (50 of 50, with Anima's real weights 10 of 10);
   all nine hive drives pass with ENGINE_WORKER=1 (`hive-drives.sh`) and the slice provably runs in the worker. OPEN before it can become the default: the hive drives on the full AOT build, two devices on
   the live site, BrowserStack (Macs, iPhone), and what a second .NET runtime costs in memory on a phone.
   The plan before that: **The engine moves into a worker** with SpawnDev.SpawnJS.WebWorkers (2.2.9; the SpawnJS port of BlazorJS.WebWorkers: services in a
   WebWorker or SharedWebWorker, cross-thread calls, transferable objects). IEngineClient is the seam: the page keeps the canvas, the
   editor and the results view; the worker holds BrowserEngine and everything under it. The hive member must NOT share the engine's
   thread (TJ: a blocked host looks offline to its peers): it stays in the page, or its own worker, apart from the engine. To settle while building it: dedicated vs
   shared worker (one engine for all tabs suits the Hive's one-leader rule; WebGPU in a SharedWorker must be verified in Chrome);
   results and previews cross as transferable JS objects, never through the .NET heap; the Hive membership moves from localStorage to
   IndexedDB (Seven's note); the shader store (OPFS) and model cache work in a worker.

## NOW (2026-12-07, TJ's two reports; NV1080 now has an RTX 2060 12 GB in place of the RX 590)

**Report 1, the hive does nothing visible.** TJ, on the HF Space with two devices: nothing used the hive that he could see, and one device
said "connected to 0 device(s)" while the other said 1. He expects to see what the hive is doing: each node labelled with the device it
will run / is running on, and progress. Facts found 2026-12-07:
- The offload plan is only printed (`HiveOffload.PlanForQueueAsync`: `Console.WriteLine("[hive] {id} goes to ...")`); the Studio shows
  nothing of it. Remote progress already crosses the wire (`SliceWire.ProgressType`, `SlicePeer` sends it) but is not shown as remote.
- Only samplers are candidates (`HiveOffload.Candidates`). One-node models (LTX-Video, Wan 2.2, FLUX.2 Klein, TRELLIS.2, Kokoro, ...)
  never leave the device, and those are most of the Examples. Sending such a node WHOLE is not "splitting" it: it is a slice of one node.
- The session count asymmetry is not reproduced yet.
Plan, in order:
- **Done 2026-12-07** (main 007c696, 800ab27, e1f3d68; deployed with Pages run 47867537731): H1 the count (the open panel never redrew:
  HiveSliceMember.SessionsChanged), H2 badges + remote progress + the panel's "What the hive did", H3 whole LTX-Video / FLUX.2 Klein nodes
  (BuiltInModels, proved against the files the library opens) and Load Image computed here (RemoteComputeHere: before, an img2img slice
  asked the peer for a file it did not have). Seven (Hive) found why a faster device never won: the router scored every peer with the
  requester's own expected seconds; he is putting per-peer seconds into the placement and HiveRoute.EstimatedSeconds / Candidates, and a
  library HiveMember.SessionsChanged. When that is on nuget.org: show the estimates in the reasons, take the library event.
- H1. Reproduce the 0-vs-1 count with two real-GPU Chrome profiles against the live Space and hub.spawndev.com; find whose code (SpawnGen's
  panel or Swarm's session table); Swarm/Hive fixes go to Seven with the repro.
- H2. Make the plan visible: before a prompt runs, each node gets a badge "here" / "<device label>" (and why: "no other device holds this
  model", "X finishes first: ~12 s vs ~40 s here"); while it runs, the remote node shows the remote progress and the device; the Hive panel
  gets an activity list (last plans, transfers, failovers). A workflow with nothing the hive can take says so in the panel.
- H3. One-node model nodes become candidates as whole-node slices (their model files are known by content id like samplers' are).
- H4. Drives: a two-profile drive that asserts the badges, the remote progress and the session counts on both devices (live Space too).

**Report 2, settings other than the defaults break.** TJ queued Examples' "Text to video (LTX-Video 2B)" at 1024x768, 185 frames,
upscale on, bf16 in the browser: 55 WebGPU errors, "Buffer size (7679508480) exceeds the max buffer size limit (2147483648)". He: options
that break when changed are pointless; library features go in the libraries; the test harness clearly does not test non-defaults.
Facts found 2026-12-07 (the screenshot is in the repo root, untracked):
- upscale makes the second pass 1344x960 (first pass 672x480). SpawnDev.ILGPU.ML `LtxVae.DecodeToDeviceAsync` decodes the whole clip in
  one pass: the stage-3 upsampler conv output is 93 x 128 x 168 x 1024 floats = 7.68 GB, and each 128-channel activation at
  185 x 240 x 336 = 7.64 GB. WebGPU's single-buffer limit here is 2 GB; OpenCL's single allocation is limited too; CUDA on 12 GB cannot
  hold three of them either. Wan 2.2 has a tiled decode, but as an OPT-IN toggle ("leave it off unless the decode runs out of memory").
- Even decoded in tiles, the clip itself (185 x 960 x 1344 x 3 floats = 2.86 GB) does not fit one WebGPU buffer, and SpawnGen's IMAGE
  (`HostTensor`) holds one device buffer. So a long or large video cannot be an IMAGE on the GPU in the browser today.
- `Allocate1D` past the limit does not throw: the errors surface later as dispatch validation errors (55 of them).
Plan, in order:
- S1 (Tuvok, ML): every pipeline plans its working set from the device's real limits (largest single buffer, free memory) and tiles
  automatically (LTX VAE: temporal + spatial tiles with overlap blending, diffusers' Apache-2.0 approach); Wan's tiled decode becomes
  automatic the same way; frames out in pieces that each fit one buffer. The LTX upscaler round trip through the host (AdaIN on host
  doubles) goes on the device (rule 4).
- S2 (Data, ILGPU): one uniform "largest single buffer" limit on every accelerator (WebGPU maxBufferSize / maxStorageBufferBindingSize,
  OpenCL CL_DEVICE_MAX_MEM_ALLOC_SIZE, CUDA, WebGL, Wasm), and an allocation over it throws at once with the sizes, instead of a buffer
  that fails later.
- S3 (me): IMAGE / LATENT / MASK may span several device buffers split along the batch (frame) axis, each within that limit; device-aware
  nodes work per piece; one buffer when it fits (desktop CUDA: unchanged).
- S4 (me): non-default settings are tested. (a) a GPU test per model node at large settings (LTX 1024x768x185 upscale bf16 is the first),
  CUDA and the browser; (b) drive-example-variants.js: every Examples entry with each option of every combo once and one "large corner"
  (largest sizes and lengths the node offers), decoding every result, real GPU; part of the live check. A node's widget range is a promise:
  every value it offers runs.
- **2026-12-10: big-clips ready to deploy (released packages only: Codecs 1.1.9, ILGPU.ML 5.8.62, ILGPU 5.4.69, RTC 2.5.15).** Save
  Animated WEBP lossy files are ComfyUI's byte for byte (libwebp's alpha coding, whole-file test on a real LTX clip, red-checked);
  Codecs' own warm-up prepares that path; ILGPU's PersistentShaderCache keeps every library's shaders for the next visit (261 kernels,
  11.7 MB, 0.88 s). Chrome on the RTX 2060: m4 save first 17.3 s / warm 15.8 (was 25.7 / 14.9), m0 7.1 (11.9); SD 1.5 768 b2 131 s;
  CUDA 79 s first after the bump. All 6 test projects + GPU parity green. Next after deploy: Codecs 1.1.10 (m4 warm 14.1-14.5 s) and
  ML 5.8.63 (register-blocked D40 + 3x3 conv: a 768 UNet call 999 -> 920 ms in Chrome) when released.
- **2026-12-09: deployed (TJ's go-ahead).** big-clips fast-forwarded into main (51d73d1), Pages run 48277004414 (AOT), HF Space published
  (tag clips1209). Live check: Pages examples 17/17, Space 5/5, every UI drive on both sites, hive-live-sessions 4/4 on both (REOPEN 1
  and 0). One Pages boot-retry miss in the first pass (BootRecovery recovered the file; the page came up late right after the CDN
  deploy), 4/4 on both reruns. Next: Codecs 1.1.8 (libwebp-exact ALPH opt-in for whole-file ComfyUI parity), the next ML release
  (Tuvok's 16-byte shared reads).
- **Status 2026-12-09: big-clips is on nuget.org packages only** (ILGPU 5.4.67, ILGPU.ML 5.8.60, Codecs 1.1.7, Hive 0.3.6, Swarm 0.3.11;
  TJ asked the owners for stables 12-08). All 6 test projects green (3654, 3 skipped), Hive drives 10/10, SD 1.5 768 b2 on the RTX 2060:
  CUDA 69 s, Chrome ~132-146 s; Save Animated WEBP 512x352x25 warm m4 14.9 s, m0 11.9 s. Next: merge to main and deploy (Pages + HF
  Space) + live check, on TJ's go-ahead (merging main deploys).
- **Status 2026-12-07 evening (branch big-clips: ILGPU 5.4.66-local.3, ML 5.8.59-local.1, Swarm 0.3.11-local.1, Hive 0.3.6-local.2;
  merge to main when those are on nuget.org):**
  - TJ's LTX settings run on CUDA (185 frames 1344x960, decode tiled by ML, 1048 s; frames looked at: clean); WebGPU run in progress.
  - Main deployed + live-checked (hive1207, Pages run 47867537731): counts, badges, activity, whole model nodes, Load Image computed here.
  - First two-machine run (Seven's RTX 4070 + NV1080, live Space): pairing, counts, SD-Turbo sent to the 4070 and back, badges right.
    Follow-ups done on big-clips: the serving device reports what it serves (spawngen.served), a slice waiting in a queue tells the
    requester, join shows "Connecting... N s" + Cancel, a failed join keeps the form, device speed factor (GEMM), reasons with the
    router's estimates, device memory from where it is known (not WebGPU's buffer limit). Open: Seven's ReadySeconds (download/load
    term) in the router; the browser host advertises no cached models (asked Tuvok for HubModelSource.ListCachedFilesAsync).
  - Variants: every SD-Turbo sampler / scheduler variant runs; FLUX 8-bit + 1024 (batch 2) pass in the browser. The "hang on the 51st
    prompt" was the drive's: the Studio keeps the last 50 runs in History, so the count stopped growing (the runs succeeded; the drive
    now also counts new result files). Open: KSampler scheduler ddim_uniform at 1 step on SD-Turbo gives one flat grey picture
    (mean 114, sd 1.25): compare with ComfyUI before calling it a bug. LTX on WebGPU (RTX 2060): ML 5.8.59-local.3 submits per block
    third (Windows watchdog); rerunning the probes. Speech / LLM / large SD variants still to run.
  - Asked: Tuvok (FLUX.2 Rgba out / references in / LtxPreview.X0 through the heap; size audit of the other pipelines), Geordi (offline:
    Codecs video encode from parts and a device / JS file out).
- S4 status: ExampleVariantsTests + drive-example-variants.js (120 variants; every result must decode and not be one flat colour). First
  run on the RTX 2060 against a local publish of big-clips: see _TestStats.
- S5 measuring: PromptExecutor.ReportHostTensors / ?heap=1 / drive-site-examples HEAP=1 list each node that brings tensors into the heap.
- S5 (me; TJ 2026-12-07: "that data should not be entering the .NET heap in the browser"): it still does. Only 6 of 366 node types are
  [DeviceTensors] (Save Image, Preview Image, Save Animated WEBP, VAE Decode, the two Depth Anything 3 nodes); for every other node taking
  IMAGE / MASK / LATENT the executor's ToHostAsync copies the values into a managed float[] (the WASM heap in the browser). That is step (f)
  of "Tensors stay on the GPU" below, never finished. Fix: convert the nodes to device work, ordered by bytes moved on the Examples and
  templates (the video path first: Create Video, Save Video / WEBM, Save Animated PNG, image ops on frames), and in the browser the
  executor must not fall back to a .NET copy at all (a node not yet converted gets a clear error, not a heap copy). A test asserts that an
  Examples prompt in the browser moves no tensor into .NET.
- Status 2026-12-07: Data's SpawnDev.ILGPU 5.4.66-local.1 has Accelerator.MaxBufferLengthInBytes + BufferTooLargeException (local feed).
  Tuvok has LTX exact halo tiling + DeviceFrameParts + device upscaler in code (ML -local pending GPU tests). Branch big-clips: HostTensor
  held in parts of whole frames (DevicePartsAsync; View / ToDeviceAsync refuse a split tensor with a clear message). Clips past the card's
  total memory (LTX at its widget maximums, upscaled: about 23 GB of frames) need frames streamed out of the GPU to their consumer: next
  after S3 / S5.

## START HERE (state at 2026-12-02, Lore; the sessions of 2026-11-29 to 12-02 wound down here)

**Live:** main 6bd417d on GitHub Pages and the HF Space, live-checked clean (Pages 17 / 17 examples, Space 5 / 5, 24 / 24 drives). Suite
3629 / 0 / 3 (the occasional one-off failure in SpawnGen.Hive.Tests is a load-sensitive placement test; it passes rerun alone). Packages:
SpawnDev.ILGPU 5.4.63, ILGPU.ML 5.8.50, Swarm 0.3.9, Hive 0.3.5, RTC.Server 2.5.12 (tests and tools/hive-tracker).

**Done in these sessions: the hive, end to end** (all in [HIVE.md](HIVE.md); the history is in "Apps joining a hive" below): a hive of browsers,
the desktop app and the server; pairing by invite or QR scan; the offload planner sending samplers (and their decode) to the device that
finishes first; hub.spawndev.com as tracker, STUN and TURN relay; owners, co-owners, takeover, conflicts, removal, the owner leaving;
registry changes pushed to connected devices; "needs an update"; the Hive panel scrolls in a short window. Plus the three-machine M2 run of
SpawnDev.Hive (NV1080 with GATEGAMER and Yoda), green and reds as intended.

**Open, in order:**
1. Hive across two real networks (different routers): verified only relay-only on one machine. Needs a second device on another network.
2. Offload more than samplers: Flux2Klein, LtxVideo, TRELLIS.2 and other one-node models run where the prompt runs. Splitting them needs
   their stages exposed as nodes (or a slice boundary inside the node).
3. SpawnDev.ILGPU.ML 5.8.57 on ILGPU 5.4.64 and ML.WebTorrent 1.0.4 are released (Tuvok's handoff, SpawnDev.ILGPU.ML
   Plans/handoff-2026-12-02.md: SAM 2.1, merged Whisper, ZipVoice among 5.8.51..57); SpawnGen is still on 5.8.50 / 5.4.63. Bump with the
   suite, the GPU gates and a live check. In the same bump: SpawnDev.Swarm 0.3.10 (Seven's README, 2026-12-02; SpawnGen is on 0.3.9 /
   Hive 0.3.5). Seven's PLAN-Hive / PLAN-Swarm headers have "Where to pick up"; Data's SpawnDev.AI Docs/hive.md and SpawnDev.ILGPU
   Docs/qr-codes.md cover the hive gates and the browser QR API.
4. Everything in "Now" / "Waiting on others" below that predates the hive work (the Anima family, compositor and Painter follow-ups) is
   unchanged; read those sections before picking work.

**How the work is done here** (also "How the work is done" at the end): a red check for every change (break it, watch the test fail,
restore), log every run with `python D:\users\tj\Projects\_TestStats\log_run.py SpawnGen <json>`, deploy with
`gh workflow run pages.yml -R LostBeard/SpawnGen --ref main -f aot=true`, then `bash _scratch/deploy-wait-publish.sh <run> <tag>` and
`bash _scratch/live-check.sh <tag>`. Nothing else on the RX 590 while a live check runs (it fails the live drives). Commit a package bump only
once nuget.org serves the package (CI restores from nuget.org). Library gaps go to their owners (board: _DevComms/board.md): SpawnDev.Hive /
Swarm / RTC: Seven; ILGPU, SpawnJS, Cryptography: Data; ILGPU.ML, WebTorrent: Tuvok; Codecs: Geordi.

**On NV1080:** Ollama (with smollm2:360m-instruct-q8_0 and qwen3:1.7b-q8_0) is installed for SpawnDev.Hive's M2 reruns (TJ approved
2026-12-01); TJ allowed the M2 gate exe through the firewall.

## Live site bug (2026-11-20): Save Image's PNGs are broken in the browser (RESOLVED 2026-11-23: SpawnDev.Codecs 1.1.4; every live check since decodes every result)

The live deploy (a24eb38, Codecs 1.1.2) saves Save Image PNGs that no decoder opens: SpawnDev.Codecs' PngEncoderGpu on WebGPU writes a bad
deflate stream (every chunk CRC valid). CPU and OpenCL encode the same 512x512 picture correctly. Affects every example ending in Save
Image (SD-Turbo, Image to image, ...). Asked of Geordi with the exact failing pixels; when a Codecs -local lands: the browser repro
(drive-site-examples ONLY='SD-Turbo, 1 step|Image to image' against a local publish), then the next deploy. drive-site-examples now fails
any run whose result picture cannot be decoded (the old check passed this). TJ (2026-11-20): no interim host-PNG workaround on the site; wait for the correct fix in Codecs. TRELLIS on the HF Space is retested in that deploy (ML 5.8.25
has the 3-submits-per-block fix; on 5.8.24 it tripped the RX 590's driver watchdog twice).

## Next deploy (TJ, 2026-11-20)

**2026-11-27: main 2d0c2bb = SpawnDev.ILGPU.ML 5.8.37 (resumable browser downloads as OPFS part files; old entries read as they are) +
the Painter widget + the ported mask editor + pages.yml swap for the AOT peak.** Verified on the RX 590 against a local publish: suite
3563 / 0 / 3, two visits of the 17 examples 17 / 17 (30m19s, 29m37s), drives green. Pages run 46093517557 dispatched; then the Space
(`_scratch/deploy-wait-publish.sh`), then `_scratch/live-check.sh 5837` on both URLs (GPU: ask Riker for a window first; the painter,
painter-subgraph and maskeditor drives are in it now). **LIVE and CHECKED 2026-11-27 21:40:** Pages 17 / 17 (sum 1720 s, -0.2 % on
the last live record), Space 5 / 5, every drive on both sites (painter-subgraph after a drive fix: it read results while the canvas
showed the subgraph's inside, where the root's previews are not fetched). The AOT build took 13 min (not an hour); RAM peaked at
15.6 / 16 GB (three clang 5.3 + 4.8 + 3.2 GB, wasm-opt 10.4 GB) and the swap stayed unused: keep it, the margin is thin.

**2026-11-23: main = SpawnDev.ILGPU 5.4.46 + SpawnDev.Codecs 1.1.4 + SpawnDev.ILGPU.ML 5.8.25 (811749f).** Suite 3394 / 0 / 3; the explicit
GPU codec tests 12 / 12 on the RX 590 (OpenCL); in Chrome on the RX 590 (D3D12) against a local non-AOT publish: SD-Turbo 63 s, Image to
image 16 s, Text to video 167 s (models already in OPFS), every result decodes and was looked at. Heavy runs go through
`tools/run-guarded.ps1` (RAM watchdog, kills the run's tree below 2 GB free). In order now:
(1) Tuvok's 5.8.26 gate on branch `ml-local-5826` (worktree `_scratch/wt-ml5826`, ML 5.8.26-local.2 = ML master c6deede1 on ILGPU 5.4.46,
CompilerCachePolicy): FLUX.2 Klein picture edit with ?perop=1, then TRELLIS, in Chrome on the RX 590; then
`CompilerCachePolicy.ModelWarmedUp(accelerator)` after the first complete run of the models SpawnGen builds from components (SD, Z-Image,
Qwen-Image, FLUX.1, ACE-Step) with the browser heap before / after (_DevComms 2026-11-23-0830). (2) Geordi's numbers on Codecs 1.1.4: lossy
Save Animated WEBP per frame in Chrome against 1.1.3, the PNG decode corpus + example.png on branch `load-image-device` (worktree
`_scratch/wt-lid`, main merged in, not pushed until it builds and passes). (3) drive-appmode.js on the real GPU. (4) The deploy and the
full live check on both URLs: with ML 5.8.26 if Tuvok releases it after (1), else as main is.

**Resume Sunday 2026-11-22 (weekly quota reset; TJ asked all to wrap up 2026-11-20 ~19:40).** In order: (1) RX 590 runs of ML
5.8.26-local.1 when Tuvok packs it (after Data's 5.4.43 gate): FLUX.2 Klein picture edit with ?perop=1 (driver watchdog today) and TRELLIS;
(2) Geordi's PNG decode numbers on the RX 590 (Codecs 1.1.4-local.2, branch load-image-device: PNG eXIf + unfilter wavefront; WebGPU 512
PNG was >2 min / TDR on 1.1.3); (3) drive-appmode.js: drop --disable-gpu and run it on the real GPU (TJ 2026-11-20: SwiftShader is never a target; the 1500 s
SwiftShader run froze the PC; the open question below is dropped); (4) the deploy and full live check. NV1080 hung 2026-11-20 ~17:40
after a low-virtual-memory warning (17:13) and two TDRs: heavy runs go through a RAM watchdog (kill this run's tree below 2 GB free).

**2026-11-20 evening: main is ready for it.** device-frames merged on the released libraries: SpawnDev.ILGPU.ML 5.8.25, SpawnDev.Codecs
1.1.3 (the WebGPU / RX 590 PNG fix, so branch codecs-1.1.3-local is retired: it only bumped versions) and SpawnDev.ILGPU 5.4.43 (Data:
WebGL rows sized to the device's MAX_TEXTURE_SIZE, so Chrome without a GPU runs). Suite 3394 / 0 / 3; LTX-Video desktop GPU test on the
RX 590 passes with the frames on the device (cold 96.6 s, warm 50.2 s, the clip decodes). Before the deploy: the Save Image examples and
Text to video in Chrome against a local publish (PNGs decode): **done 2026-11-20 18:40, f2113aa non-AOT on :5300, RX 590: SD-Turbo 95 s,
Image to image 19 s, Text to video 302 s cold, every picture decodes.** Data's --disable-gpu appmode drive on 5.4.43: Data's texture error
is gone (no browser errors), but SD-Turbo gives no picture in 1500 s (RUN_SECONDS=1500) and the page stops answering: find out where it
spends the time (download vs SwiftShader WebGL kernels) before telling Data. Then deploy and the full live check on
both URLs (every example, the UI drives, TRELLIS on the HF Space). FLUX.2 Klein picture edit still trips the RX 590's driver watchdog
(also on the live site, so not this merge): Tuvok's per-block submits, ML 5.8.26-local.1.

Earlier plan (kept for the record): one Pages + Hugging Face Space deploy when SpawnDev.Codecs 1.1.2 is on nuget.org: merge branch codecs-1.1.2-local (Codecs 1.1.2 +
ILGPU 5.4.41), suite, drives; deploy; then every example and the UI drives on both live URLs. It carries the animated-preview / download
fix TJ reported, the device-tensor work, ML 5.8.24 (TRELLIS.2 and Wan Turbo in the browser) and the faster WebP save. ML 5.8.25
(device-frames branch) goes in a later deploy.

**Later 2026-11-23:** Tuvok's gate passed on the RX 590 in Chrome (ML 5.8.26-local.2: FLUX.2 Klein picture edit 105 s, 237 s with
?perop=1, a correct edit; TRELLIS 1020 s non-AOT, GLB saved, mesh not opened; 0 driver resets); he is releasing ML 5.8.26. Branch
`ml-local-5826` has MlRuntime.PromptSucceeded (the warm-up call) and drive-model-switch.js; merge it when 5.8.26 is on nuget.org. Still owed
to Tuvok: the heap across a model switch (SD 1.5 safetensors -> FLUX.2 Klein -> SD 1.5, releases on / off). **`load-image-device` is merged**
(Load Image decodes on the GPU from the file kept in JS): Chrome WebGPU on the RX 590 decodes the 512x512 example picture exactly in
seconds (Codecs 1.1.3: over 2 min / driver watchdog), 11 corpus files exact in the browser, 42 / 42 on OpenCL; suite 3478 / 0 / 3. Owed to
Geordi: lossy Save Animated WEBP per frame in Chrome, 1.1.4 against 1.1.3.

**2026-11-23 evening: main = ML 5.8.26 + ILGPU 5.4.46 + Codecs 1.1.4 (76488c5), deploy-ready apart from the live check.** `ml-local-5826`
is merged (MlRuntime.PromptSucceeded -> CompilerCachePolicy.ModelWarmedUp once after a prompt that loaded a model; in Chrome on the RX 590,
SD 1.5 safetensors -> FLUX.2 Klein -> SD 1.5: 7.0 MiB less .NET heap with the release on, run times equal; `drive-model-switch.js`). Suite
3479 / 0 / 3. Browser engine: after a lost device the open is retried and a failed open is not kept (a driver reset during FLUX.2 Klein's
VAE decode had left the page failing every run; drive-device-lost.js 9 / 9, red-checked). Save Animated WEBP in Chrome: 32.0 s for 25
frames on Codecs 1.1.4 (58.7 s on 1.1.3); Geordi is cutting the per-frame dispatch count next. **Open:** FLUX.2 Klein's VAE decode can
still trip the RX 590's driver watchdog in Chrome (1 loss in 5 SD -> FLUX.2 passes on 5.8.26-local.2); Tuvok: GraphExecutor submits by
estimated work instead of every 64 nodes; my 10-run count on 5.8.26 is the "before", rerun on his -local. **Next:** the deploy (Pages AOT +
HF Space) and the full live check on both URLs; drive-appmode.js on the real GPU.

**2026-11-23 night: deployed.** Pages run 45305247628 (40f1dfb, ML 5.8.26) and the Hugging Face Space (commit c65b306). Live Pages check
on the RX 590: 17 / 17 examples ran, every screenshot looked at (TRELLIS's mesh not opened). The first pass after a deploy is slow (every
shader compiled anew): Text to video 331 s, then 121 s warm. **Not yet run:** the Space's examples, the UI drives on both URLs.
**Device losses on the RX 590 in Chrome (ML 5.8.26, also the live site):** FLUX.2 Klein lost the device in 4 of 27 first runs of a page
(about 20 s in: the text encoder, one command buffer for the whole encoder) and FLUX 3 / FLUX.2 in the VAE decode (GraphExecutor, up to 64
convs per command buffer). Tuvok's fixes are in ML 5.8.27-local.2 (branch `ml-local-5827`, worktree `_scratch/wt-ml5826`, with Codecs
1.1.5-local.2): 0 losses in 20 FLUX.2 runs so far; 20 more fresh first runs and 10 of FLUX 3 decide his release (`drive-loss-count.js`,
FRESH=1). After a real driver reset Chrome gives the page no device at all (plain JS refused for 46 s and more; a new browser works):
SpawnGen's retry cannot recover that page, and its message ("Queue again") is wrong then: say "restart the browser" once the reload
probe in drive-loss-count has shown whether a reload is enough.
**Lossy WebP on AMD WebGPU is suspect (Geordi, 2026-11-23):** on the RX 590 in Chrome, repeated encodes of the same frame give different
bytes (his probe; identical on a 4070). SpawnGen's clips decode and look right; the byte-parity test covers CPU and OpenCL only. Owed:
his new probe + the libwebp-identity tests on the RX 590; then a browser parity check of Save Animated WEBP. Save Animated WEBP node, 25
frames in Chrome: 58.7 s (1.1.3), 32.0 s (1.1.4), 28.1 s (1.1.5-local.2); a tiny dispatch costs 62 us here, so the time is not dispatch count.

**2026-11-24 00:50: main = ML 5.8.27 (released after the RX 590 counts: FLUX.2 Klein 0 losses in 30 first runs, 4 in 27 before; FLUX 3
Klein 0 in 10); Pages run 45337313371 building it.** When it is green: tools/hf-space/publish.sh 45337313371, then on both URLs every
example and the UI drives (not run on the 5.8.26 deploy either). The 5.8.26 Space check: 16 / 17, TRELLIS lost the device at 88 s as the
17th example in one page and ran alone in 890 s; Tuvok asked for 5 fresh TRELLIS runs on 5.8.27 with stage names
(_scratch/trellis-losscount-5827.log). Geordi's lossy WebP on AMD WebGPU: fails libwebp identity at every commit back to v1.1.3 (36 of
222), so it never was right on this card in the browser; his garbage-buffer test result is owed (_scratch/codecs-garbage.log).

**2026-11-24 02:30: ML 5.8.27 is live on Pages (run 45339199113; the first dispatch failed, nuget.org had not listed 5.8.27 yet: check
the index before pushing a bump).** The Hugging Face Space is still the 5.8.26 build (c65b306): `hf upload` is refused, "Storage limit
reached for this space (Max: 1 GB)", 959 MB used. Asked TJ: squash the Space's history (irreversible) or another way; do NOT squash
without his word. Running: every example on the live Pages 5.8.27 build (_scratch/live-pages-5827.log); then the UI drives on Pages.
TRELLIS on 5.8.27, 5 fresh runs: no device loss; one run failed with "guide level 1 has 5341 voxels, decoder has 0" while a Codecs test
shared the GPU (sent to Tuvok). Lossy WebP on AMD WebGPU: cause found by Geordi with the RX 590 stage hashes (the setup kernel's level-cost
table stops after part of the first of 96 tables: a data-dependent while loop on this driver); his fixed-loop fix (Codecs 3c54c1c, local,
a WORKAROUND awaiting TJ) passes libwebp identity here. When a Codecs release has it: bump, and add a browser byte-parity check of Save
Animated WEBP to the drives.

**2026-11-24 07:05: a workflow that reuses none of the earlier one's models frees them first (browser engine).** Cause of the "every
example in a row" device losses on the RX 590, found with stage capture on the live 5.8.27 build: FLUX.2 Klein lost the device in its
first denoise step as the 6th example (both SD checkpoints still on the 8 GB card; D3D12 pages memory around each command buffer and the
2 s watchdog fires), TRELLIS about 90 s in as the 17th (3 of 4 full passes), while both run alone every time. Fix:
PromptExecutor.UnrelatedPromptStarting (ResultCache.MayHoldModels / DropModelEntries) -> MlRuntime.FreeHandedOutModels, wired in the
browser engine; UnrelatedPromptTests + ModelResidencyTests, red-checked; suite 3484 / 0 / 3. Local publish, RX 590 Chrome: 17 / 17 in one
page, no driver reset; drive-model-switch shows the SD checkpoint kept for its own workflow and freed before FLUX.2 Klein. One pass is not
a rate: repeat the full pass on the live build after the deploy. Not done: the same rule on the desktop server (a desktop card has the
same limit; decide with TJ, since it trades reloads for memory); freeing by measured need rather than by workflow. Also open: one
"A requested file or directory could not be found" at the end of a TRELLIS run after the SD examples (1 in 2, live), unexplained.

**2026-11-24 08:30: the model-freeing fix is live and checked (Pages run 45389993898): 17 / 17 examples in one page on the RX 590, no
driver reset, UI drives 10 / 10 on the live URL.** Found on the way: Chrome cleared the test profile's origin storage in the middle of a
pass and every later model load failed ("A requested file or directory could not be found"): the library kept one OPFS directory handle
for the page's life. Tuvok fixed it in ML 5.8.28-local.2; branch `ml-local-5827` (worktree `_scratch/wt-ml5826`) has that version and
`drive-cache-cleared.js` (8 / 8 there, red on 5.8.27): merge when ML 5.8.28 is on nuget.org (check the index first), then redeploy. The
browser engine now asks for persistent storage once (a headless test profile is refused; the console line says which). **Open, measured:**
after a full pass the origin's OPFS holds 110 files, 42.25 GB, while navigator.storage.estimate reports usage 3.60 GB of a 14.3 GB quota:
StreamingModelSource plans its caching against that estimate, so it keeps storing far past the quota (and the browser then clears
everything). Next: plan against the bytes really stored (sum of the cached files), with Tuvok (PlanCacheAsync is the library's). The
Hugging Face Space is still the 5.8.26 build (storage limit; TJ to decide). Desktop server: model freeing not wired (TJ to decide).

**2026-11-24 10:30: two branches wait on releases; main is ahead of the live site by small things.** The live site (run 45389993898) has had
three clean full passes with the model-freeing fix (one local, two live: 17 / 17 each; before it 1 clean pass in 4). main since then:
persistent-storage request, the restart-the-browser message after a refused device (RunFailureAdvice, failure messages stay 15 s). To merge:
`ml-local-5827` (ML 5.8.28-local.4: cleared-storage recovery on every cache path, the model cache limit setting, default 24 GB;
drive-cache-cleared 8 / 8 with the cap and without, drive-cache-limit 9 / 9) when ML 5.8.28 is on nuget.org; `codecs-115-local` (Codecs
1.1.5-local.3: lossy WebP on AMD WebGPU fixed; drive-webp-parity.js, the browser engine's file = the server engine's, red on 1.1.4) when
Codecs 1.1.5 is on nuget.org. Check the nuget index before each bump; then one deploy and the full live check (examples, UI drives, the
three new drives against a local publish). A new Studio setting must be applied in the startup block AND in ApplySettings.
Decisions waiting on TJ: the Hugging Face Space (storage limit, still the 5.8.26 build); model freeing on the desktop server; the
default cache limit; Geordi's parallel-encode design for slow cards (RX 590: two encodes together only 1.10x).

**2026-11-24 13:50: main = ML 5.8.28, live (Pages run 45447954796), and checked: 17 / 17 examples in one page, drive-cache-cleared (cap
and no cap), drive-cache-limit, drive-device-lost, UI drives (upload and appmode each failed once on the live URL and passed on rerun:
a file-picker click that timed out, one net::ERR_CONNECTION_RESET console line; not explained).** `ml-local-5827` is merged: the model cache
limit (Settings > Models, default 24 GB), recovery when the browser clears the stored models. After it: the limit also trims a store
that is already over it at the start of the next run (the library only evicts for a new download; the live profile stayed at 42 GB
under the 24 GB default): Pages run 45462410630, live pass _scratch/live-pages-trim.log to read (expect the store near 24 GB after it).
Chrome made the live origin's storage persistent in the test profile (persisted: true). Still to merge: `codecs-115-local` when Codecs
1.1.5 is on nuget.org (Geordi's release sweep), then redeploy and run drive-webp-parity against a server from main.

**2026-11-24 15:15: one copy of each published file, both sites deployed (Pages run 45474706459, Space commit f5bdce2).** TJ: one version of the
app, raw or ONE compressed form; projects carry CompressionEnabled=false; the Space keeps only the current build. Pages: 121 MB of raw
files (it gzips on the wire: the 90.7 MB AOT runtime arrives as 23.9 MB); the Space: runtime files as .gz only (43 MB in all; it sends
files uncompressed), listed by gzboot.json, which index.html reads before Blazor.start (`tools/gzboot.sh`). `tools/hf-space/publish.sh` now
ends with keep_only_current.py (squash + delete the unused LFS files; squashing alone freed nothing): the Space went 959 MB -> 42 MB.
Live pass under the 24 GB cache limit before this deploy: 17 / 17, store 42.25 -> 22.04 GB. Running: live checks of both URLs after the
one-copy deploy (_scratch/live-pages-onecopy.log, live-space-onecopy.log: the Space's first run in .gz-only form with the AOT build).
Still to merge: `codecs-115-local` when Codecs 1.1.5 is on nuget.org.

**2026-11-24 17:30: the model cache limit is OFF by default (TJ), live on both sites (Pages run 45495259517, Space 11e9eab) and checked.**
Downloaded models are kept until the user removes them in the Models panel (what WebLLM and Transformers.js do; the protection against
the browser clearing a site is persistent storage, which the engine asks for). StudioSettings.ModelCacheLimitGb (0 = keep all) replaces
ModelCacheGb, whose default the first version had written into saved settings. Live: drive-cache-limit (with the default-behaviour
phase), drive-cache-cleared, history and upload drives pass on both URLs; SD-Turbo, Image to image, FLUX.2 Klein, Text to video pass on Pages.
Running for Data: ILGPU 5.4.47 vs 5.4.48-local.1 (every kernel in its own IR context) in SpawnGen on the RX 590:
`_scratch/ilgpu-measure.sh`, builds in worktrees `_scratch/wt-i5447` / `wt-i5448l1` served on :5310 / :5311, logs `_scratch/ilgpu-measure/`.
Remaining for SpawnGen: merge `codecs-115-local` when Codecs 1.1.5 is on nuget.org. Open with TJ: model freeing on the desktop server.

**2026-11-24 22:00: main = ILGPU 5.4.48 / ML 5.8.28 / Codecs 1.1.4, live on both sites (Pages run 45526929598) and checked.** 5.4.47 must be
skipped: it emitted WGSL with an unfilled placeholder for 28 Codecs kernels (Save Image's PNG encoder, the WebP encoder), found here when
measuring Data's builds; 5.4.48 is 5.4.47 with that fixed. Local: suite 3491 / 0 / 3, GPU codec tests 53 / 53 (OpenCL), 17 / 17 examples,
cache / device-lost / ten UI drives. Live: Pages 17 / 17, five UI drives on each URL, five examples on the Space.
NV1080's L: drive filled during the first local pass (the test browser profiles held about 118 GB of models; a FLUX 3 run then failed with
"Failed to write data to data pipe"): old profiles removed, and `_scratch/opfs-clear.js <url>` empties one origin's stored models in
out/site-profile. Check `df -h /l` before a long browser pass. Remaining: merge `codecs-115-local` when Codecs 1.1.5 is on nuget.org, run
drive-webp-parity on the released pair (ILGPU 5.4.48 + Codecs 1.1.5; identical on the pre-release pair), deploy. Open with TJ: model
freeing on the desktop server.

**2026-11-25 00:45: main = ILGPU 5.4.48 / ML 5.8.28 / Codecs 1.1.5 (`codecs-115-local` merged), pushed; Pages run 45554502911 building.**
Codecs 1.1.5 makes lossy WebP correct on AMD WebGPU (a shader loop stopped early on that driver; SpawnDev.Codecs issue #2). On the released
pair, RX 590: `drive-webp-parity.js` (needs the SpawnGen server on :8188) passes, the browser engine's Save Animated WEBP = the server
engine's chunk for chunk; suite 3491 / 0 / 3; GPU codec tests 53 / 53 (OpenCL); 17 / 17 examples and every drive against a local publish.
After the build: tools/hf-space/publish.sh, then the live check of both URLs (_scratch/live-pages-c115.log, live-space-c115.log).
Nothing else waits on a library now. NV1080 test rig: out/site-profile keeps a full model set per origin (105 GB with three); after a
local full pass run `node _scratch/opfs-clear.js http://localhost:5300/`, and check `df -h /l` before long passes.
Open with TJ: model freeing on the desktop server (browser only today).

**2026-11-25 01:40: live and checked on both sites: ILGPU 5.4.48 / ML 5.8.28 / Codecs 1.1.5 (Pages run 45554502911).** Pages: 17 / 17 examples
in one page, five UI drives. Space: five examples, UI drives (drive-upload's file picker did not open once and passed on four reruns: the
second time at that step on a live URL; the drive now records what was under the click). No library merge is pending. Not taken yet:
ILGPU 5.4.49 (a failed kernel compile no longer breaks later ones; same WGSL as 5.4.48 per Data): bump it with the next change. From here
the work returns to the sections below (tensors on the GPU, parity).

## Now: the compositor editor (Create Layered Image), started 2026-11-25

The last of ComfyUI's frontend editors SpawnGen still shows as JSON text. The node side is done (it replays a saved composition, PARITY.md);
what is missing is the editor. Measured black-box on the reference install (`tools/studio-browser-test/probe-comfy-compositor.js`: Load Image
-> Add Layer x2 -> Create Layered Image, run once, open the editor; out/comfy-compositor-2-editor.png, comfy-compositor-editor.json):
- The node, before a run: "Run the workflow to generate a composite" and an Open Compositor button; the editor needs one run for the inputs.
  The widget's value is still `{}` after a run (nothing saved until the editor is used).
- The editor is a full-window dialog titled Compositor, with Restore and Close in its header.
- Left: Layers, top-most first, each with a visibility toggle, a thumbnail, the name and a line "N 80%" (blend mode letter and opacity);
  at the bottom Background (its own visibility toggle, off at first; a colour swatch; the canvas size, "632×572" for a 512 layer at
  (0, 0) and one at (120, 60)) and Move layer up / down.
- Centre: a toolbar (Select, Hand, Zoom with a percentage menu, Undo, Redo, Export PSD) and the canvas on a checkerboard, the selected
  layer framed with eight handles and a rotation handle above the top edge.
- Right, for the selected layer: Position X / Y, Dimensions W / H, Alignment (left, horizontal centre, right, top, vertical centre,
  bottom), Rotation in degrees, Flip horizontal / vertical, Opacity in percent, Blend mode (a combo, "Normal").
**Measured 2026-11-25 (`probe-comfy-compositor-steps.js`, out/comfy-compositor-steps.json; 36 recorded steps):**
- The value is `{}` until the first edit, then is rewritten after EVERY action (not on Close):
  `{"version":1,"canvas":{"w":632,"h":572},"inputs":[<one fingerprint per layer, input order>],"background":{"color":"#ffffff",
  "opacity":1,"visible":false},"layers":[{"name","visible","opacity" (0..1),"blend","transform":{"x","y","w","h","rotation" (RADIANS)},
  "flipH","flipV"}, ...]}`; layers stay in INPUT order, and an `"order":[1,0]` key (input indices, bottom first: settled, coat moved above apple gave [1,0]) appears only while the
  drawing order differs from the input order (Move layer down back to the start removes it).
- Fields, in this order: X, Y, W, H, rotation (degrees), opacity (percent). The list line is the blend letter and the opacity ("N 55%").
- Dragging the body moves by the drag divided by the zoom (+45, +27 screen px at "90%" -> x 170.00027, y 90.00018: the zoom is not
  exactly 0.9, and positions are stored unrounded; the fields show them rounded).
- A corner drag resizes freely (+54, +9 screen -> W +60, H +10: the aspect is NOT kept); with Shift it is kept (+45, +9 -> 542 x 542:
  the drag projected on the diagonal). An edge handle changes one side (right edge +45 -> W 563, H unchanged). W came out 563 where
  512 + 50 was expected, H 562: the rounding of sizes needs a finer measurement.
- Undo / Redo: Ctrl+Z and the buttons, one action per step.
- Alignment is to the CANVAS (632 x 572): left x 0, horizontal centre 60, right 120, top y 0, vertical centre 30, bottom 60.
- Flips set flipH / flipV and leave the fields alone. Typed values are taken as they are (rotation 30 -> 0.5235987755982988 rad,
  opacity 55 -> 0.55, X 10, W 300, H 100: W and H independently).
- Clicking a row selects that layer (fields follow). Move layer up / down change the drawing order. The row toggle sets `visible`; the
  Background toggle sets background.visible. Restore returns the initial composition (apple back to 80%).
**Second round (`probe-comfy-compositor-steps2.js`, controls clicked by their place on screen; out/comfy-compositor-steps2.json):**
- Blend list, 26 in this order: Normal, Multiply, Screen, Overlay, Darken, Lighten, Color Dodge, Color Burn, Hard Light, Soft Light,
  Difference, Exclusion, Linear Dodge, Linear Burn, Vivid Light, Pin Light, Linear Light, Hard Mix, Subtract, Divide, Grain Extract,
  Grain Merge, Hue, Saturation, Color, Luminosity. Stored lower-case ("multiply"); the list line shows the first letter ("M 80%").
- Resizing puts the handle ON the pointer (a press 0.45 px off the corner is not kept as an offset: this is the 563 of round 1): the corner moved by (-90, -90), (-45, -45), (-9, -9) screen px at 90% gave 412, 462, 502
  in the fields; the value keeps the unrounded size (w 412.4543, h 411.8987) and the top-left stays put.
- The rotation handle turns the layer about its centre: dragged from above the top edge to the right side -> field 90, stored
  1.5688117998196385 rad (the exact angle of the pointer; x, y, w, h unchanged).
- Arrow keys and Delete do nothing. Escape closes the editor; so does Close; both keep every edit (the value is already written).
- A click on empty space selects the Background: the right panel then shows only the canvas width and height (632, 572) as number
  fields. The Hand tool pans the view and changes no value.
- Restore: after open -> edit -> Restore the layer was back at its first values (round 1); after Close -> reopen -> Restore nothing
  changed (round 2, value identical). Reading: Restore returns to the composition as it was when the editor was opened. To confirm.
- Still unmeasured: the zoom menu's entries, the background colour picker, editing the canvas size, the `order` key's direction.
**Done 2026-11-25: step 2, the logic.** `SpawnGen.Editor/CompositorEditor.cs` (the document, selection, every measured action, undo / redo,
Restore, hit testing, the value) with `CompositorEditorTests` (16, from the measured values; red-checked). SpawnGen's own choices where nothing
was measured are marked in the class remarks (resizing a rotated layer, a side under one pixel, typed sizes that are not positive).
**Done 2026-11-25: step 3, the dialog.** `SpawnGen.Studio/Pages/CompositorDialog.razor` (drawn from CompositorEditor; the layer pictures are
the run's ui compositor_layers placed with CSS) and `Studio.Compositor.cs` (the node's Open Compositor row opens it on `EditorNode.CompositorRun`,
set from the run's ui; every action writes the widget, one graph undo step each). `drive-compositor.js`: 33/33 on the RX 590 through the
browser engine (every measured action against ComfyUI's stored values through Export, close / reopen / Restore, and a second run that
shows the edit). The zoom menu was read from the probe's screenshot: 25%, 50%, 100%, 200%, Fit; the editor opens at min(1, fit) x 0.9.
Left: step 4, Export PSD (decide then), and the unmeasured corners named in CompositorEditor's remarks.
**Step 4, Export PSD: measured 2026-11-25, waiting on where the writer lives.** `probe-comfy-compositor-psd.js` pressed the button and
`psd-dump.py` printed the file: name comfyui-layers-YYYYMMDD-HHMMSS.psd; 8BPS version 1, RGB, 8 bit, canvas size; layer records bottom
first: Background (full canvas, a solid fill, `SoCo`), then each layer already rasterised into the bounding box of its rotated shape (it
may run past the canvas), blend key (`mul ` for Multiply), opacity 0..255 (204 for 80 %), a `luni` Unicode name, flags 0x08; the picture
layers are also smart objects (`PlLd`, `SoLd`, the originals in `lnk2`); all channels RLE; an RLE composite. A file format writer is
codec work, so Geordi was asked whether SpawnDev.Codecs takes a PSD writer (_DevComms 2026-11-25-0340-Lore-TO-Geordi-codecs-psd-writer-request.md);
if not, it is written in SpawnGen. Either way the Studio side is: render each layer as the run does, call the writer, download.
**Next, in order:** (1) the few items still unmeasured above, as the logic reaches them; (2) the logic in
SpawnGen.Editor (CompositorEditor: the document, the selection, the actions, undo) with tests from those measurements, writing the JSON the
node already replays; (3) the dialog in the Studio (the picture comes from the node's ui: compositor_inputs / compositor_bboxes) and a
browser drive that repeats the probe's actions; (4) Export PSD last (a writer for layered PSD: decide then).

**2026-11-25 03:25: the compositor editor and ILGPU 5.4.49 are live and checked** (Pages run 45566462502, the Space published from it and
squashed). On the RX 590: Pages 17/17 examples, drive-compositor 33/33 and the five UI drives; the Space drive-compositor 33/33, five
examples and the five UI drives. Packages live: ILGPU 5.4.49, ML 5.8.28, Codecs 1.1.5. Next from the backlog: Export PSD for the
compositor (decide the writer), then the next item of "SpawnGen work that needs no library".

**2026-11-25 13:05: ML 5.8.30 is live and checked; Export PSD is done on a branch.** Packages live on both sites: ILGPU 5.4.49, ML 5.8.30,
Codecs 1.1.5 (Pages run 45651218126: its deploy step failed in GitHub's incident of that morning and passed on a rerun). On the RX 590:
Pages 17/17 examples (the engine's new "[gpu] backend" line confirms the build), the Space five examples, drive-compositor 33/33 on
both, the UI drives on both. **Open: drive-upload's file picker** did not open on the first Pages runs after the deploy (2 of 4, then 5
of 5 passed); the drive now prints the page's pointer events and input.click calls when it happens: read them next time, the cause is
not known. ML's WebGL background-removal bug (fixed in 5.8.30) could never be reached from SpawnGen: without WebGPU the Studio offers no
browser engine (measured with navigator.gpu hidden).
**Export PSD** (branch `codecs-psd-local`, Codecs 1.1.6-local.2, where TJ put the PSD writer: PsdEncoderGpu, kernels):
`ImageCompositor.Export` (each layer as a run draws it, the Background record, the flattened picture), `CompositorPsd` (Nodes.ML), the PSD
button in the dialog (`Studio.Compositor.cs`; it needs WebGPU in the browser, the writer runs on the GPU). Suite 3519; 
`drive-compositor-psd.js` 11/11 on the real GPU (the records equal ComfyUI's measured export, the turned layer's box 12,19..528,613
included); psd-tools 1.27 and GIMP 2.10.30 read the file (`psd-readback.py`, `psd-gimp.scm`); Photoshop, Krita and Photopea not tried.
**Merged, deployed and checked 2026-11-25 19:35** (Codecs 1.1.6 on nuget.org at about 18:45; main also took ML 5.8.31; Pages run
45722034653, the Space published from it). On the RX 590: Pages 17/17 examples, the Space five; on both sites drive-compositor-psd 11/11,
drive-compositor 33/33 and the UI drives. Packages live: ILGPU 5.4.49, ML 5.8.31, Codecs 1.1.6. The Painter node is in this build too
(its widget is not: `mask` shows as a text row).
**The upload drive's lost file picker, read from the page's own events:** on the failing run the page HAD called input.click() on its
connected file input, with user activation, 1 ms after the pointer-up, and still no chooser event reached the drive. So the page did
its part. The drive now adds a chooser listener when the page is created (Playwright turns interception on with the first listener,
a round trip that a click started at the same moment can beat); 6 of 6 passed after that, which is not proof for a failure seen about
once in five runs: if it comes back with the listener in place, the race is not the cause.

## Now: models in GPU memory, by the user's choice (TJ, 2026-11-25)

TJ: a workflow whose tab is still open is probably still in use, so its models should stay loaded when the GPU has room (some users
have 128 GB or more of unified memory); models go only when room is needed; and it must be user configurable.
**What exists today (read from the code, 2026-11-25), which is NOT eviction on need:** (a) the browser engine frees every handed-out
model when a prompt starts that reuses none of the earlier prompt's models (`PromptExecutor.UnrelatedPromptStarting` ->
`MlRuntime.FreeHandedOutModels`; added 2026-11-24 because three workflows' models on the 8 GB RX 590 lost the device); (b) inside a
workflow the big transformers take turns by fixed rules written for an 8 GB card (`ModelResidency.ReleaseTransformers`); (c) pipeline
nodes' models are freed when another prompt loads something. Nothing measures memory: WebGPU gives a page no figure for free or
total GPU memory, and running out shows as a lost device, not as an error to react to. The desktop server frees nothing between
workflows. The engine does not know about tabs: one result cache per engine.
**Plan:** (1) a setting, "Models in GPU memory": *One workflow at a time* (today's browser behaviour, the safe choice for small
cards) or *Keep while they fit*, with a "GPU memory for models (GB)" budget the user sets (the desktop server can offer the
device's own figure where ILGPU reports one; a browser cannot). (2) With a budget: every loaded model has a size (its weights on the
device: from the ML library; ask Tuvok for a figure per model if none is exposed), models of every open tab stay loaded, and before a
load that would pass the budget the least recently used models that the running prompt does not use are freed until it fits. (3) The
Studio tells the engine which workflows are open; closing a tab frees the models only that tab used. (4) The fixed take-turns rules
of (b) follow the same budget instead of assuming 8 GB. (5) Both engines (this also answers the open question about the desktop
server). (6) Tests: unit tests of the keep / evict decisions with sizes; browser drives on the RX 590 for both choices (three
workflows in three tabs: with a large budget nothing reloads, with a small one the oldest goes, one-at-a-time as today); the
full example pass stays clean under the default. Default: *One workflow at a time* until the user sets a budget (Lore's choice:
a page cannot know the card is large, and guessing wrong loses the device).

**2026-11-25, after TJ pointed at the libraries ("all of our stuff has to take advantage of hardware we don't have"):** ILGPU has
`MemoryPressure` (`IDeviceMemoryReclaimer`, `RegisterReclaimer`): allocations reclaim from registered holders, least recently used
first. In ML only the buffer pools register (idle scratch, never weights); the proactive check needs `Accelerator.TryGetFreeMemory`,
which only CUDA has, so in a browser nothing fires by itself and the budget must come from the app (Tuvok, from the code). Sizes
exist per weight class but not uniformly. **So the eviction belongs in ML, not in SpawnGen:** Tuvok proposed, and I asked for, an
ML interface (DeviceBytes, IsLoaded, LastUsed, Unload when idle, reload on use) on every model kind plus an LRU manager per
accelerator with a byte budget (the device's own free memory where a backend reports it); SpawnGen then pins what the running
prompt uses, releases a closed tab's models, shows evictions, offers the budget as a setting, and drops its fixed rules. Waiting
on: TJ's yes for the ML feature, Tuvok's short design, Data's view for ILGPU. Until it exists SpawnGen's behaviour stays as it is.

**2026-11-25 evening: the library pieces exist; SpawnGen's migration starts (branch `model-residency`).** TJ approved the ML feature
(a model over the budget loads with a warning). ILGPU 5.4.50: `Accelerator.DeviceMemoryBudgetBytes` and free memory on AMD OpenCL
(checked on the RX 590: 8128 MiB free, minus exactly what is allocated). ML 5.8.32-local.1: `ModelResidency` (per accelerator:
`AcquireAsync(key, load, expectedBytes, tag)` leases, `BudgetBytes`, `ReleaseAsync(tag)`, `ReleaseAllAsync`, `Invalidate`, `Register`
for engines that load themselves, `Evicted`, `Log`). **SpawnGen's steps:**
- **A, the generic paths:** `MlRuntime` owns a manager; with a budget set (or a backend that reports free memory), checkpoints and
  every `GetOrLoadAsync` model are acquired from it, the lease held until the prompt ends (a new `PromptQueue.AfterRun`); the
  result cache drops its model entries at each prompt start so loader nodes run again and lease (they return the kept model), and
  on `Evicted`; without a budget everything stays as today ("one workflow at a time"). Setting: "GPU memory for models (GB, 0 =
  one workflow at a time)" in the Studio; the server takes the device's own figure (CUDA, AMD OpenCL) or a configured one. My own
  `ModelResidency` static class (the take-turns rules) is renamed `TransformerTurns`.
- **B, the self-loading transformers** (FLUX.1 / FLUX.2 / Z-Image / Qwen-Image / ACE-Step / LTX-2 diffusion models, which load on
  first use and unload by the fixed 8 GB rules): they join the manager with `Register` (their resident bytes, an evict, room
  ensured before a load), and the fixed rules apply only without a budget. Until B they are not counted: say so in reports.
- **C, tabs:** the Studio tags prompts with their tab; closing a tab calls `ReleaseAsync(tag)`.
- **Gate (Tuvok's and mine), RX 590:** the 17 examples with a budget below the card's size, no device loss, and a second pass that
  shows reuse in the log; the same pass with no budget unchanged from today; unit tests of the runtime's keep / lease / drop
  decisions on the CPU accelerator; what a large budget does is exercised by setting one larger than the card (models kept until
  the device itself gives out is NOT a pass: on 8 GB that case can only be shown with small models).

**2026-11-26 02:50: steps A and B are done on branch `model-residency`, and the RX 590 gate passes.** (ML 5.8.32-local.6, ILGPU 5.4.50.)
- `MlRuntime`: with a budget (or a device that reports free memory) every model is leased from the library's manager until
  `EndPromptAsync` (`PromptQueue.AfterRun`); loader nodes run again each prompt (`PromptExecutor.ReacquireModels`) and get the kept
  model; a dropped model takes the cached results that may hold it. `MakeRoomAsync` replaces the fixed take-turns rule at its 20
  call sites (room by need; the old rule only when the device still lacks it, and always without a budget). A pipeline that loads in
  its first run asks for room right after its acquire, which is where the manager measures it from. Sizes are the manager's (kept
  in the browser's storage, `spawngen.modelsizes`). Setting: "GPU memory for models (GB, 0 = one workflow at a time)"; server:
  `SpawnGen:ModelMemoryGb`, else the device's own figure. Tests: `ModelBudgetTests` (11) on the CPU accelerator.
- **Gate (17 examples x 2 passes, 6 GB budget, local publish):** the first attempt lost the device in pass 2 (the FLUX pipelines were
  measured when created, 0.2 GB each, and two were kept side by side; FLUX 3 took 1100 s first). After the fix: 34/34 on local.3 and
  34/34 on local.5, no device loss, pass 2 times as pass 1. No budget: 17/17 on local.5 and on local.6, times unchanged.
- **Known flaw, being fixed in the libraries:** a model measured over its run is recorded with the run's idle scratch included, so
  kept models sum to more than is allocated and room is made earlier than needed (safe, not tight). ML master already takes free
  memory from ILGPU's count alone; ILGPU 5.4.51 adds reclaimable bytes so the size is what the model holds. Rerun the gate on that
  build with the test profile's saved sizes cleared.
- **What the gate cannot show:** two large models kept side by side (an 8 GB card cannot hold them); that is unit-tested with a
  large budget only. The first real evidence needs a larger machine.
- **Step C done 2026-11-26 (tabs):** a prompt carries its tab (`extra_data.spawngen_workflow`), the models it loads are tagged with
  it (`MlRuntime.PromptTag`), and closing a tab calls `IEngineClient.ReleaseWorkflowAsync` (the browser engine directly; a SpawnGen
  server through `POST /spawngen/release`): the idle models only that tab used are dropped. `drive-model-tabs.js` 9/9 on the RX 590
  (6 GB: two tabs' models both stay, closing one drops only its model, the other reruns on its kept model; no budget: nothing
  changes). The server keeps the measured sizes in `model-sizes.json` next to its models folder. Suite 3540.
- **Left:** file sizes as expected bytes for first loads (`IModelSource.GetSizeAsync`); the gate again on the ML build with the
  measuring fix (saved sizes cleared first); a server run on this PC under OpenCL (the device's own figure is the budget there:
  not run yet, only the unit tests cover the server path); then the merge when ML 5.8.32 is on nuget.org.

**2026-11-26 12:35: models in GPU memory by the user's budget is merged and LIVE, and the page recovers from a cached boot error.**
Packages live on both sites: ILGPU 5.4.51, ML 5.8.32, Codecs 1.1.6, SpawnDev.Blazor.BootRecovery 1.0.1 (Pages run 45853326418, the
Space published from it). On the RX 590: Pages 17/17 examples, the Space five; on both sites drive-boot-retry 4/4, drive-model-tabs
9/9 (with a 6 GB budget), drive-compositor 33/33, drive-compositor-psd 11/11 and the five UI drives. Before the merge, on the
released ML 5.8.32 locally: no budget 17/17, the 6 GB two-pass gate 34/34, suite 3540.
- The setting defaults to 0 (one workflow at a time), so nothing changes for a user until they set a budget.
- **The startup failure found by the live check:** GitHub's CDN answered one framework file with a 503 page and the browser kept
  it in its cache (the .NET loader asks with force-cache): the page could not start in that browser. This is dotnet/runtime#135090,
  which the team's SpawnDev.Blazor.BootRecovery package already fixes; I first wrote my own retry in index.html, TJ pointed at the
  package, and the Studio now references it instead. SpawnGen's own loader of <name>.gz files (the Space) asks with force-cache
  too, so the package covers it, checks the inflated bytes against the file's integrity value (it did not before) and retries
  once past the cache. `drive-boot-retry.js` fails one file's first request three ways (503 page, wrong bytes, dropped
  connection): without recovery 1/4 on both forms of the site, with it 4/4.
- **Next on this topic:** ML 5.8.33 (a local build is out): the desktop file store's sidecar fix (a transient lock made a complete
  model look missing: seen twice on the desktop server here, not reproduced since) and each model measured in its own window.
  Branch for it: saved sizes cleared, the gate again, Kokoro's and the preview decoder's sizes read, a desktop server run.
- Still only unit-tested: two large models kept side by side (no machine here can hold them).

**Bug found 2026-11-26: VAE Encode on the Stable Diffusion ONNX checkpoints is not deterministic.** Seen first as image to image and
inpainting coming out 1/255 different in a few hundred pixels between two runs of one build on the desktop server, while every
workflow without an encode was identical byte for byte. `VaeEncodeRepeatTests` (explicit, OpenCL on the RX 590): six encodes of one
picture differ in nearly every latent value by up to 0.015 (sd_turbo and sd_v1-5). Cause: both encoder ONNX graphs contain a
RandomNormalLike node and output `latent_sample` (the posterior sampled inside the graph). ComfyUI's VAE Encode, measured black box
(`_scratch/comfy_encode_twice.py`: two encodes of one picture, Save Latent): 0 of 65536 values differ. So this is a parity bug
(a fixed seed must give the same picture) on those two checkpoints. Asked Tuvok for a session option that fixes the random
operators (zeros, which gives the posterior mean; or a caller's seed); when it exists VAE Encode uses it and the test above
becomes a normal one. Not checked yet: whether ComfyUI's encode is the mean or a fixed-seed sample (compare with the mean then).

**2026-11-26 19:30: ML 5.8.33 is live and checked; the VAE Encode fix is ready on a branch.** Live on both sites: ILGPU 5.4.53, ML 5.8.33,
Codecs 1.1.6, BootRecovery 1.0.1 (Pages run 45894398836). RX 590: Pages 17/17, the Space five, boot-retry 4/4, model-tabs 9/9,
compositor 33/33, PSD 11/11 and the UI drives on both. 5.8.33 brings the desktop file store's sidecar fix and each model measured
in its own window (Kokoro 0.32 GB, not 2.56); its new desktop convolution kernel was compared on the RX 590 under OpenCL against
5.8.32: every deterministic output identical.
**VAE Encode** (branch `ml-5834`, ML 5.8.34-local.1): the SD ONNX encoder session runs with `RandomAtMean`. `VaeEncodeRepeatTests`:
0 differing latent values (was about 16363 of 16384); eight desktop-server examples run twice: all 9 pictures identical, image to
image and inpainting included; suite 3540. Merge when ML 5.8.34 is on nuget.org. Still to measure: the latents against ComfyUI's
for an SD VAE (the reference install has none).

**2026-11-26 23:55: ML 5.8.34 is live and checked; VAE Encode on the SD ONNX checkpoints is deterministic.** Live on both sites:
ILGPU 5.4.54, ML 5.8.34, Codecs 1.1.6, BootRecovery 1.0.1 (Pages run 45928935715). RX 590: Pages 17/17, the Space five, boot-retry
4/4, model-tabs 9/9, compositor 33/33, PSD 11/11 and the UI drives on both. Before the merge, locally: two visits of all 17 (17/17
each), `VaeEncodeRepeatTests` 3/3 with 0 differing latent values, suite 3540. The encoder session runs with `RandomAtMean`
(`OnnxCheckpointModels`), so image to image and inpainting repeat exactly for a fixed seed (eight desktop-server examples run
twice: all 9 pictures identical). 5.8.34 also brings the browser shader cache: the first example of a visit (it includes the
engine starting) took 51 s on a first visit and 30 s on the second. Open: the latents against ComfyUI's for an SD VAE were not
measured (the reference install has none); by the encoder graph's arithmetic the result is the posterior mean.

## Now: Painter (the node and its editor), started 2026-11-25

The last of ComfyUI's frontend editors (5 templates use it). SpawnGen has neither the node nor the editor. From the reference server's
/object_info/Painter (public schema; its source is not read): display name Painter, category image, inputs `mask` (STRING, widgetType
PAINTER, image_upload, default "", no socket), `width` and `height` (INT, hidden, default 512, 64..4096 step 64, no socket), `bg_color`
(COLOR, default #000000, no socket), optional `image` (IMAGE, "Optional base image to paint over"); outputs IMAGE, MASK.
**Measured 2026-11-25 (`probe-comfy-painter.js`, out/comfy-painter.json, the node at its default size 450 x 550):** under the slots a
square canvas (bitmap 512 x 512, shown 426 wide), then rows: Tool (Brush | Eraser), Cursor Size (slider, 20), Color Picker (a colour
input #ffffff, its hex text, a percent number field 100), Hardness (slider, 100%), Width (slider, 512), Height (slider, 512),
Background (colour input #000000 and its hex), and a Clear button across the node. A stroke changes no widget value and sends
nothing; when the prompt is built the painting is uploaded (POST /api/upload/image) and `mask` becomes
"painter-<node id>-<milliseconds>.png [input]"; width, height and bg_color go in the prompt as they are.
**The node's outputs, measured 2026-11-25 (`probe-comfy-painter-run.js`, `png-stats.py`; files in out/painter-fixtures/):** the upload is
an RGBA PNG of the canvas size, transparent where nothing is painted, straight alpha (a 50 % red stroke is (255, 0, 0, 128); the
eraser leaves alpha 0). MASK is the painting's alpha (128 for that stroke). IMAGE is the painting over bg_color with that alpha
((255, 0, 0, 128) over #336699 -> (153, 50, 76)), or over the linked image when there is one (the output then has the image's size:
512 x 512 with width 256, height 384 set). Without an image, width x height other than the painting's size gives an output of
width x height with the painting resized (256 x 384 from 512 x 512: which filter is still to settle, on pixels). With mask "" the
IMAGE is bg_color at width x height and the MASK is zero. Still to measure: the resize filter; a base image of another size than
the painting; a batch of base images; brush geometry (size, hardness falloff, spacing) for the editor's own strokes.
**Settled 2026-11-25 (`painter-resize-check.py`):** the resize is Pillow's Lanczos on the painting's RGBA bytes (0 difference on mask
and image; every other Pillow filter and torch interpolate mode differs); a linked picture of another size (300 x 200) gives an
output of ITS size with the painting stretched to it; of a batch only the first picture is used (one output picture).
**Done 2026-11-25: step 3, the node.** `SpawnGen.Nodes.Core/PainterNode.cs` and `PainterTests` (8) on Fixtures/painter (the measured
files): every saved byte of IMAGE and MASK equal to ComfyUI's for both paintings, over black, over #336699, resized, and over a
picture; red-checked. The schema gained `hidden`, `widgetType` and `socketless` on inputs (InputAttribute, WidgetSpec, object_info
both ways). Until the widget exists the node shows `mask` as a text row. Next: step 4, the widget (strokes: brush geometry, hardness
falloff and spacing still to measure), then the Studio and its drive, then the five templates.
**The brush, measured 2026-11-26 (`probe-comfy-painter-brush.js`, `painter-brush-read.py`; paintings in out/painter-brush/):**
- Sliders: Cursor Size 1..200 (20), Hardness 0..100 (100), Width and Height 64..4096 (512). The node keeps nothing of them in
  its properties: brush settings are the widget's own state.
- Cursor Size is the DIAMETER in canvas pixels: a click at (256, 256) paints x 246..265 for size 20, 231..280 for 50, 156..355 for
  200 (so the disc is centred on the pixel corner at 255.5 + 0.5). Size 1 paints 1 x 2 pixels at alpha 112. Edges are antialiased.
- Hardness: 100 is a hard disc. Lower hardness both softens and WIDENS the stamp: size 50 at hardness 50 covers 62 pixels (alpha
  rising 10, 24, 37, ... by about 13.6 a pixel to 255, then solid), at hardness 0 it covers 74 (rising about 6.8 a pixel to 250 at
  the centre). Reading: alpha falls linearly from an inner radius r x hardness to an outer radius r x (1 + 0.48 (1 - hardness))
  (31 and 37 for r = 25): the 0.48 comes from two points only, measure more hardness values before fixing the formula.
- The percent field is the stroke's opacity: 50 gives alpha 128 everywhere in the stroke. WITHIN one stroke nothing accumulates
  (back and forth over itself stays 128); SEPARATE strokes composite source-over (two overlapping dots or crossing lines: 192).
- A stroke is a continuous line with round caps (from x 100 to 400 at size 50: 75..424), also when the pointer moves fast (straight
  segments between pointer positions). The colour is stored as it is (#ff0000 -> 255, 0, 0), straight alpha.
- The eraser removes alpha (a hard eraser dot through a line leaves 0, with an antialiased rim).
- **Settled 2026-11-27** (same probe, now locating the canvas on every stroke; out/painter-brush/*-b.png, erase-*, edge-dot-b,
  size-change-*, shrink-then-grow):
  - **Hardness falloff:** alpha = 255 x clamp((R_out - d) / (R_out - R_in), 0, 1), rounded, with R_in = r x hardness and
    R_out = r x (1 + (1 - hardness) / 2), d = distance from the stamp centre (the pixel corner under the pointer) to the pixel
    centre. Exact along the centre row for r 25 at hardness 0, 10, 25, 50, 75, 90 and r 50 at 0 and 50 (e.g. r 25, hardness 90: 51
    119 187; hardness 0: centre 250, not 255); over the whole stamp 2 to 7 % of the pixels are one step UNDER it in a symmetric
    pattern (Chrome dithers gradients) and the last pixel before R_out loses up to 4 to the circle's antialiased edge, never over
    (PainterWidgetTests, red-checked). SpawnGen draws the same canvas gradient, so the browser gives it the same dither. The 0.48 of 11-26 was this 0.5 read off whole pixels. At 100 it is the
    hard antialiased disc. It reads as a radial gradient, opaque to r x hardness, transparent at R_out.
  - **The Eraser has its own controls:** Cursor Size, Width, Height only (no colour row, no opacity field, no Hardness: in Eraser mode
    slider 1 is Width, which is what broke the 11-26 probe). It ignores the brush's opacity (50 % set: erases to 0) and hardness (0
    set: the same pixels as the hard eraser): a hard, full eraser of Cursor Size.
  - **Edge:** a stamp at the canvas edge is clipped (x 0..26 for a 50 dot at x 2), nothing wraps.
  - **Width / Height on a painting:** the canvas bitmap takes the new size at once (256 x 640, shown 426 wide), the painting stays
    at its pixels from the top-left corner, NOT scaled; what falls outside is gone: shrinking to 256 and growing back to 512 keeps
    only the dot inside 256. The uploaded file is the new size.
  - **Soft strokes** (line-soft-*, synth-soft-seg*): a soft line builds up along its path (centre 254-255 at hardness 0, the
    cross-section wider and softer than one stamp) and the per-stroke opacity applies once to the whole stroke (opacity 50: every
    value half, interior 127-128). With exact synthetic pointer events the painting does NOT depend on how the path is cut into
    events (1, 2, 30 and 300 segments: byte-identical), and it repeats every 75 px along the line (r 25, hardness 0; columns x and
    x + 75 identical). Real pointer input through Playwright gave stronger or weaker strokes with the pointer's speed, so ComfyUI's
    result also depends on how the browser delivers the events (frames); a human stroke cannot be matched pixel for pixel anyway.
    Model fitted (`fit_spacing.py` in this session's scratchpad, not kept): stamps of the falloff above at a fixed spacing,
    composited source-over inside the stroke, then the stroke at its opacity: best spacing about r / 5 (5.36 or 5.0), mean error
    0.25 / 255, max 31 at a few rim pixels. NOT exact: the rule inside a stroke is still open (try: max instead of source-over, a
    spacing from R_out, positions on the event path's arc length). SpawnGen uses the r / 5 source-over model with that tolerance
    stated in its tests until it is settled.
  - **A linked image** (`probe-comfy-painter-linked.js`, out/painter-linked/): the widget shows the upstream Load Image's picture at
    once (no run needed) as an `<img>` under the canvas; the canvas bitmap holds only the strokes (transparent elsewhere). The
    Width, Height and Background rows are HIDDEN while an image is linked, a "W x H" label sits under the canvas, and the canvas
    takes the picture's size (a 64 x 512 picture: canvas 64 x 512) with the painting cropped from the top-left as above. The
    pointer is drawn as a ring of the brush size.
- SpawnGen will not match the antialiased rim pixel for pixel (the browser's own rasteriser draws it): the geometry, the falloff,
  the opacity rule and the eraser are what its strokes must match, with a stated tolerance at the rim.
**Step 4, the widget: how it is built (2026-11-27).** The Studio is the only UI (Desktop is a Photino window on it), so the painting
lives in the page as JS canvases end to end (AGENTS rule 4) and is driven from C# through SpawnJS wrappers (no raw JS; SpawnJS already
has CreateRadialGradient, OffscreenCanvas, ConvertToBlob, GlobalCompositeOperation, GlobalAlpha). Parts:
(a) `SpawnGen.Editor/PainterWidget.cs`, pure logic with tests: brush settings (Tool, Cursor Size 1..200 = 20, colour #ffffff,
opacity 0..100 = 100, Hardness 0..100 = 100; view state per node, as ComfyUI keeps them outside the node), the stamp (R_in, R_out,
the gradient stops the canvas gets), stamp placement along the pointer path at a fixed spacing carried across events, the canvas size
(the linked picture's, else Width x Height), resize keeping the top-left, which rows show (Eraser: no colour / Hardness; a linked
image: no Width / Height / Background, a "W x H" label), the layout, the upload name `painter-<node id>-<ms>.png` and the `mask` value
"<name> [input]". Tests: the stamp formula against ComfyUI's dot fixtures (every ramp pixel exact), the event-count independence,
the soft-line model against synth-soft-seg001 within the measured tolerance.
(b) EditorView: a press on the canvas paints (a stroke), the rows edit the settings, Clear clears.
(c) Studio: a `PainterSurface` per node (the painting canvas + the stroke canvas; a stroke draws at full alpha on the stroke canvas,
then lands on the painting at the opacity, source-over; the Eraser draws hard stamps destination-out), NodeRenderer draws it over the
linked picture or the node's background; on queue each Painter with strokes is uploaded (ConvertToBlob -> UploadFileAsync, bytes stay
in JS) and its `mask` set before the prompt is compiled; a loaded workflow's `mask` file is drawn back into the canvas.
(d) The drive: paint dots and a line through real pointer events, run, compare IMAGE / MASK with ComfyUI's fixtures.
Also owed: the older mask editor (index.html spawngenMaskEditor) is hand-written JS; port it onto the same C# surface after (c).
**Done 2026-11-27: (a) a8d961d, (b) 9ae9423, (c) + (d) in the commit after.** (c) `SpawnGen.Studio/Canvas/PainterSurface.cs` keeps each
painting in two OffscreenCanvases (painting, stroke) per scope (tab + subgraph path) and node, NodeRenderer draws the widget (the linked
picture or bg_color under the painting, the brush ring, the rows), the colour / opacity / Background edit in place, Queue uploads every
changed painting first (ConvertToBlob -> UploadFileAsync, the bytes never enter .NET) and sets `mask`; a workflow naming an uploaded
painting draws it back from the engine's input folder. (d) `drive-painter.js` 10/10 on the RX 590 against a local publish (red-checked:
without the upload 4 fail): real pointer strokes, the Eraser, IMAGE / MASK pixels, no new upload without new strokes, and a soft stamp
(size 50, hardness 50, clicked on the pixel corner) equal to ComfyUI's own painting of the same click within 1 / 255 (Save Image's float
floor), 3064 painted pixels on both.
**Subgraph levels, done 2026-11-27:** Queue also uploads the paintings of the outer levels of an open subgraph and writes their mask
values into those levels' JSON on the stack (RootJson is built from it); leaving a level (breadcrumb, Escape, App mode, the builder) first
uploads that level's paintings, so they are in the definition it is written back into. `drive-painter-subgraph.js` 13/13 (red-checked:
without both, its two upload checks fail). Left as it is: with NO engine at all, a level left with strokes keeps them in the page until
it is opened again and Queue is pressed (nothing can run without an engine anyway).
**Step 6, the templates (checked 2026-11-27 against template-needs.json, commit 2fbb6d07 of Comfy-Org/workflow_templates): SIX use
Painter, and none can run yet for reasons outside Painter.** Three are paid cloud API nodes (api_bria_eraser, api_bria_genfill:
BriaEraser / BriaGenFill; api_bytedance_seedream_5_0_pro_image_edit: ByteDanceSeedreamNodeV3): SpawnGen has no API nodes (a decision
for TJ: they need the user's Comfy account and send pictures to a cloud). Three need model families SpawnGen does not have:
image_anima_lllite_image_inpainting (AnimaLLLiteApply, ModelPatchLoader; Anima base + LLLite inpainting + Qwen3 0.6B + Qwen-Image VAE),
image_moss_image_color_depth_control (MOSSImageControl, LoadMoGeModel / MoGeInference / MoGeRender, SkipLayerGuidanceDiTSimple; MOSS +
MoGe 3 ViT-g + Qwen3.5 9B int8), video_wan2_1_infinitetalk (WanInfiniteTalkToVideo, AudioEncoderLoader / AudioEncoderEncode,
ModelPatchLoader; Wan 2.1 I2V 14B + wav2vec2). Ranked by what they unlock: (i) Anima LLLite inpainting (one image model on known parts:
Qwen-Image VAE, a Qwen3 encoder; ModelPatchLoader also serves InfiniteTalk), (ii) InfiniteTalk (Wan 2.1 14B is already parked on Y:;
audio encoders open talking-head video), (iii) MOSS + MoGe (two new families). Each goes through the usual path: ComfyUI reference run,
what the library lacks to Tuvok, nodes here, parity.
**Mask editor ported, 2026-11-27:** `Pages/MaskEditorDialog.razor` replaces index.html's hand-written spawngenMaskEditor (removed): the
same tools and result, canvases driven through SpawnJS, and its three over-half rules (an existing mask on open, Invert, Save) are
canvas filters (inline SVG feComponentTransfer, discrete) instead of pixel loops, so no pixel enters .NET. drive-maskeditor.js now runs
on the real GPU (it had --disable-gpu = SwiftShader), reads the run's result from the page's blobs (the History panel lost its
thumbnails, which had made it stale), and checks reopen + Invert: 8 / 8; red-checked (the open-time filter off: 4 fail).
**The rule inside a soft stroke: SETTLED 2026-11-29** (probe-comfy-painter-brush.js synth2-*: sizes 30 / 50, hardness 0 / 50, lengths 300 /
290 / 250, a diagonal, a bend). ComfyUI paints once per ANIMATION FRAME, from the last painted point straight to the pointer's latest position:
the bend (100,150)->(250,150)->(250,400) sent in one go painted the straight chord, which is why 1 / 2 / 30 / 300 synthetic events were
byte-identical and real strokes vary with pointer speed. Each segment of length L adds full-alpha stamps, source-over: one every r / 2 from its
start, strictly before its end; n = ceil(L / (R_out / 2)) even steps, stamped at all n + 1 points and again at the n - 1 interior ones; the
press is one stamp. Found by NNLS on -log(1 - alpha) (exact for source-over of full stamps: the weights came out whole). Every stroke within
the gradient dither (max 2..4 / 255, mean ~0.2; r / 5 was max 29..31). Ties (L an exact multiple of r / 2): ComfyUI's float pointer mapping
(512 / 426) decides whether the end also gets the r / 2 stamp (horizontal lines yes, the diagonal no); tests accept either.
PainterWidget.Stroke implements it per pointer move (Chrome delivers moves once per frame). Painter is done.

## Next: the Anima family (planned 2026-11-27)

Five templates (template-needs.json): image_anima_preview, image_anima_base_v1 (t2i, turbo LoRA), image_anima_lllite_image_inpainting
(the Painter template), _any_control_to_image (Canny), _depth_control_to_image (Depth Anything 3). What Anima is (public model cards, not
ComfyUI's GPL source): a Cosmos-Predict2-2B text-to-image DiT (CosmosTransformer3DModel, 2B, 28 layers) with Qwen3 0.6B in place of
Cosmos's T5-11B, decoded by the Qwen-Image VAE. Licences: Anima's weights are CircleStone Labs Non-Commercial v1.2 (+ NVIDIA Open Model
License as a Cosmos derivative): users download them, SpawnGen ships none; tell TJ before an Anima example goes on the site. Clean
architecture reference: Diffusers' CosmosTransformer3DModel (Apache-2.0, portable with attribution like InvokeAI); ComfyUI only as a black
box (its outputs, measured).
SpawnGen already has: the Qwen-Image VAE (qwen_image_vae.safetensors), a Qwen3 0.6B encoder (ACE-Step's Qwen3-Embedding-0.6B path: check
whether Anima's qwen_3_06b_base is the same architecture / which hidden layer it takes), KSampler, LoRA loading, ComfySwitchNode,
ResizeImageMaskNode, MaskPreview, ImageCompare, ResolutionSelector (already measured; a 280-point grid re-checked 2026-11-27: same
rule). Missing: the Cosmos DiT, CLIPLoader recognising the Anima encoder file (type stable_diffusion), ModelPatchLoader,
AnimaLLLiteApply (ControlNet-LLLite patches), and for the depth template DA3 (Depth Anything 3) nodes.
**Step 1 done 2026-11-27: the files** (in _scratch/comfyui-ref/models, SHA-256 = HF's): anima-base-v1.0 (bd43b7cf..., 4.18 GB bf16),
anima-preview3-base (14fffe8a..., 4.18 GB), qwen_3_06b_base (cd2a5120..., 1.19 GB), anima-turbo-lora-v0.2 (1b55e40b..., 149 MB),
anima-lllite-inpainting-v2 (5242e677..., 66 MB); qwen_image_vae (a70580f0...) is byte-identical to the one SpawnGen already has.
**What their headers say** (tensor names and shapes only):
- The DiT (`net.*`, 685 tensors): 28 blocks, width 2048, 16 heads x 128 with q / k RMS norms, self-attention and cross-attention
  (context width 1024), MLP 2048 -> 8192 -> 2048, adaLN-LoRA modulation (per block three pairs of [256, 2048] for self-attn, cross-attn
  and MLP; t_embedder 2048 -> 6144; t_embedding_norm), patch embed 68 -> 2048 (= (16 latent channels + 1 mask channel) x 2 x 2), final
  layer 2048 -> 64 (16 x 2 x 2). That is Cosmos-Predict2-2B's MiniTrainDIT.
- PLUS `net.llm_adapter`: 6 transformer blocks at width 1024 (self-attn, cross-attn, MLP 4096 with bias, q / k norms of 64), an embedding
  of 32128 rows (T5's vocabulary), out_proj 1024 -> 1024. Reading: the prompt also goes in as T5 token ids whose embeddings attend to the
  Qwen3 hidden states, and the adapter's output is the DiT's 1024-wide context. So the text side needs Qwen3's tokenizer AND T5's
  (to be confirmed on ComfyUI's black box: which ids, which Qwen3 layer, padding / length).
- The encoder: plain Qwen3-0.6B (28 layers, 1024 wide, q 16 x 128, kv 8 x 128, MLP 3072, vocab 151936): the same shapes as the
  Qwen3-Embedding-0.6B SpawnGen runs for ACE-Step (different weights).
- The LLLite patch (metadata `anima-preview/control-net-lllite`, version 2, 1056 tensors): targets `self_attn_q_pre, self_attn_kv_pre,
  mlp_fc1_pre` in the DiT blocks; a conditioning net on a 4-channel input (picture + mask, presumably) with 4 res blocks -> 64 features;
  per target `down` 2048 -> 64, `mid` 128 -> 64, `up` 64 -> 2048, `cond_to_film` 64 -> 128 and a `depth_embed`. Kohya's ControlNet-LLLite
  (sd-scripts, Apache-2.0) is the clean reference for the scheme.
**Step 2, run 1 done 2026-11-27 (`_scratch/probe/anima/queue_run1.py`, dumps in `_scratch/probe/anima/run1`, ComfyUI --cpu
--cache-none with 6 threads: Riker's Chrome keeps 2):** the preview template at 512 x 512, 4 steps, cfg 4, er_sde / simple, seed 42 ->
a clean picture (comfyui-ref/output/anima_run1_00001_.png); 47 s a step on the CPU. CLIPLoader type `stable_diffusion` detects the
Anima encoder from the file. Measured:
- CLIPTextEncode gives cond [1, N, 1024] = Qwen3 hidden states for the N Qwen token ids (no BOS / EOS: 24 ids for the positive, 23 for
  the negative), attention_mask [1, N], pooled None, and **t5xxl_ids** [M] int32 (T5 vocabulary, ending with EOS 1) with t5xxl_weights
  all 1.0 (M = 26 / 27): which Qwen layer / norm the cond is, is to be found against these dumps.
- The model is called with c_crossattn [2, 512, 1024] (the adapter's output, padded to 512 rows), latents [2, 16, 1, 64, 64] (16
  channels, a 1-frame video shape, 512 / 8), timestep = sigma (first 0.9999667, not 1).
- simple scheduler, 4 steps: sigmas 1, 0.9, 0.75, 0.5, 0 = flow matching with shift 3.
- VAEDecode loads it as WanVAE (the Qwen-Image VAE SpawnGen has).
**Run 3 (taps for Tuvok, `queue_run3.py`, `_scratch/probe/anima/run3-taps`, copied to `_DevComms/anima-run3-taps-2026-11-27`):**
the adapter runs T5 ids -> embed -> in_proj -> 6 blocks (each cross-attending to the Qwen3 states, RoPE on both sides, no masks) ->
out_proj -> norm (that order) = [1, M, 1024]; ComfyUI pads it with zero rows to 512 and batches [uncond, cond]; the DiT's patch
embed takes the latent plus a 17th channel of zeros; RoPE is built as rotation matrices [1024, 64, 2, 2], no absolute position
embedding. Asked of Tuvok 2026-11-27 (_DevComms 2215 + 2310): the DiT and the adapter in SpawnDev.ILGPU.ML; he starts after ML 5.8.38.
**Tokenizers settled 2026-11-27:** ComfyUI's ids for both prompts are exactly Qwen/Qwen3-0.6B-Base's tokenizer.json with no special
tokens (24 / 23 ids) and google-t5/t5-base's tokenizer.json (T5 v1.1 shares its SentencePiece vocabulary; EOS 1 appended, 26 ids);
google/t5-v1_1-xxl has no tokenizer.json. SpawnGen side: Qwen2Tokenizer on the Qwen3 file, the T5 tokenizer SpawnGen / ML already use
for LTX-Video, each checked against run 1's ids in a test when the encoder node is written.
**The conditioning settled 2026-11-27:** cond = Qwen3-0.6B's last hidden state AFTER the final norm (Hugging Face transformers' Qwen3Model,
Apache-2.0, on qwen_3_06b_base.safetensors with Qwen/Qwen3-0.6B-Base's config, CPU fp32, run 1's 24 ids: 6.9e-7 relative to ComfyUI's
pos cond; every other layer is off by 1 or more). That is the path SpawnGen already runs for ACE-Step's caption (Qwen3-Embedding-0.6B,
final norm): Anima's text encoder = that encoder on the Anima file, the Qwen3-0.6B-Base tokenizer without special tokens, plus the T5
ids for the adapter.
**Waiting on Tuvok's API before the encoder node:** CLIPLoader type stable_diffusion must send a Qwen3 language-model file (the header
test Qwen3TextModel.Is) to an Anima encoder instead of SdTextEncoder; its CONDITIONING has to carry the T5 ids as well as the Qwen3 states
(SpawnGen's TextEncoding holds one tensor + pooled today: add the ids as a CondEntry option, as ComfyUI's t5xxl_ids, unless the library
takes the adapter's output directly, in which case the encoder runs the adapter and the cond is c_crossattn [N, 1024] + zero rows to
512). Decide with the library's shape of the adapter (inside the DiT call or its own module).
**Decided 2026-11-27 (Tuvok):** the library has `AnimaLlmAdapter` as its own module ((Qwen3 final-norm states [N, 1024], T5 ids [M]) ->
context [M, 1024]) and the DiT takes the context UNPADDED (it pads to 512 with zero rows itself; one context per batch row, CFG rows
[neg, pos]). The adapter's weights are `net.llm_adapter.*` in the DiT file (UNETLoader's), not in the Qwen3 file (CLIPLoader's), so in
SpawnGen: CLIPTextEncode on the Anima Qwen3 gives a CONDITIONING of the Qwen3 states + the T5 ids (a CondEntry option, as ComfyUI's
t5xxl_ids); the Anima model (UNETLoader) runs the adapter once per conditioning entry (cached across steps) and feeds the DiT.
**Tuvok's float64 reference matches every tap (2026-11-28; SpawnDev.ILGPU.ML tools/anima-ref/ANIMA-SPEC.md, ad2a4579: READ IT before
wiring the sampler):** worst stage 6.4e-6 relRMS, call_0 / call_1 end to end 2.4e-6 / 1.2e-6, adapter pos / neg 1.2e-6 / 1.3e-6.
Facts for SpawnGen's side: (1) the dumps' call "output" is ComfyUI's DENOISED x - sigma * v; the DiT returns the velocity v and takes
sigma itself as its timestep (not sigma x 1000): SpawnGen's Anima model object converts (flow model, shift 3, like the other flow
models); (2) the context is padded to exactly 512 zero rows, NOT masked (unpadded is 150 % off): the library's DiT does it; (3) the
adapter's cross-attention ropes both sides (T5 positions on q, Qwen3 positions on k); its in_proj is identity. Next on his side: the
C# port on ML's GPU kernels, gated on call_0 / call_1 and pos / neg.
**ANIMA RUNS IN SPAWNGEN (2026-11-28, branch `anima-local` on ML 5.8.39-local.1):** `AnimaModels.cs` (CLIPLoader stable_diffusion on a
Qwen3-0.6B file -> AnimaTextEncoderModel: final-norm Qwen3 rows + T5 ids in the CONDITIONING; UNETLoader on a file with
net.llm_adapter.* -> AnimaDiffusionModel: the adapter once per conditioning entry, the DiT per step returning v; Wan 2.1 latent format,
shift-3 flow). AnimaTests on the RX 590 (OpenCL): conditioning 3.2e-6 / 5.0e-6, model calls 7.5e-6..1.8e-5 (3.3 s a call at 512 x 512),
the preview template graph (512 x 512, 4 steps, er_sde, cfg 4, seed 42) final latent 2.2e-4, picture 62.7 dB, 46 s.
The tokenizers: Qwen3-0.6B-Base's plain; T5 v1.1's tokenizer.json from LostBeard's LTX repo (t5-base's old-format file made the library's
reader throw: Tuvok fixed that in 5.8.39).
**Two sampler gaps found on the way, fixed for every model (measured, runs 6 to 9):** (1) 15 samplers (dpmpp_sde / 2m_sde / 2m_sde_heun /
3m_sde and their _gpu, er_sde, exp_heun_2_x0 (+ _sde), sa_solver (+ pece), seeds_2 / 3) take a FLOW model's first step from the model's
sigma at percent 1e-4 when the schedule starts at 1 (0.99996668 at shift 3, 0.9999 at shift 1, 0.99998333 at shift 6), x staying as noised
at 1; the other 30 call the model at 1 (`Samplers.OffsetsFirstSigma`). (2) The noise the samplers add on the way comes from the SEED + 1
stream (the initial noise is the seed's): ddpm, er_sde, euler_ancestral, exp_heun_2_x0_sde, lcm, res_multistep_ancestral, sa_solver (+ pece),
seeds_2 / 3 land on ComfyUI's next input to ~1.5e-7 with it (SamplingCore). Before both, the Anima graph was 0.73 / 13.2 dB off.
**Brownian-tree samplers DONE (2026-11-29):** torchsde's BrownianTree and NumPy's SeedSequence ported (`BrownianTree.cs`, checked value for
value against both libraries: BrownianTreeTests); dpmpp_sde / 2m_sde / 2m_sde_heun / 3m_sde (+ _gpu) draw from it, measured against run 9: the
tree is seeded with the NOISE seed (step noise stays on seed + 1), spans [smallest positive, largest sigma] of the schedule AS GIVEN (before the
flow first-sigma offset), is queried at the schedule's own sigmas, and the offset first sigma is float32 (a double put dpmpp_sde's midpoint
1.5e-6 off). Through SamplerCustom on Anima: final latents 5.9e-6 .. 6.7e-5 (were O(1)); the parity reference now uses the real tree. DEPLOYED (72b68cd, Pages
46237023234), live check all green: Pages 17 / 17, Space 5 / 5, 24 UI drives.
**Still open from run 9:** dpmpp_2s_ancestral's NaN from sigma 1 on a
flow model is FIXED (run 12: ComfyUI's midpoint from sigma 1 is 0.9999 at any shift, the step taken as infinite; all three calls match);
**the CFG++ samplers on flow models DONE (2026-11-29, Anima runs 14 / 15, cfg 4, sigmas 1/0.5/0 and 0.9/0.6/0.3/0):** all eight
CFG++ samplers, dpm_2_ancestral and euler give ComfyUI's final latent to 5.5e-6 .. 7.3e-5 through SamplerCustom. Three were wrong and are fixed:
euler_cfg_pp takes the flow form x' = (1 - s') D + s' (x - (1 - s) U) / s (was the sigma-space form, 0.48 off); euler_ancestral_cfg_pp's VE-space
split now has its sigma-1 limit (down 0 at eta 1; was NaN); dpmpp_2s_ancestral_cfg_pp keeps the sigma-space (eps) step on flow models, as
ComfyUI does (was the flow step, 0.48 off). Fitted per call from the dumps: every coefficient and the noise weight exact to ~4e-8. DEPLOYED (562252b, Pages 46251295547),
live check all green: Pages 17 / 17, Space 5 / 5, 24 UI drives.
**LLLite DONE (2026-11-28, ML 5.8.39-local.2):** `AnimaLLLiteNodes.cs`: Load Model Patch (model_patches folder, MODEL_PATCH) and Apply
Anima LLLite (UNetOptions.AnimaLLLite, in force inside its sigma window like Deep Shrink); the Anima run loads the patch once, gives it the
picture once (the IMAGE goes to the device as [H, W, C] and is reordered there by the library's transpose; InpaintPicture with the mask),
and sets dit.LLLite per call. Against runs 4 / 5 on the RX 590: with the patch 6.4e-6 / 5.0e-6, without (the control) 2.6e-5 / 8.3e-6;
red-checked (the run not setting it: 0.90). Refused until measured: a picture of another size than the latent x 8, a second LLLite on one
model, the 3-channel control LLLites (any-test / depth: their ComfyUI runs first), a start / end window other than the run's (the window
logic is ControlNet's convention, not measured on LLLite).
**MERGED to main 2026-11-28 (714f68c, ML 5.8.39 from nuget.org; NOT deployed):** the Anima family + LLLite. The inpainting template
(run 11: as the template wires it, turbo OFF, 512 x 512, 4 steps cfg 4) gives ComfyUI's latent to 2.2e-5 and the picture at 77.6 dB; the
template is really txt2img with the LLLite (EmptyLatentImage, no img2img), the turbo toggle (ON by default) needs the LoRA below.
**LoRA on branch `anima-lora` (f5383d6, ML 5.8.40-local.1; merge when 5.8.40 is on nuget.org):** UseWeightsAsync takes LoraUse steps,
AnimaLora per file (strength x B A unmerged, DiT blocks only; the same file twice adds strengths), the run sets exactly its handle's LoRAs.
Run 10 through KSampler 8 steps: final latent 1.0e-3 (1.0), 8.3e-4 (0.5), 3.5e-5 without; red check 0.90 / 0.66. The with-LoRA latent
is ~30x further from ComfyUI's than the control: SETTLED by Tuvok (float64 replay of the 8 steps): the turbo trajectory
amplifies any per-call difference ~50x (float64 itself lands 3.8e-4 from ComfyUI with the LoRA, 5.8e-6 without), the LoRA path adds
nothing; the gap is the precise GPU kernels' fp32 error (~5x ComfyUI CPU's) amplified. Bound 1e-2 stays. Gaps seen on the way: Save Latent refused a
video-shaped (5-D) latent (FIXED ccb4e6c: byte for byte ComfyUI's file, which also corrected the header order);
KNOWN FLAKE (2026-11-28): Server.Tests A_node_that_throws_is_reported_with_its_message_and_the_queue_carries_on can time out (its 15 s
wait for the good prompt's execution_success) when the suite runs slow (148 s / 198 s runs, the Server and Nodes test processes sharing
the RX 590); 3 of 3 quiet runs (124 s) green. If it shows on a quiet machine, look at the GPU picture save under contention first. a null literal counts as a missing input in SpawnGen (ComfyUI accepts "compare_view": null). Measured 2026-11-28: ComfyUI
validates a present null by type: accepted for STRING, custom types (IMAGECOMPARE) and even a linked type (IMAGE); refused for INT ("Failed
to convert") and a COMBO (an exception). Low value (SpawnGen's Studio sends {} for compare_view); match it only if a real frontend sends null.
Browser pass on main DONE (10ff22d): Painter 10/10, Painter subgraph 13/13, mask editor, template status, and the new
drive-anima-templates (4 Anima templates without missing nodes, depth names only DA3; red-checked on the live site). ANIMA IN THE BROWSER (2026-11-28, drive-browser-anima.js): the preview graph
(512 x 512, 4 steps er_sde cfg 4) on WebGPU gives ComfyUI's picture at 62.3 dB (desktop 62.7), ~8 s a step on the RX 590, ~3 min with
the first-use downloads (6 GB at ~50 MB/s from circlestone-labs/Anima). DEPLOYED 2026-11-28 (Pages run 46148945676 from 155f2aa, AOT; Space published); LIVE CHECK ALL GREEN: Pages 17 / 17 examples, Space 5 / 5, 12 UI drives on each site 0 fail. The LLLite inpainting template in the
browser too (drive-browser-anima-inpaint.js, run 11 graph, turbo off): 77.6 dB vs ComfyUI, the desktop's figure; LoRA MERGED (776e58e, ML 5.8.40 + ILGPU 5.4.56 from nuget.org): the
template's default, turbo ON (run 13: the LoRA, 8 steps, cfg 1), gives ComfyUI's latent to 1.8e-6 / 89.5 dB on the desktop and 88.6 dB in
the browser (~5.5 s a step). 5.8.40's accuracy work: calls 2.5e-6..4.4e-6, preview template 5.4e-5 / 68.3 dB, LoRA 8 steps 2.9e-4.
**REGRESSION, LIVE ROLLED BACK (2026-11-28):** the 5.8.40 deploy (8fd0687) hangs the GPU in FLUX 3 Klein's VAE decode on WebGPU (RX 590,
DXGI_ERROR_DEVICE_HUNG after the 16 denoise steps); A/B on the same machine: 68aefc5 (ML 5.8.39) PASS 237 s, 776e58e (5.8.40) hung at 167 s.
CAUSE: SpawnDev.ILGPU 5.4.56, not ML (pinned A/B: ML 5.8.39 + ILGPU 5.4.56 hangs
the same way); Data's suspect: 5.4.56 takes WebGPU WarpSize from the adapter's subgroup size, 64 on the RX 590 (gcn-4, subgroups 64/64),
where it was 32, so ML's 32-lane shuffle paths fall back to paths never run there. Told Tuvok and Data. The rollback from a branch was REJECTED (the github-pages environment only
takes main; not loosened), so main REVERTS the 5.8.40 merge (c422d82: ML 5.8.39 / ILGPU 5.4.55, no Anima LoRA) and is deployed; re-apply
with `git revert c422d82` once ML 5.8.41 / ILGPU 5.4.57 pass the FLUX 3 Klein A/B. THE FIX IS PROVEN (2026-11-28 evening): ML 5.8.41-local.2 + ILGPU
5.4.57-local.2 (register attention gated on SupportsWarpShuffleLanes) pass FLUX 3 Klein (137 s) and all 17 browser examples on the RX 590;
an interpreted same-origin A/B against 5.4.55 shows no slowdown (SD1.5 191/217 vs 241/216 s). Worktree _scratch/wt-5841 + studio-5841
hold that test build. DONE: both on nuget.org; the LoRA is back on main (7d28f6c reverts c422d82) on ML 5.8.41 + ILGPU 5.4.57, suite 3573 / 0 / 3, the 7
Anima GPU tests as on 5.8.40; deployed (21e1b0c), LIVE CHECK ALL GREEN: Pages 17 / 17 (FLUX 3 Klein 150 s), Space 5 / 5, 24 UI drives. Was: the live sites redeployed from branch deploy-rollback-5839 (68aefc5, ML 5.8.39: no Anima LoRA live; its turbo default
refuses there). Main stays on 5.8.40 (desktop fine). Redeploy main when Tuvok's fix is out and FLUX 3 Klein passes in the browser.
**Then on Anima:** the turbo-ON templates end to end once anima-lora merges; LLLite control-picture patches; Anima in the browser (4.2 GB DiT).
**Depth Anything 3 (the depth template, the last Anima one) WAITING ON ML (2026-11-29):** ML runs DA3 only from ONNX exports; Tuvok
builds it natively from ComfyUI's depth_anything_3_mono_large.safetensors (Comfy-Org/Depth-Anything-3, sha256 9b44eda5...). His gate is
ComfyUI run 17 (`_DevComms/anima-run17-da3-depth-2026-11-29`, README there): the template's DA3 settings (504, upper_bound_resize, mono) on
compositor-a.png, the preprocessed input [1, 3, 504, 504] (ImageNet-normalised, tapped at DepthAnything3Net), the DA3_GEOMETRY (depth / sky
at the picture's size) and five DA3Render outputs; confidence is refused for Mono models by ComfyUI. Then: LoadDA3Model, DA3Inference,
DA3Render nodes measured on run 17, the depth LLLite (anima-lllite-depth-1) template run, the browser drive. Probe nodes added to
comfyui-ref/custom_nodes/spawngen_dump.py: SpawnGenDumpAny (every tensor in any value) and SpawnGenHookDA3Input.
Run 18 (`_DevComms/anima-run18-da3-sky-2026-11-29`: sky, a non-8-bit 600 x 392 input, v2_style twice) settled the rules (Tuvok): the
picture is TRUNCATED to 8 bits, ONE Pillow LANCZOS step straight to the multiple-of-14 size (600 x 392 -> 504 x 336); DA3Inference applies
NO mono sky overwrite; sky threshold 0.3; sky_mask grey = the raw sky, colored = Turbo (Google's polynomial) of it clipped; sky clip sets the
sky depth to the non-sky 0.99 quantile; v2_style's 1% / 99% bounds come from a RANDOM sample in ComfyUI (two renders of one depth differ by
up to 6.9e-4), so v2 renders match to ~1e-4, not exactly. ML 5.8.45: Da3Mono.LoadAsync / EstimateAsync (depth, sky at the picture's size) /
RenderV2Async / RenderMinMaxAsync (skyClip) / RenderSkyMask.
**DA3 nodes DONE (2026-11-29, ML 5.8.45):** `Da3Nodes.cs`: Load Depth Anything 3 (geometry_estimation folder), Run Depth Anything 3
(mono, upper_bound_resize; DA3_GEOMETRY holds depth / sky on the device, freed with the cache), Render Depth Anything 3 (depth / depth_colored
with v2_style or min_max and the sky clip, sky_mask grey / colored; v2_style ALWAYS leaves the sky out; raw, confidence, multiview,
lower_bound_resize, batches refused). Da3Tests against runs 17 / 18 / 19 on the RX 590: depth 7.9e-7 / 1.3e-6, every render within ComfyUI's
own sampling noise. On the way: ImageScale bilinear computed its source coordinate in double; torch does it in float32: now bit-exact
(0 of 705,600 differ; the old form flipped 47 of DA3's 8-bit input values). The depth LLLite TEMPLATE matches (run 20, Fixtures/anima/depth):
with ComfyUI's depth picture provided (its v2_style is sampled) the 8 calls are 8.5e-7 .. 5.6e-6, final latent 1.6e-5, picture 74.5 dB; with
SpawnGen's own depth picture 59.8 dB (it was reported as 74.5 dB until 2026-11-30: the test's second run on the same executor got the
provided run's sampler result from the cache, the stale-cache bug the M4 gate found; the own render is ComfyUI's within its sampled-bounds noise, max
2.4e-4) (red check, no LLLite: 13 dB). EVERY Anima template now opens and runs.
Deployed 412f29a (live check green: Pages 17 / 17, Space 5 / 5, 24 / 24 UI drives) but the depth template FAILED in the browser: Run Depth
Anything 3 cast services.GetService(typeof(MlRuntime)), and the browser registers only an IMlRuntimeProvider (GpuHelpers.RuntimeAsync is the
way; desktop tests register an MlRuntime, so they passed). Fixed + a non-GPU test that gives the nodes only a provider (red-checked: the NRE).
Studio now writes a failed run's engine traceback to console.error (the toast keeps the message only; AOT trims it to Arg_NullReferenceException).
Local publish, RX 590, drive-browser-anima-depth.js: 134 s, final picture 59.7 dB vs ComfyUI (max 5 / 255).
**LIVE 2026-11-29 (7f76982):** the depth template on Pages 127 s, 59.7 dB; live check Pages 17 / 17, Space 5 / 5, 24 / 24 UI drives.
Anima is done end to end (all five templates, desktop + browser). Open: parallel remote slices (Seven's M4 wire). Painter soft-stroke rule: settled 2026-11-29 (above).
**3-channel LLLite (any control) IN PROGRESS (2026-11-29):** ComfyUI run 16 (`_DevComms/anima-run16-any-control-2026-11-29`, fixtures
Fixtures/anima/anycontrol: the template graph, Canny -> invert -> Apply Anima LLLite any-test-like-v2 with no mask, 512 x 512, turbo off,
4 steps cfg 4 seed 42; the control picture is exactly 0 / 255). Waits on ML 5.8.45's AnimaKernels.ControlPicture (IMAGE [H, W, 3] in
[0, 1] -> [3, H, W] in [-1, 1], asked of Tuvok; he gates it on run 16). Then: AnimaModels' LLLiteAsync takes Channels == 3 through it (no
mask), a test of the template graph against run 16, the browser drive.
**DONE on ML 5.8.44 (2026-11-29):** AnimaModels takes Channels == 3 through ControlPicture (no mask; a mask is refused as unmeasured). The
template graph against run 16 on the RX 590: control picture bit-exact, each of ComfyUI's four calls (both cfg rows, run 16b) 1.2e-6 ..
1.2e-5 (red check without the LLLite: 0.04 .. 1.1); the final latent drifts to 3.2e-3 / 43.2 dB because cfg 4's 4 C - 3 U cancels hard under
this control (C, U 0.8 apart at call 0), the per-call differences carried by the trajectory. DEPLOYED (47cc5ea, Pages 46282311107): live check all green (17 / 17, 5 / 5,
24 drives) and drive-browser-anima-anycontrol.js on the LIVE site: 43.7 dB vs ComfyUI (desktop 43.2), no page errors.
(b, done above) LoRA on the Anima DiT (the base template's turbo LoRA: LoraLoaderModelOnly):
ML-side, applied at load from the LoRA file (agreed with Tuvok 2026-11-28; run 10 for his gate in `_DevComms/anima-run10-turbo-lora-2026-11-28`):
the file is PEFT lora_A / lora_B rank 32 without alpha, blocks.* (896) + llm_adapter.blocks.* (120); in ComfyUI the adapter's output is
UNCHANGED by it (0.0 at strength 1 and 0.5) while the DiT's call moves 1.01 / 0.236: apply it to the DiT blocks only;
(c) when ML 5.8.39 is on nuget.org: merge, the browser (the 4.2 GB DiT on WebGPU), the five templates.
**LLLite data ready ahead of time (2026-11-28, runs 4 and 5, `_DevComms/anima-run4-lllite-2026-11-28`):** anima-base-v1.0 +
anima-lllite-inpainting-v2 on compositor-a.png with a Painter rectangle mask, cfg 1, 2 steps, seed 7, and the same graph WITHOUT
AnimaLLLiteApply as the control; model calls, block 0 / 27 taps, final latents. In ComfyUI the patch is transformer_options patches
(`post_input` among them), not DiT modules. Effect: blocks.0 out 27 %, call output 123 % off the control; with LLLite the 2-step
picture already follows the input picture. Given to Tuvok for after the DiT.
**Steps, in order:** (1) the model files (sizes, hashes) onto L: for the ComfyUI reference (CPU runs ~ RAM: one model at a time,
--cache-none, the RAM / disk watchdog; nothing heavy while Riker runs live DayZ); (2) ComfyUI reference runs of image_anima_preview /
base_v1 with dumps of the encoder output, one DiT call, the sampler's latents and the VAE decode; (3) what SpawnDev.ILGPU.ML lacks for
the Cosmos DiT (ask Tuvok with the dumps; ranked: the DiT blocks first) and the Qwen3 hidden-state path; (4) SpawnGen nodes on the
library parts, parity on the dumps; (5) ModelPatchLoader + AnimaLLLiteApply (the inpainting template first: it is the Painter one);
(6) the templates open and run, then the browser.
**Steps, in order:** (1) black-box probe of the node in ComfyUI's Node 2.0 view (`probe-comfy-painter.js`): what the widget shows, its
tools (brush, eraser, sizes, colours, hardness, opacity, clear, undo), what a stroke stores in `mask` (an uploaded file name? where
and when is it uploaded), how width / height / bg_color are set from the widget, what it shows with an image linked; (2) black-box
runs through /prompt for the node's outputs: no painting, a painted file with and without `image`, sizes that differ from the
painting, bg_color, what MASK is (the painting's alpha?); fixtures from those; (3) the node in SpawnGen.Nodes.Core with tests on the
fixtures; (4) the widget's logic in SpawnGen.Editor with tests from the measurements; (5) the Studio side and a browser drive that
paints, runs and checks the outputs; (6) the five templates open and run. The ComfyUI reference server runs on :8199 while measuring.

## Tensors stay on the GPU (2026-11-19, TJ: "the RIGHT WAY TO DO IT so WELL WORTH IT")

**Why.** AGENTS.md rule 4 (zero-copy is law; browser bulk data stays in JS, never the .NET heap) binds SpawnGen's own types. Today IMAGE,
LATENT and MASK are `HostTensor`s (a managed `float[]`), so the site's Text to video example moves every frame GPU -> .NET floats (54 MB
for 25 x 512x352) -> a .NET pixel loop (SaveAnimatedWebpNode.Rgba) -> back to the GPU encoder -> the file to a .NET `byte[]` -> a JS Blob.
The libraries already take and give GPU buffers (Codecs 1.1.1: `ArrayView1D` frames in and the file out for WebP / FLAC / Opus); only
SpawnGen's types and the ML pipelines' host-only video results force the copies.

**Design.**
1. `HostTensor` (IMAGE / LATENT / MASK) gets device residency: an owned ILGPU buffer on the runtime's accelerator, a host array, or both.
   `Data` is the host array and throws while the tensor is device-only; `ToHostAsync()` / `ToDeviceAsync(accelerator)` copy once and keep
   both. Tensors are immutable once a node returns them. SpawnGen.Engine references SpawnDev.ILGPU.
2. The executor brings a node's tensor inputs to the host (awaited, so WebGPU's async readback works) unless the node is marked
   `[Node(DeviceTensors = true)]`: every host node keeps working unchanged, and each node converted to device work drops its copy.
3. Ownership: the result cache counts references to each tensor across its entries (Save nodes pass their input through) and disposes the
   device buffer when the last one goes (eviction, Clear, a lost device). A tensor no entry holds is disposed when the prompt ends.
4. Results: `IResultStore.SaveAsync` takes the file as a device buffer too. The desktop / server write it to disk (a terminal file sink).
   The browser's store keeps every result as a JS `Uint8Array` (written once from the device with `CopyToHostUint8ArrayAsync`); the page's
   blob URL is made from it in JS; .NET reads a result back only when a node loads one (Load Image (from Outputs)).
5. The ML video pipelines (LTX-Video, Wan 2.2, LTX-2) return their frames on the device: asked of Tuvok (the library returns a buffer the
   caller owns, IMAGE's layout [F, H, W, 3] in 0..1). Then VAE Decode, the samplers' latents and Load Image (Codecs' GPU decoders) the same.

**Order.** (a) device residency + executor + cache ownership (engine tests: host nodes unchanged, a device chain never touches the host,
buffers freed); (b) the browser's JS result store and device-buffer saves; (c) Save Animated WEBP from the device (RGBA kernel, Codecs'
`ArrayView1D` animation encoder); (d) the LTX / Wan / LTX-2 nodes on the library's device frames; (e) Save Image / Preview Image (Codecs'
GPU PNG), Save Video / WEBM / Audio, VAE Decode / Encode, Load Image; (f) every remaining node that touches `.Data` in bulk, by use.
Each step: the Text to video example timed in Chrome on the RX 590 before and after (node time, total, page heap), the suite, the drives.
**Status (2026-11-19 evening):** (a) done (90ade44, DeviceTensorTests red-checked); (b) + (c) done (0728817: JS-side browser results,
Save Animated WEBP on the device, ComfyUI parity byte for byte on CPU and RX 590). Waiting: Tuvok's DeviceFrames (ML 5.8.25-local.2) for (d);
Geordi's exact-size EncodeAnimationToDeviceAsync / ToUint8ArrayAsync (replaces the worst-case output buffers). Input files: done 2026-11-20 (A):
uploads, drops, the mask editor's PNG and the example pictures stay in JS (IInputStore.OpenAsync / SaveAsync(StoredBytes), the engines'
UploadFileAsync(Blob), the drop handled in C#, a PNG's workflow found chunk by chunk). (B) on branch load-image-device (74774e4): Load Image decodes on the
device (IPictureDecoder / GpuPictureDecoder over Codecs), exact on the decode corpus on CPU, OpenCL and WebGPU (RX 590). Merge after: Codecs'
WebGPU PNG decode finishes a 512x512 picture (today >2 min / driver watchdog; Geordi, after 1.1.3), the server tests' slowdown is fixed (done on the branch: one shared
GPU runtime, 152 s -> 22 s), and Codecs 1.1.4-local.1 (PNG eXIf orientation) for CodecsDecodeCorpusTests. Load Image's host decoders
were made correct first (efb0832: 16-bit, tRNS, interlaced, PNG orientation, CMYK; TJ: decoding is held to correctness, not ComfyUI's PyAV).
(e) part 1 done (996f1aa): Save Image / Preview Image / every SaveTempAsync preview encode a device picture with Codecs' GPU PNG
(DevicePictureTests, red-checked). Audit after it (2026-11-19): IVaeModel is float[] in / out with a .NET NHWC loop (VaePictures.FromVae),
and UNetRun.PredictAsync is float[] in / out, called every step and CFG branch while the sampler math runs in .NET. By bytes moved the
order is: (d) video frames (Tuvok DeviceFrames), (f) VAE decode / encode on the device (asked of Tuvok: every VAE, NHWC 0..1 out), (g) the
model forward on device views (asked of Tuvok) + SpawnGen's sampler math as device kernels (latents stay on the device between steps).

## The site is the doorstep (2026-11-19, TJ)

TJ: the GitHub Pages site is where people decide whether to try SpawnGen; if it does not work there, no one tries the desktop app. After every
Pages deploy: run EVERY example to the end on the live site in Chrome on the real GPU (`tools/studio-browser-test/drive-site-examples.js`,
default URL the live site; look at each screenshot, out/site-ex-<n>.png), the template browser drive (`drive-template-status.js`), the
upload / App drives; report what was not covered. Found and fixed 2026-11-19 (first full pass, 14 of 15 examples ran):
- Inpainting ran but redrew nothing (example.png has no transparency, so the mask was empty): example_inpaint.png (coat transparent) ships
  beside example.png; ExamplesTests fails any example that uses Load Image's MASK on a picture without one.
- Image to 3D (TRELLIS.2) refused in the browser ("range streaming not wired into this node yet"). TJ: ALL ML runs in the browser and on
  the desktop; no model is desktop-only (the ML demo itself runs image-to-3D and text-to-3D). Fixed at the engine, not per node: the browser
  engine's model source is StreamingModelSource (the ML demo's TRELLIS.2 recipe applied per file: cache in OPFS what fits, stream the rest
  with range requests), so TRELLIS.2 and LTX-2 run in the browser with no special case. A "desktop app" label and an LTX-2 browser refusal
  added earlier the same day were reverted.
- No video examples: Text to video and Picture to video (LTX-Video 2B 0.9.8 distilled, the existing node; about 8 GB of weights on first run).
- Templates showed ComfyUI's whole catalog (772) alike, most with "(missing)" nodes: wwwroot/template-needs.json (tools/templates-manifest)
  lists each template's nodes and model files at a pinned Comfy-Org/workflow_templates commit (the Studio and the server open that commit);
  the browser shows Opens (every node here, the default; 100), Ready (every model file too; 6 in a browser), All, with a badge per card.
- The Speech example saved with Save Audio (FLAC) (DEPRECATED): now Save Audio (Advanced), flac; its note no longer says the listener needs a
  desktop GPU (Parakeet ran in the browser).
- Running every example in a row on the live site lost the WebGPU device at FLUX 3 Klein (it runs alone: 162 s), and every later example then
  failed until a reload. Two fixes: MlRuntime.GetOrLoadPipelineAsync frees the per-node pipelines a prompt has not used before anything new
  loads (PromptScope; ModelResidencyTests), and the browser engine watches GPUDevice.lost and opens a new device for the next run, clearing
  cached outputs (drive-device-lost.js, a real loss through ?testhooks=1; red-checked). Not freed yet: models handed out as MODEL / CLIP /
  VAE (SD checkpoints): they need an unload that reloads on demand, if the full sequence still runs out of GPU memory.
- Hugging Face counts every /resolve/ range request (3,000 per 5 min anonymous); Tuvok is moving ML's three readers to resolve once and range
  the CDN URL (library-bug-reports.md GAP-ML-HF-RESOLVER-RATE).
- Hosted model files (2026-11-19): wwwroot/model-catalog.json (tools/templates-manifest, the same pinned template commit) lists the 403
  model files ComfyUI's templates name with the Hugging Face repo, path and models folder ComfyUI fetches each from; both engines register
  them (HostedModels: the loaders of diffusion_models / text_encoders / vae / controlnet / latent_upscale_models / checkpoints / loras list
  them; a file in the models folder wins). In the browser the template list's Ready went from 6 to 97 of 100, and ComfyUI's SDXL Turbo
  template ran to the end in the local browser Studio with its 6.9 GB checkpoint fetched from Hugging Face (228 s, drive-template-run.js).
- Hugging Face Space (2026-11-19, TJ's idea: traction where ML people are): https://huggingface.co/spaces/LostBeard/spawngen (static SDK,
  app at lostbeard-spawngen.static.hf.space). It serves the GitHub Pages AOT build with the base href "/" and tools/hf-space/README.md as its
  card (the models it uses: those models' pages list the Space). tools/hf-space/publish.sh [pages-run] publishes a Pages run (gh + hf). The
  Space redirects / to /index.html: the Studio answers that route too. Run the site drives against the Space URL after each publish.
- TJ opened Wan 2.2 14B Text to Video (marked ready): a subgraph node with its inputs "connected to nothing". Two fixes: (1) Ready needs every
  model to be one SpawnGen has run (tools/templates-manifest/verified-models.json, 29 files with evidence; Ready 15 of 100 in the browser,
  the rest "not run in SpawnGen yet"); (2) ComfyUI's promoted widgets: a subgraph input that feeds an inner widget shows on the subgraph node
  as that widget with the inner value and the port's label, its value goes to the inner widget when the graph runs, and saving writes the
  values into the definition's inner nodes with the instance's widgets_values empty, as ComfyUI does (PromotedWidgetTests on the template,
  red-checked). 49 of the 100 templates whose nodes all exist use promoted widgets.
Open, measured: FLUX 3 Klein's first run in the browser took 20 min (download). Fixed 2026-11-20: Upscale, Remove the background and Pose and object detection had nodes that grew over their neighbours once pictures showed (ApiPromptImport reserves the square picture; ExamplesTests checks every example). Not covered: a tall portrait picture in a user's own API prompt can still grow past the square room. Wan 2.2 5B Turbo now runs in the browser (ML 5.8.24, RX 590 Chrome: 1280x704 x 9 in 421 s warm, ab6f7ef);
next decide whether it is an example (its weights are ~12 GB); the template "Ready" set for the browser (6) grows only with hosted model files.

## Resume here (state at 2026-11-14 end of day)

- **2026-11-16: ml-local-flux1 merged into main** on SpawnDev.ILGPU.ML 5.8.18 + SpawnDev.ILGPU 5.4.34 (nuget.org): Z-Image, FLUX.1
  (checkpoint and split, Krea), Generate Text, Qwen-Image, Qwen-Image Edit 2509 (Text Encode Qwen Image Edit Plus) all on main; GPU checks on
  the release unchanged (RX 590). **Qwen-Image Edit 2511 runs on main** (ml-local-2511 merged 2026-11-16 on
  SpawnDev.ILGPU.ML 5.8.19, nuget.org): calls <= 9.7e-4 (the ~1e-3 is float32 in ComfyUI's own run), graph 52.4 dB;
  codecs-unreleased merges when SpawnDev.Codecs is released. The lines below are the state before the merge.
- main = this commit: the box canvas, the crop editor, the templates browser, AeVae / InstructPixToPix, PLANS. All suites pass.
  2026-11-15: main on SpawnDev.ILGPU 5.4.33 (nuget.org) with ML 5.8.17; suites pass (3173 / 3 skipped).
  2026-11-15: ml-local-flux1 = 131d35d on ML 5.8.18-local.5 + ILGPU 5.4.33: Krea = ComfyUI (calls 2.35e-6 / 2.39e-5, 65.7 dB; bounds
  tightened), Generate Text passes min_p / presence_penalty. Waiting on Tuvok: the library refuses min_p 1.0 (ComfyUI allows it), so
  Sampling_takes_min_p_and_presence_penalty fails until then. codecs-unreleased = 796db3e on ILGPU 5.4.33.
  main builds with 0 warnings (2026-11-15): the Studio assembly is browser-only (SupportedOSPlatform), the preview-frame parser moved to
  SpawnGen.Editor.PreviewFrames, CA2014 / CS9124 / CS8602 / CS8604 / CS8620 fixed. Keep it at 0.
  2026-11-15: ml-local-flux1 = 0b3deab: **Qwen-Image runs** (split graph, = ComfyUI on the RX 590: conditioning 4.4e-6, calls 1.7e-4, VAE 8e-7,
  graph 72.5 dB, 356 s at 256 px), QwenImageTests. The library's Qwen text encoder takes exactly 512 ids (prompts over 473 tokens refused;
  asked of Tuvok, docs/library-bug-reports.md GAP-ML-QWEN-TEXT-LENGTH). Next on the branch: Qwen-Image Edit 2509 (TextEncodeQwenImageEditPlus:
  vision rows, reference latents) when Tuvok's 2509 path is in a -local; the dumps are his (_DevComms 2026-11-15-1425 / 1450).
  2026-11-15 later: ml-local-flux1 = 8402f6f on ML 5.8.18-local.7: Qwen-Image prompts of any length; **Text Encode Qwen Image Edit Plus**
  (encode side = ComfyUI: conditioning 4.4e-5 / 7.3e-5, reference latents 1.2e-6; vision and reference resize rules measured, QwenImageEditTests).
  **Qwen-Image Edit 2509 runs** (7151226, ML 5.8.18-local.8): model calls with 1 / 2 references = ComfyUI (<= 7.9e-4), the 2509 graph 48.8 dB
  (its negative's sigma-0.75 call is ~140x input-sensitive: measured, see QwenImageEditTests). Merge ml-local-flux1 when ML 5.8.18 is on nuget.org. Big model files live on L: (comfyui-ref/models).
  Sent Tuvok 2026-11-15: 2509 dumps (encode 1 / 2 pictures, both sampling runs), CLIP vision H (_DevComms 2026-11-15-1500: pixel input
  bit-exact). Wan 2.1 i2v 14B: encode side sent (_DevComms 2026-11-15-1535: umT5, WanImageToVideo's concat latent / mask / vision output); the sampling
  stage does not fit NV1080's 32 GB in ComfyUI (the fp8 14B load alone): **parked** (TJ, 2026-11-16: no machine with more RAM); the encode side
  stays gated in the library. Next family (Tuvok): **Qwen-Image Edit 2511** (fp8mixed, 20.5 GB; encode = 2509's; index_timestep_zero
  references): ComfyUI runs in _scratch/probe/qwenedit (stages e2511_1 / e2511_2 / d2511_1). Merge ml-local-flux1 when ML 5.8.18 is on nuget.org
  (Tuvok is cutting it 2026-11-16).
- Branch `ml-local-flux1` (worktree `_scratch/wt-flux1`) = 70b6802 on SpawnDev.ILGPU.ML 5.8.18-local.3 + SpawnDev.ILGPU 5.4.32: Z-Image,
  FLUX.1 (checkpoint and split), Generate Text, measured on the RX 590 (Flux1Tests, Flux1SplitTests, ZImageTests, TextGenerateTests,
  AeVaeTests tightened). Next there: **Qwen-Image** ((d) in the -local.2 list below; Tuvok's API in his messages / Docs; dumps in
  _DevComms 2026-11-14-0800); then MinP / PresencePenalty when the next -local (ILGPU 5.4.33) lands, and Krea's bounds tighten then.
  Merge to main when ML 5.8.18 is on nuget.org.
- Branch `codecs-unreleased` (worktree `_scratch/wt-codecs`) = e889bfa: main merged, Codecs 1.0.2-local.19 + ILGPU 5.4.32, suites pass.
  Merge when SpawnDev.Codecs is released.
- Models for the GPU tests: SPAWNGEN_MODELS_ROOT = the ComfyUI reference install's models folder (big files live there on L:, not on C:) (_scratch/comfyui-ref/models: Z-Image,
  FLUX.1 checkpoint, Krea, Qwen-Image files, qwen_3_4b, clip_l, t5 fp8_scaled, ae); FLUX.2 / LTX use SpawnGen's own models folder.
- The ComfyUI reference server is stopped; restart it for probes (reference-comfyui-ref-tooling memory). Probe nodes in
  comfyui-ref/custom_nodes/spawngen_dump.py now include SpawnGenHookTokenIds, SpawnGenHookVaeModules and SpawnGenHookModelModules.

## Now (in order)

0. **ACE-Step 1.5 (music) in SpawnGen** (2026-11-17, SpawnDev.ILGPU.ML 5.8.20-local.2; branch `ml-local-acestep`). **Status 2026-11-17:** nodes done and measured (PARITY.md 3b: template graph 8.4e-5 latent / 2.1e-4 audio with ComfyUI's table as a fixture, 1.6e-2 with the MIT silence latent); waiting on Tuvok publishing 5.8.20 to nuget.org, then merge to main. Later: VAE Encode Audio (measure its posterior noise first), fractional durations (measure ComfyUI's prompt printing), a batch dimension on AUDIO. ComfyUI's
   audio_ace_step_1_5_split graph: UNETLoader acestep_v1.5_turbo, DualCLIPLoader type ace (qwen_0.6b_ace15 + qwen_1.7b_ace15), VAELoader
   ace_1.5_vae, TextEncodeAceStepAudio1.5, EmptyAceStep1.5LatentAudio, ConditioningZeroOut, ModelSamplingAuraFlow 3, KSampler, VAEDecodeAudio.
   Design: the encode node makes the conditioning ComfyUI's way (caption states [1, n, 1024] + lyric embeddings + audio codes from the
   1.7B LM when generate_audio_codes is on); the model runs ONE call per sampler step (AceStepConditionEncoder for the encoder states, the
   context [source | ones], AceStepDiT.Forward for the velocity), so every SpawnGen sampler / scheduler works; latents are 3-D [b, 64, frames]
   (25 frames per second, 1920 samples each); the VAE decodes to stereo 48 kHz. The silence latent is ACE-Step's MIT silence_latent.pt
   (ComfyUI's own table is GPL data: never shipped; it is a test fixture only), so whole runs sit ~1.6e-2 from ComfyUI's, the parts tight.
   Measure first (black box): ConditioningZeroOut on ACE conditioning (lyrics, codes zeroed?); EmptyAceStep1.5LatentAudio's frame count for
   fractional seconds; the model's own schedule without AuraFlow; that LATENT = the model's space (final latent vs the last call). Then:
   the nodes, tests against Fixtures from _DevComms 2026-11-17-0010 / 1100 / 1230, a browser check, PARITY.md.

Measured 2026-11-14 (`_scratch/count_missing_noapi.py`, the 254 templates without paid API nodes): what a template still lacks is almost
always a model family (Tuvok) or Save / Load Video (Geordi's release); SpawnGen's own nodes unlock little alone. So the host side of the
families Tuvok builds next is done ahead of him, measured against ComfyUI, and the rest waits.

1. **FLUX.1 / Z-Image, SpawnGen's side, before the library's models land** (FLUX.1: 8 templates need no other node; Z-Image: 6):
   - ~~Load VAE / VAE Encode / VAE Decode with ComfyUI's ae.safetensors~~ done (1233d7d, ML 5.8.17; encode differs at a few single latent
     cells, invisible after decoding: the library's fp16 weight storage, proven by Tuvok; full precision for fp32 files in the next ML release,
     then tighten AeVaeTests' A and C bounds to 2e-3).
   - ~~InstructPixToPixConditioning~~ done (4 templates: FLUX.1 canny / depth, HiDream E1; measured against ComfyUI with ae).
   - CLIPTextEncodeFlux (flux_schnell_full_text_to_image): schema and conditioning layout now, runs when the library's T5 / CLIP-L land.
   - **In progress on branch `ml-local-flux1`** (worktree `_scratch/wt-flux1`, SpawnDev.ILGPU.ML 5.8.18-local.1 = ML master 33128b23, which
     has FLUX.1 dev, Z-Image Turbo and Generate Text from ComfyUI's files, gated by Tuvok on CUDA against SpawnGen's dumps; calls in the
     library's Docs/flux1.md). Order: Z-Image (8 templates; its 6B transformer suits 8 GB), Generate Text (qwen_3_4b), FLUX.1 (12B, blocks
     stream past a VRAM budget). Each measured against ComfyUI on the RX 590 (the first AMD numbers). Merge when the ML release is out.
     - Z-Image done on the branch (5a246db): = ComfyUI on the RX 590 (conditioning 3.9e-6, model calls 1.9e-5, the template graph's picture
       68.6 dB at 256 px, 121 s). Those AMD figures showed CUDA's tensor-core path rounding activations to bf16 (5.6e-3 there): Tuvok fixes it
       in the shared GEMM (hi + lo bf16 halves). Waiting: -local.2 with the per-call caption length (cfg above 1 without reopening).
     - Generate Text waits for the library's 8-bit load option (bf16 -> Q8_0 on the device, ~4.3 GB): qwen_3_4b's 8.05 GB of bf16 does not
       fit an 8 GB card.
     - FLUX.1 dev done on the branch (eca3faf): Load Checkpoint takes ComfyUI's all-in-one flux1-dev-fp8.safetensors; = ComfyUI on the RX 590
       (T5 1.4e-5, pooled CLIP-L 1.4e-6, model calls 4.7e-6 / 8.5e-6, the checkpoint graph's picture 69.4 dB at 256 px, 45 s).
     - Qwen-Image dumps sent (_DevComms 2026-11-14-0800): LATENT [b, 16, 1, H/8, W/8]; a system-prompt template whose first 34 tokens
       ComfyUI drops; cond and uncond as separate calls. Tuvok ports it next.
     - **-local.2 done on the branch (2026-11-14):** Z-Image opens once per picture size and passes each call's caption length, precise
       text encoders (604024a); the split FLUX.1 graph (Krea fp8_scaled + clip_l + t5 fp8_scaled) checked on the RX 590: calls 1.3e-3 / 2.6e-3,
       T5 4.7e-3, clip_l 1.35e-6, 55.6 dB, the library's two stated gaps (ILGPU's bf16 rounding in kernels, fixed in 5.4.33; the T5's
       folded scales), the bounds to tighten when they land; Generate Text (135e333, ebd178c): Q8 on the RX 590, ComfyUI's sentence with
       one word changed, the thinking split as ComfyUI's; min_p / presence_penalty asked of the library (on ML master 241611cb, in the next -local with ILGPU 5.4.33: then pass GenerationConfig.MinP and
       PresencePenalty from sampling "on"; seeded draws use the library's RNG, not torch's). **Next: Qwen-Image (d) below.**
     - The -local.2 list (Tuvok, 2026-11-14), (a) to (c) done: (a) Z-Image: open the transformer once with maxCaptionTokens and pass each call's length;
       set Flux2TextEncoder.PreciseActivations = true for the lumina2 encoder (CUDA; OpenCL is fp32 already); (b) the split FLUX.1 graph's
       fp8_scaled files (scale_weight read), and UmT5Encoder.PreciseActivations = true for FLUX.1's T5 (CUDA); (c) Generate Text with the automatic Q8_0 load (13 of 23 greedy tokens = ComfyUI's with thinking
       off, 159 / 159 with it on: say so in the node's docs); (d) Qwen-Image: WanVae in Wan 2.1 mode (LATENT raw [16, 1, h, w], the VAE takes
       the normalised latent: convert at the node, as Wan 2.2), text = Qwen2.5-VL's last hidden state after the final norm, rows from 34 on
       (Flux2Weights / Flux2TextEncoder with layer 28 and finalNorm, PreciseActivations on), QwenImageTransformer (timestep sigma, output the
       velocity, FLUX.1's patchify on the one frame; on 8 GB most blocks stream: expect minutes per step at 1328 px).
     - Next on the branch: the split FLUX.1 graph (Load Diffusion Model + DualCLIPLoader flux + Load VAE ae: flux_dev_full_text_to_image and
       the Krea / Fill / Kontext templates; T5 and CLIP-L from ComfyUI's own t5xxl / clip_l files), schnell, then Generate Text when Q8 lands.
2. **Generate Text (ComfyUI's TextGenerate, 26 templates)**: a CLIP loader's text encoder file run as a language model (prompt
   enhancers in the FLUX 3, Qwen-Image 2.1, Krea 2, Moss, Ernie, HiDream O1 and Stable Audio 3 templates; four plain LLM templates). The library
   generates from GGUF files and Gemma4 only, so it is asked of Tuvok: generation from ComfyUI's own files, qwen_3_4b first (SpawnGen already
   loads it for FLUX.2 Klein; all 36 layers and the final norm are in the file, the output head is tied to the embeddings). ComfyUI's behaviour
   measured (black box, `_scratch/probe/textgen`): llm_qwen3_text_gen's graph, greedy (sampling_mode off), "Describe a red apple in one
   sentence." gives "A red apple is a round, juicy fruit with a smooth, shiny red skin and a sweet, tart flavor."; with thinking on, the
   thinking text comes out on `thinking` without its tags and max_length counts it (160 tokens of thinking left generated_text empty).
   Token-exact references sent (prompt ids as templated, greedy ids, both modes; _DevComms 2026-11-14-0600 folder). Tuvok queued it after
   Z-Image, fed through his GGUF decode engine if the safetensors fit it. Then SpawnGen's node: the schema (sampling on / off as a dynamic combo, image / video / audio inputs refused until the model takes them).
3. **ComfyUI's 3D nodes**, after the families that use them: outside the paid-API templates the missing 3D nodes appear only in
   Pixal3D / TRELLIS.2 from ComfyUI's split files (2 templates: Save 3D (Advanced), Preview 3D (Advanced) and the MESH chain), Hunyuan3D 2.x
   (4: Voxel to Mesh) and TripoSplat (1: the splat nodes). The list of 35 missing nodes and their schemas: `/object_info` of the reference install.

## Waiting on others

| what | who | then |
|---|---|---|
| SpawnDev.Codecs release on nuget.org | Geordi | merge `codecs-unreleased`: Load / Save Video, Save WEBM, Save Audio FLAC / Opus / MP3 (240 + 68 + 36 template uses) |
| the model families below | Tuvok | SpawnGen's nodes for each, measured against ComfyUI |
| GPU lossless animated WebP ~60x slower than libwebp on the RX 590 (25 x 512x352: 1.0.1 345 s, 1.0.2-local.18 373 s and 48% larger; libwebp 5.9 s); _DevComms 2026-11-14-0500. Geordi's diagnosis: a one-thread LZ77 tokenizer run 7-10 times a frame (a parallel one is in progress); local.18's size from transparent pixels cleared to black (to get libwebp's predicted colour); the lossy encoder is slow too (2.15 s a frame on a 4070). Fixed in Codecs 919c2a7 (local.19 after Data's ILGPU gate): on a 4070 the full-frame call 4.26 -> 0.24 s a frame, same bytes; the WebPAnimEncoder call 3.71 -> 0.36 s a frame, 4.79 -> 3.77 MB (libwebp 3.24); lossy next. **local.19 on the RX 590 (fe78d9a on codecs-unreleased): the node's call 373 -> 31.1 s, 3.54 MB; the full-frame call 345 -> 19.4 s, same bytes (libwebp 5.9 s); lossy and the last 9% of size still Geordi's** | Geordi, high: every video save | time his build on the RX 590 (`VideoNodeTests.Save_Animated_WEBP_encode_timing_for_a_clip`, frames in the _DevComms folder) |
| AVIF writer (Save Image (Advanced) avif) | Geordi, low: no template uses it | the avif option |

## Model families asked of SpawnDev.ILGPU.ML

Counted from ComfyUI's template package (comfyui_workflow_templates_json 0.1.122: 635 templates, the 328 with paid API nodes left out), strict
file-name matches, a template counted once per family, 2026-11-13 (`_scratch/count_missing.py` and the family count in the session notes).
Recount only when the template package changes. Every family is loaded from ComfyUI's own files through its split loaders; SpawnGen measures
ComfyUI's LATENT, conditioning and sigmas and sends the dumps before the library builds. Requests: _DevComms `*-Lore-TO-Tuvok-*`
(2026-11-13-2045 FLUX.2, 2026-11-13-2350 this list).

| family | templates | status |
|---|---|---|
| FLUX.2 Klein 4B (split graph) | 5 | done, on main since 2026-11-14 with ML 5.8.17 (text to image, editing, base cfg, 1024) |
| Qwen-Image | 43 | t2i, Edit 2509 and Edit 2511 (1-3 pictures) on main (ML 5.8.19), = ComfyUI |
| Wan 2.1 / 2.2 14B | 24 | requested; Tuvok's 3rd, with CLIP vision |
| CLIP vision (ViT-H, SigLIP 384, ViT-G) | 21 | ViT-H dumps sent 2026-11-15; with Wan 14B |
| LTX-2 / 2.3 / 2.5 (19-22B audio + video) | 18 | requested; Tuvok's 4th. 2026-11-17: LTX-2 19B fp8 runs as a ComfyUI reference on NV1080 (encode 39 GB, transformer 49 GB private: the mapped checkpoint pages; ~3 min a call at 64x64x9); Gemma 3 12B fp4_mixed nvfp4 decode measured bit-exact; first call dumps sent (_DevComms 2026-11-17-1700), then the encode / call / decode taps (1900). TJ: weights licences do not bind our code; Tuvok ports from diffusers' ltx2 (Apache-2.0). SpawnGen's host nodes done (PARITY.md 3b); the model nodes wired and matching ComfyUI on branch ml-local-ltx2 (merge with SpawnDev.ILGPU.ML's next release). Next: batched CFG in the guider (one weight stream per step for streamed models), then LTXVImgToVideoInplace / LTXVPreprocess / LTXVAddGuide once the library has LTX-2's VAE encoder, LoRAs and the latent upscaler (asked of Tuvok 2026-11-17). LTX-2.5 is gated on Hugging Face | **LTXVAddGuide done 2026-11-18** (24 templates use it; PARITY.md 3b has the measured rules and figures). Template coverage (2026-11-19, against SpawnGen's object_info): video_ltx2_t2v / i2v / canny_to_video have every node; depth_to_video lacks LotusConditioning (the Lotus depth model: a model family to request). LTXVImgToVideoInplace runs through the sampler on ML 5.8.23 (Ltx2Guide.InPlace; 2026-11-19). Waiting: the canny / depth IC-LoRA files (ltx-2-19b-ic-lora-*-control, not downloaded). Get IC-LoRA Parameters / AddGuide's iclora_parameters are only in the LTX-2.3 templates (model not in the library yet). | FLUX.1 (dev, schnell, Kontext, Fill) | 13 | requested; Tuvok's 1st (ae.safetensors first): dumps in Now 3 |

**Browser engine page freeze during a model's first load (measured 2026-11-19, low):** the page stops answering while SpawnDev.ILGPU.ML builds the model after the download (Depth Anything V2: DepthEstimationPipeline.CreateFromHubAsync). 32.4 s in the local non-AOT Studio (dotnet run, .NET interpreted), but at most 1.6 s on the AOT build users get (GitHub Pages: whole first run 16 s). Only the dev build is affected badly; the 1.6 s hitch could go if the library yielded during the build.

| ACE-Step | 9 | 1.5 (7 templates; MIT) ComfyUI dumps sent 2026-11-17 (_DevComms 2026-11-17-0010 / 1100); Tuvok: codes off / on, VAE, LM teacher-forced = ComfyUI. **Licence-driven gap:** ComfyUI's silence latent is ComfyUI's own (GPL) table, never shipped; the MIT silence_latent.pt puts a whole run 1.6e-2 (latent) / 3.4e-2 (audio) from ComfyUI's (1.8e-4 with ComfyUI's table as a test fixture). VAEEncodeAudio samples the posterior: measure its noise before claiming parity. Package after the LM sampling loop. v1 (3, Apache-2.0) after |
| HunyuanVideo | 9 | requested |
| Z-Image | 8 | requested; with FLUX.1 (shared ae, qwen_3_4b) |
| HiDream | 7 | requested |
| Generate Text (TextGenerate) from ComfyUI's text encoder files | 26 | requested 2026-11-14: qwen_3_4b first (Now 2); Tuvok: after Z-Image |
| Hunyuan3D 2.x (image to 3D, VAE to voxels) | 4 | not yet asked (Now 3) |
| TRELLIS.2 / Pixal3D from ComfyUI's split files (SpawnGen has the library's one-node TRELLIS.2) | 2 | not yet asked (Now 3) |
| TripoSplat (image to Gaussian splat) | 1 | not yet asked (Now 3) |
| FLUX.2 Klein 9B, FLUX 3 (ComfyUI's files), FLUX.2 dev | 4, 4, 3 | after the above |

Already in the library and in SpawnGen: SD 1.x / 2.x / SDXL (single file and split), SD-Turbo, FLUX.2 Klein 4B and FLUX 3 Klein (one node
each, the library's exports), Wan 2.2 TI2V 5B (one node and the split graph), LTX-Video 2B (Now 1), TRELLIS.2, Kokoro, Parakeet, small LLMs.

## SpawnGen work that needs no library (after Now)

0. **The subgraph slicer for SpawnDev.Hive (Seven, 2026-11-28; TJ approved the split 2026-11-29: the slicer, parallel remote slices and
   the cross-peer cache key are SpawnGen's (Lore); plan: SpawnDev.Hive/Plans/PLAN-Hive.md).** Remoting is a SUBGRAPH as ComfyUI
   API JSON, not a handle (patches are delegates; UNetOptions, ControlUse, WeightMerge, LLLite pictures do not travel as (repo, file)):
   given a prompt and a node, cut out the node plus its upstream slice, turn the tensors that enter from outside into data inputs, run the
   slice on a SECOND executor and splice its outputs back. Gates, in order: (1) determinism pre-gate: the same KSampler twice locally, bytes
   equal (PASSED 2026-11-29 on the RX 590 OpenCL: AnimaTests.The_same_sampler_graph_gives_the_same_bytes_every_run, two executors and a fresh
   runtime, 0 of 65536 bytes differ; red check seed 43: 59863 differ); (2) the sliced run on a second local executor gives the same bytes as the whole prompt (PASSED 2026-11-29: `PromptSlicer.Upstream` +
   `ExecutionOptions.ProvidedOutputs`; an Anima KSampler slice, 6 nodes / 888 chars of JSON, on a fresh runtime, spliced back: 0 of 196608 picture
   values differ and the spliced run executes only vae, dec, out; PromptSlicerTests in the suite; red-checked); (3) Seven's
   M4 remote run.
   **Cross-peer cache key DONE (2026-11-29):** `PromptExecutor.ContentKey(graph, nodeId, backend, identity, settings)`: SHA-256 over the
   node type, its coerced values and its upstream keys (never node ids), the backend at the root, null for an always-run node or a value with
   no text form; `ModelIdentity.Of` (Nodes.ML) is the identity: each model-file name's resolved kind / repo / file SAME-PEER ONLY until content ids
   (Seven: unpinned hosted files and folder + name local files can put different weights under one key = a silently wrong shared result).
   LOCAL SIDE DONE (2026-11-29): `DesktopModelSource.GetContentIdAsync` hashes a models-folder file once
   (sha256, remembered in <models>/.spawngen-content-ids.json by path|size|mtime) and `ModelIdentity.ForSharingAsync(graph, contentId)` gives
   the content identity, or null (share nothing) when any named model has no content id. HOSTED SIDE: Tuvok, after ML 5.8.42 (mirror index
   carries sha256s; the downloader records the host's claimed sha256 + resolved commit per store entry; IModelSource.GetContentIdAsync returns
   it; query again after OpenAsync since `main` can move). Until then hosted files return null, so nothing hosted is shared.
   ML side DONE (Tuvok, ML master 1b26f486, ships in 5.8.44): IModelSource.GetContentIdAsync, "sha256:<hex>" of the exact bytes OpenAsync
   returns or null (copies cached before it answer null until re-downloaded). On 5.8.44: DesktopModelSource asks `Remote.GetContentIdAsync`
   for hosted files (after the open), StreamingModelSource the hub's; then ForSharingAsync covers hosted models too. DONE (5.8.44): DesktopModelSource
   and StreamingModelSource forward GetContentIdAsync; a downloaded file's id is the sha256 of its bytes (network test, red-checked). Left after that: parallel remote
   slices (only across devices, after Seven's M4 wire). Concurrency stays out of scope (local branches stay sequential: one big model at a time on 8 GB, shared stateful models).
   **M4 remote slices: the plan (2026-11-30, Seven: build it on SpawnDev.Swarm 0.2.2 now).** Transport: `SwarmSession` app messages (NOT
   AiWireFrame: that carries JSON bodies; tensors must travel as raw bytes). SpawnGen owns types 0x200..0x2FF (Seven records it in PLAN-Hive):
   0x200 SliceRequest {RequestId (16 bytes), Backend, SliceJson, OutputNodeIds, Tensors[] (NodeId, Slot, Kind, Shape, f32 LE bytes)}
   on Bulk; 0x201 SliceResult {RequestId, Outputs[] the same form} on Bulk; 0x202 Cancel {RequestId} on Control; 0x203 SliceError
   {RequestId, Code, Message} on Control. Encoded with SpawnDev.Swarm.Canonical.CanonicalWriter / Reader. Register handlers on both sides
   BEFORE session.Start(). A peer refuses a Backend mismatch (never runs a slice on another backend). Peer drop: session.Closed fails the
   pending requests. Max message 64 MiB (ask Seven for a connector property if a slice needs more). Known copy: in the browser the payload
   reaches .NET as byte[] once (RTC delivers it there), so receive is byte[] -> GPU upload -> FromDevice; a JS-backed payload would be an
   RTC / Swarm change (Seven offered).
   Parts: (a) `src/SpawnGen.Hive` (new): `SliceWire` (encode / decode), `SlicePeer` (registers 0x200 / 0x202 on a session, runs the slice
   with OutputNodeIds + ProvidedOutputs on its PromptExecutor, answers 0x201 / 0x203, cancels by RequestId), `SliceClient` (registers
   0x201 / 0x203, RunAsync(slice, backend, outputs, provided, ct) -> the outputs, Cancel on ct, fails on Closed). Tensors: LATENT, IMAGE,
   MASK and scalars; anything else refused by name. (b) Gate on this PC: two REAL sessions in one process (two RTC peer connections,
   swarm-ctl + swarm-bulk, the real handshake, as Swarm's own SessionTests build them), an Anima KSampler slice sent to the peer side,
   its LATENT back byte-identical to the local run, spliced into the whole graph (picture bit-identical); red-checked; plus Backend-mismatch,
   cancel and peer-drop tests. (c) Gate across devices: two machines through a tracker (SwarmConnector). (d) Then the executor places a
   slice on a peer (parallel remote slices), VAE / text-encoder slices, progress / previews / cancel across the wire.
   **(a) + (b) DONE 2026-11-30 (Swarm 0.2.3, SwarmLink):** SpawnGen.Hive (SliceWire, SlicePeer, SliceClient, SliceBackend.Of =
   "AcceleratorType/Name"). Over two REAL sessions in one process: a CPU slice with a provided tensor spliced back bit for bit; a backend
   mismatch refused (code "backend"); a cancel stops the peer's run and frees it for the next slice; the peer's connection closed fails the
   pending slice (code "closed"). THE GATE (RX 590, OpenCL/Ellesmere): an Anima KSampler slice (6 nodes) to a peer with its own runtime,
   round trip 23.6 s, LATENT 0 values differ from the local slice, spliced picture 0 of 196,608 differ. Red check: one received value
   corrupted -> LATENT 1, picture 195,316 differ.
   **Executor bug found by that red check, fixed:** a node's cache signature came from the graph alone, so on a WARM executor a node
   downstream of a provided output was served from the cache entry of its plain run (the spliced run executed nothing and returned the old
   picture). A provided node now gets a unique signature in its run (like an always-run node): PromptSlicerTests.A_provided_output_on_a_warm_
   executor_is_used_not_the_cache, red-checked.
   **(c) DONE 2026-11-30: two machines.** TwoMachineTests (b5eb4d8): requester on NV1080 (keeps the root key, signs the registry enrolling
   both devices), peer on YODA (Tuvok, a fresh clone: "YODA: 1 session(s), 1 slice(s) answered", Passed), meeting through SwarmConnector on a
   self-hosted SpawnDev.RTC.ServerApp 2.5.2 tracker on NV1080 (ws://192.168.1.158:5590/announce; TJ allowed dotnet.exe on Private networks),
   enrolment bytes swapped through D:\users\tj\Projects\_DevComms\hive-m4. CPU slice (invert + sharpen, a provided tensor in): round trip
   850 ms, 0 of 18,432 values differ across the machines, spliced picture identical. Byte-identical GPU across machines needs a second
   machine on the same backend (none yet). Next: (d) the executor places a slice on a peer (parallel remote slices), VAE / text-encoder
   slices, progress / previews / cancel.
   **(d) the plan (2026-11-30):** the Engine gets a transport-free seam, `IRemoteSliceRunner` (RunAsync(slice graph, output node ids,
   provided, ct) -> NodeOutputs per node) and `ExecutionOptions.Remote` (node id -> runner). At prompt start the executor cuts each remote
   node's slice (PromptSlicer.Upstream), starts ALL remote slices at once (parallel across peers), and runs the local graph as before;
   a remote node's value is its slice's result, awaited when something needs it (so local work overlaps the remote work). Remote outputs
   are seeded like provided ones (unique signatures, not cached under graph signatures). Cancelling the prompt cancels every slice; a slice
   error fails the prompt with the peer's message and node id. SpawnGen.Hive adapts SliceClient to IRemoteSliceRunner (backend fixed per
   runner). Placement stays explicit (the caller marks nodes) until Seven's M2 router gives Place(ModelRefs, constraints). Gates: CPU, two
   branches on two peers in parallel (real sessions) spliced = plain run bit for bit, overlap measured; GPU, an Anima graph whose sampler
   runs on a peer while the requester encodes / decodes.
   **(d) DONE 2026-11-30 (placement explicit):** ExecutionOptions.Remote (node id -> IRemoteSliceRunner) and ExecutionResult.Remote;
   SpawnGen.Hive.SwarmSliceRunner adapts a session. Slices start together at prompt start (red check: one at a time times out), a remote
   node's value is awaited when needed, remote ids get unique signatures, a failed slice fails the prompt at its node and cancels the
   others, cancelling the prompt cancels its slices, slices nothing needed are stopped at the end. Over real Swarm sessions: two branches on
   two peers joined = the plain run bit for bit. GPU (RX 590): the Anima sampler marked remote, the executor sends it itself and decodes
   here: picture 0 of 196,608 differ. Left: automatic placement via Seven's M2 router (Place(ModelRefs, constraints)), conditioning on the
   wire (text-encoder slices), progress / previews across the wire.
   **(e) automatic placement, the plan (2026-11-30; Seven: SpawnDev.Hive master 5959efc has it, M2 in-process gate green desktop + Chrome).**
   Waits for SpawnDev.Hive 0.1.0 on nuget.org (asked; not a local feed: CI builds the site, S: is not on NV1080). A slice's model set is a
   HiveSkill(key = hash of the sorted content ids, models = (content id, bytes), HiveFitMode.Turns, RequiredBackend = SliceBackend.Of);
   `node.PickAsync(skill, expectedSeconds, requestId, exclude)` -> route.Session (null = run locally). Peer side: SpawnGenSkillHost :
   IHiveSkillHost (GetStateAsync: Backend, BudgetBytes = accelerator memory, Resident = the runtime's loaded models by content id with
   leases while a slice runs, Cached = models-folder / hosted-cache content ids, QueueDepth and seconds per skill from SlicePeer;
   LoadAsync -> Ready for Turns (the executor loads in turns); UnloadAsync drops idle; Changed on load / evict / slice done); per member
   `new HiveNode(coordinator, deviceKey.PublicKey, host)`, node.Attach(session) before Start. Requester: HivePlacement builds each remote
   candidate's skill from its slice's loader content ids (ModelIdentity.ForSharingAsync), picks, fills ExecutionOptions.Remote. A refusal
   -> node.ReportStale(peer, skill); only a dropped session goes in exclude; a slice whose models are still loading on the peer WAITS.
   Which nodes are candidates (every sampler? only when a peer is idle?) is a product choice for TJ once it runs.
   **(e) DONE in process 2026-11-30 (SpawnDev.Hive 0.1.0, Swarm 0.2.4):** SpawnGenSkillHost (backend, budget, resident by content id from
   load directives, cached content ids, the SlicePeer's queue; Turns loads answer Ready; QueueChanged re-advertises), SliceSkills.Of (key =
   hash of the sorted content ids), HiveSliceRunner (PickAsync per run; refusal "backend" / "unsupported" -> ReportStale; "closed" ->
   exclude; null session -> a second LOCAL executor, since the prompt's own is busy). Test: three members, every pair over real sessions,
   coordinator + HiveNode + SlicePeer + SliceClient each: the slice went to the peer holding both its models; that peer dropped and the next
   request went to the other; the plain bytes both times (4 green runs; red check: a wrong advertised backend leaves no peer). Left: the
   real content ids and sizes of a graph's loaders (ModelIdentity + file sizes) feeding SliceSkills.Of, measured seconds per skill, the
   candidate policy, and the same across machines. (Hive 0.1.1: the requester joins host-less, df759b9.)
   **(f) The offload policy (2026-11-30; an engineering decision for the crew, TJ: "offloading's purpose is performance and capability":
   proposal _DevComms/spawngen/offload-policy-proposal.md, Data's review offload-policy-review-data.md, Tuvok's ML figures; Seven's answer
   on the transfer term pending).** Rules:
   1. Cut slices on LATENT edges; keep a chain whole (no ping-pong of loads and transfers).
   2. Every capable device competes, the requester included (it gets a host when it has a GPU); host-less only for devices that cannot run
      models. In the browser the host is the WORKER, never a tab (one model set, one GPU queue per device).
   3. Remote when remote ETC + transfer + p(drop) x (detection ~4..7 s + reload + rerun) < local ETC. ETC = the peer's TOTAL queue x its
      measured seconds (capacity is per peer: the executor is serial) + load cost. Transfer = bytes / per-link speed measured from real slice
      transfers, both directions, plus first-byte latency (it dominates for a LATENT).
   4. Turns hosts advertise three model states: resident and staying, loaded last turn (will be swapped), cached on disk; load cost is charged
      unless the same skill ran last on that peer (else the planner stacks hot skills on one Turns peer and it thrashes).
   5. Seconds per skill exclude the first run after a load or on a new backend (kernel compile / WebGPU pipeline creation); a one-time
      compile cost is added to a peer's first slice of a skill.
   6. Fit = max over the slice's models of (device bytes + measured peak working set at this resolution and batch), against the DEVICE's
      budget (one card running SpawnDev.AI and SpawnGen hosts has one budget; Data raises it with Seven).
   7. Capability first: a slice that does not fit here goes to the fastest peer that fits, whatever the time estimate.
   8. Independent branches (batch items, samplers, seed sweeps, template branches) are placed separately; models shared by content id
      pull work to the peer holding them.
   9. Slice-time loads use ML 5.8.47 AcquireAsync(mayDrop): a slice load drops only what the planner allowed.
   10. Byte-identical mode: RequiredBackend = mine. Interactive: any backend, mine preferred; the result says where it was rendered, and an
       interactive result never seeds a byte-identical cache entry.
   11. Candidates: nodes whose slice holds a model loader, except gated / licensed models the peer may not fetch; small CPU nodes stay local.
   Library work: ML 5.8.48 (Tuvok): ModelStats (DeviceBytes, Last / BestLoadSeconds per load kind cache / download, Loads, Resident,
   FirstRunSeconds, PeakRunBytes if cheap), Known, Loaded, Seed for restarts. SpawnGen: the host advertises those, SlicePeer times slices
   (excluding first runs) and transfers per link.
   Seven (2026-11-30): transfer cost goes in Hive's ROUTER (only the requester knows its links; the shared planner cannot):
   PickAsync(..., transferBytes) scores each placed peer as queue ETC + transferBytes / measured per-session throughput (EWMA of this node's
   sends), self at 0, so rule 3 is one call. Until it lands SpawnGen folds transfer into its own decision; keep a bytes estimate per slice
   (cut tensors in + out) to pass straight through. Per-device budgets (finding F) and the Turns swap penalty (finding G) go in Hive; until
   then no gate runs a SpawnGen host and a SpawnDev.AI host on one device, and the host advertises only what the runtime keeps across the
   next slice. Rule 11 also excludes slices whose cut tensors cost more than their compute saves (rule 3 covers it once transfer scores).
   **Measuring, done 2026-11-30:** slice wire v2 (SliceRequest.SkillKey, SliceResult.RunSeconds = the peer's time from receipt to answer);
   SlicePeer.MeasuredSeconds per skill = the executor's time, each skill's FIRST run left out (red-checked); SliceClient.BytesPerSecond /
   TransferSeconds(bytes) per session from real slices (round trip minus the peer's time), LastRequestBytes / LastResultBytes; the host
   advertises the measured seconds. **Forward compatibility, next (Seven / Data, 2026-11-30):** today every Swarm wire, this one included,
   closes the session on a version change (End() rejects trailing bytes, the tag is exact, an unregistered type closes). Swarm 0.2.5 brings
   CanonicalWriter.Extensions / CanonicalReader.Extensions (a bounded (tag, bytes) list as each message's last field, unknown tags skipped)
   and SwarmSession.ReserveRange(first, last) (unregistered types in the range dropped and counted). Adopt both in the same whole-hive
   upgrade as Hive 0.2.0: Extensions() last in 0x200..0x203, ReserveRange(0x200, 0x2FF), and a test that an unknown extension and an
   unknown 0x2xx type leave the session up.
   **Forward compatibility DONE 2026-11-30 (the whole-hive upgrade: Swarm 0.2.5 + Hive 0.2.0, wire version 2, the last break):** the slice
   tags are fixed ("spawngen.slice.request" / result / cancel / error) and every message ends with Extensions(); the skill key (extension 1)
   and the peer's seconds (extension 2) travel as extensions; tensors are read with BytesSlice (one copy, into the tensor); SlicePeer and
   SliceClient ReserveRange(0x200, 0x2FF). Tests: every message decodes with unknown extensions; an unknown 0x2FE over a real session is
   dropped (IgnoredMessages 1) and the next slice runs. Both red-checked. Every SpawnGen hive member must be on this build at once.
   **Rule 3 live, 2026-11-30 (Hive 0.2.2 / 0.2.3, Swarm 0.2.6):** HiveSliceRunner passes PickAsync a transferBytes estimate (slice JSON +
   provided tensors + the last result's size) and reports each slice's bytes and wire time (node.ReportTransfer, the router's per-link
   EWMA); SpawnGenSkillHost.CanServeLocally = backend matches and every model is on this disk and fits the budget, so the requester is a
   zero-transfer candidate whatever the planner placed. A 32 MB / 0.1 s slice stays local 3 / 3 (before CanServeLocally it depended on
   placement: local 1 of 3); the rule has a deterministic unit test (red-checked). **Desktop transfer was ~0.1 MB/s:** SIPSorcery's SCTP
   sender bursts 4 chunks per 50 ms by default (Seven found it); RTCPeerConnectionConfig { X_SctpMaxBurst = 256,
   X_SctpBurstPeriodMilliseconds = 2 } measured 10.5 MB/s (sender side only; browsers unaffected). SpawnGen's connectors and links use it;
   the same 32 MB send went from ~6 min to 9 s. Congestion control in the SIPSorcery fork (RTC, Seven) is the real fix.
   CAVEAT (Seven): 256 / 2 makes the sender ignore its congestion window (broken in the fork: it never grows), so it is for LAN and in-process
   hives ONLY; over the public internet it can flood a slow path. Any internet-facing SpawnGen hive keeps the defaults until RTC's fix (PLAN-Swarm
   open item 2b) ships at the tuned speed.
   **SUPERSEDED 2026-11-30 (Swarm 0.2.7 / RTC 2.5.3 / SIPSorcery 10.0.14):** the real cause was the fork's DTLS receive polling with
   Thread.Sleep(25) whenever its queue was empty (Seven); fixed, the DEFAULT settings reach 6.6 MB/s (Seven) and 8.8 MB/s measured here on
   SpawnGen's session test, internet-safe. The 256 / 2 tuning is removed from SpawnGen; nothing sets X_SctpMaxBurst any more.
   **Real model sets, 2026-11-30:** ModelIdentity.ModelsAsync(slice, source) = ("sha256:...", bytes) for every model file the slice's nodes
   name, each once, or null when any content id or size is unknown (that slice is not placed); DesktopModelSource and StreamingModelSource
   forward IModelSource.GetSizeAsync (a models-folder file's length; hosted: the library's cached copy or the host). SliceSkills.Of(those,
   backend) is a real skill. Next: the host's Resident from ML 5.8.48's ModelStats (needs residency key -> files -> content ids: record the
   files each load opens), then a GPU gate where the hive places a real Anima sampler slice by its actual weights.
   **Measured resident models DONE 2026-11-30 (ML 5.8.48):** recording the files each load opens was dropped (lazy models load outside the
   acquire). Instead: MlRuntime.EndPromptAsync returns the keys the prompt leased; SlicePeer (given the runtime) ends each slice's leases and
   raises SliceRan(skill, keys); SpawnGenSkillHost (given the runtime) remembers the skill a load directive named and the keys its last slice
   leased, and advertises the skill's models as resident only while ALL those keys are still kept, at the runtime's measured bytes (split
   across the skill's models by file size), with the latest use and the leases held; nothing is claimed for a placed skill that has not run.
   GPU gate (RX 590): an Anima sampler slice, skill from its real weights: nothing claimed before, exactly its 2 models after, measured 4.22 GB
   in total; red-checked. Open: the runtime reads the kept Qwen3 encoder's key at 0.00 GB (asked Tuvok: overlap with the DiT's measurement,
   or a lazy-load gap?) ANSWERED: the reading is right. Anima's text encoder loads its weights per encode and frees them after, so between
   prompts its key holds 40 bytes. The split by file size was the bug (it claimed the encoder at 0.93 GB). Now each model gets its OWN keys'
   bytes: ModelIdentity.ModelFilesAsync gives the slice's files (repo, file, content id, bytes), SliceRan carries them, and the host matches
   the runtime's keys to files by their "{repo}/{file}" suffix (SpawnGen's keys name the file they load); a model is resident only when its
   keys are kept, MEASURED (Residency.Known > 0; -1 = never measured) and hold at least a quarter of its file's size. Gate: only the DiT,
   at its measured 4,215,009,564 bytes; the encoder is cached (red: without the quarter rule it was claimed).
   **CONDITIONING on the wire, 2026-11-30:** SliceWire carries every data field of every entry (context rows, strength, area, mask, timestep
   range, pooled, SDXL size, concat latent / mask, guidance, reference latents + method, lyrics, audio codes, T5 ids, frame rate, keyframe
   boxes); a ControlNet use (patch delegates) and LTX guide attention are refused by name; a test pins CondEntry's property list so a new
   field cannot travel unhandled. SliceWire.ToHostAsync brings nested tensors to the host. PromptSlicer.Runs(graph, outputs, provided) =
   what really runs, for the skill. GPU gate: the requester encodes the prompts and sends only the sampler with both conditionings (194 KB):
   the skill is the DiT alone, the peer leases only the DiT, the picture is identical (red: T5 ids dropped -> refused). Next: the executor
   itself sending remote nodes with locally computed inputs (encode here, sample there), so ExecutionOptions.Remote can cut at the encoders.
   PLAN (2026-11-30): ExecutionOptions.RemoteComputeHere (remote node id -> node ids computed HERE and provided to its slice). At prompt start a
   remote node with no such list starts at once (as now); one with a list has those nodes evaluated here first, then its slice starts with
   their values provided, before the rest of the prompt runs. HiveSliceRunner's transfer estimate counts provided CONDITIONINGs too. Tests:
   CPU (the provided node runs here, the slice gets it, plain bytes) and GPU (Anima: encode here, sample on the peer, identical picture,
   the peer leases only the DiT).
   **DONE 2026-11-30:** ExecutionOptions.RemoteComputeHere works (CPU test red-checked: without it the slice gets nothing provided); HiveSliceRunner
   counts provided CONDITIONINGs in its transfer estimate. GPU: the executor encodes the prompts here and the peer samples, leasing only the
   DiT; picture identical. Found on the way: the peer leased NOTHING on its second slice, because its executor served the loader's cached
   MODEL handle (no lease, so unmeasured and unreported); SlicePeer now sets executor.ReacquireModels as the engine hosts do. SliceRan fires
   for every slice (skill key null outside a hive).
   **Progress and previews across the wire, the plan (2026-11-30):** wire 0x204 SliceProgress {RequestId, NodeId, Value, Max, Message?} on
   Control and 0x205 SlicePreview {RequestId, NodeId, PNG} on Bulk (fixed tags + extensions). The peer runs each slice with an observer that
   sends them; SliceClient routes them by request id to the caller's observer. IRemoteSliceRunner.RunAsync takes the prompt's observer; the
   executor queues a remote slice's events and replays them on its own flow (OnNodeExecuting, then OnNodeProgress / OnNodePreview in order)
   while it awaits that node, so observers (the UI) are never called from Swarm's threads. Tests: a CPU node reporting steps, over real
   sessions, arrives in order on the requester's observer; red-checked.
   **DONE 2026-11-30:** as planned. Each channel is ordered, the two are not ordered against each other: a preview (bulk) can arrive between two
   progress steps (control); that is by design (a big picture must not hold up a cancel). Test over real sessions: executing first, the three
   steps in order, the preview, all before the next node runs (3 green runs; red: without the relay the observer gets nothing).
   **M4 for SpawnGen: DONE (recorded in PLAN-Hive 449f83b).** **Next: apps joining a hive** (Seven's PLAN-Hive "Apps joining a hive"):
   pairing protocol is Swarm's (PairingHost.CreateInvite / AcceptAsync, PairingGuest.JoinAsync; each app builds its QR / 6-digit UI; the
   invite's signaling gap is Seven's to fix first); the SpawnGen desktop app is the owner device (root key, pairs the others); Swarm persists
   nothing (the app keeps its device key, the pinned root / HiveId and the registry bytes). Browser: workers cannot hold WebRTC (Chrome 158),
   so one tab elected by Web Locks is the member; for SpawnGen (engine in the page) that tab is also the compute host, other tabs run locally
   and reach the hive through it. Step 1 (now): SpawnGen.Server as a headless hive member (SlicePeer + SpawnGenSkillHost + HiveNode), from a
   folder with its device key, the pinned root / HiveId, the registry bytes and the tracker URL; enrolment by exchanging registry bytes until
   pairing ships.
   Step 1a DONE 2026-11-30: PromptQueue.RunAsync(graph, options, observer, ct) runs a slice IN TURN with the queue's prompts, through the same
   BeforeRun / AfterRun hooks (the engine's leases begin and end as for any prompt), and returns the ExecutionResult with the model keys the
   run used (RunModels, read after AfterRun); no websocket events, no history. SlicePeer takes such a run function (the server wires it to its
   queue; tests keep a plain executor). Next 1b: ServerOptions.HiveFolder: device key (Swarm 0.2.8 FromPrivateKeyAsync, file readable by the
   user only), pinned root / HiveId, registry bytes, tracker URL; SwarmCoordinator (6 s lease) + HiveNode + SpawnGenSkillHost + SlicePeer on
   the queue + SliceClient per session; cached content ids from the models folder's id record, the rest hashed in the background.
   Step 1b part one DONE 2026-11-30 (Swarm 0.2.8): HiveIdentity (device.key PKCS#8, readable by this user only (Windows ACL / POSIX 600),
   device.pub, root.pub, hive.id, registry.bin, tracker.txt; the key is created once and restored, so a restart keeps the device), HiveOwner
   (root.key; EnrollAsync signs a registry and writes each member folder), HiveMember (SwarmConnector + SwarmCoordinator 6 s lease + HiveNode +
   SlicePeer + a SliceClient per session). Test: a real tracker in the test process (SpawnDev.RTC.Server UseRtcSignaling on a localhost
   port), owner enrols A and B, B serves A, B restarts from its folder and serves again (9 s); red: a new key each load -> never meet.
   Next, part two: SpawnGen.Server's ServerOptions.HiveFolder starting a HiveMember on its queue (SlicePeer(queue.RunAsync), RunModels from
   EndPromptAsync's keys), the models folder's content ids as Cached, and a tool for the owner (enrol a device.pub).
   **Part two DONE 2026-11-30:** `--SpawnGen:HiveFolder=<dir>` starts HiveService: the server joins from its folder and runs other members'
   slices through its PromptQueue (direct runs: in turn, leases as for any prompt, no UI history); it advertises its backend, budget (model
   memory setting, else the accelerator's memory), measured resident models, and the models folder's recorded content ids (the rest hashed in
   the background). Not enrolled: logs the device key and runs as usual. Owner tool: `SpawnGen.Server hive enroll --owner <dir> --tracker
   <ws url> --out <dir> <label>=<device.pub hex> ...`. Tests: a real tracker in the test process; the server serves a requester's slice
   through its queue (8 s); an unenrolled folder gets device.pub and the server runs; red: no hosted service -> both fail.
   Next: pairing (Swarm 0.2.9 shipped it: PairingHost.ListenAsync / PairingGuest.JoinViaTrackerAsync, the tracker URL in the QR), then the
   Studio's leader tab as a member.
   **Pairing DONE 2026-11-30 (Swarm 0.2.9):** HivePairing.HostAsync (the owner folder's root + latest registry, an invite carrying the tracker,
   listening before it is shown, the owner confirms the 6-digit code; the owner folder keeps the new registry) and HivePairing.JoinAsync (the
   new device's folder gets the pinned root, hive id, registry and tracker). Commands: `SpawnGen.Server hive init --owner <dir> --tracker
   <ws url> --folder <dir>` (a hive with this device as its first member), `hive pair --owner <dir>` (prints the invite; asks the code),
   `hive join --folder <dir> --label <name> <invite hex>` (on the new device), `hive enroll` (direct, without pairing). Test: pairing through
   an in-process tracker, codes compared, and the paired device serves a member enrolled BEFORE it (the registry spreads between members);
   red: the joined registry not kept -> "not enrolled". Next: the Studio's leader tab (pairing UI with a QR, membership in the tab).
   **Studio phase 1, the plan (2026-11-30):** (a) the leader: Web Locks ("spawngen-hive") elects one tab per origin; it holds the
   SwarmConnector (wss tracker), coordinator, HiveNode and the slice peer on the BrowserEngine's queue (PromptQueue.RunAsync, as the server);
   other tabs run locally and send hive work through the leader (BroadcastChannel; host-less requesters), and say so. (b) Persistence in
   IndexedDB: the device key (until PLAN-Swarm 2c's protected store: asking Data whether a non-extractable WebCrypto key in IndexedDB is the
   intended interim), the pinned root, hive id, registry bytes and tracker. (c) UI: a Hive panel: status (members, what runs where), "join a
   hive" (scan / paste an invite, show the 6-digit code), and on the desktop app (the owner) "add a device" (QR of the invite, confirm the code).
   (d) Gate: the Studio in Chrome joins a hive by pairing with SpawnGen.Server as owner, and a prompt's sampler runs on the server.
   Key storage DECIDED (Data, 2026-11-30): a NON-extractable WebCrypto key pair kept in IndexedDB by structured clone (never exported: raw
   bytes would be readable by any script on the origin). Waits on two library pieces, not hand-rolled here: SwarmKey.FromKey(crypto,
   PortableEd25519Key) (Seven) and SpawnJS.Cryptography Save / Load / DeleteEd25519KeyAsync (Data, after his ILGPU 5.4.61 release). Meanwhile:
   (a) the Web Locks leader election and (c) the Hive panel.
   (a) DONE 2026-11-30: SpawnGen.Studio.Run.HiveLeadership (every tab requests the Web Lock "spawngen-hive"; the holder keeps it until it
   closes) and a Hive toolbar panel showing this tab's role. drive-hive-leader.js (local publish): one leader of two tabs, the panel says
   which, closing the leader hands over; red: without the lock both tabs lead. Membership itself waits on the key pieces above.
   Owner pairing over HTTP DONE 2026-11-30 (for the Studio's "Add a device" on the desktop app): `--SpawnGen:HiveOwnerFolder=<dir>`;
   POST /hive/pair (invite id + hex), GET /hive/pair/{id} (waiting / confirm with the device's code and label / paired / failed),
   POST /hive/pair/{id}/confirm?match=; on success the owner folder keeps the new registry and the server's running membership takes it
   (HiveMember.AcceptRegistryAsync, also written to its folder). Tests: the owner server pairs a device and then serves its slice; an owner
   who refuses the code enrols nothing (red: the answer ignored -> fails). Next: the Hive panel's buttons on these endpoints (Add a device:
   the invite as text and QR; confirm the code) and, once the key store lands, Join in the browser.
   **The Hive panel's owner flow DONE 2026-11-30:** GET /hive/status (owner / member / sessions); the panel shows the server's role and, on the
   owner, "Add a device" (the invite as text to copy; a QR code is still to come), then the joining device's code with Yes / No, then the
   result. drive-hive-owner.js: a real tracker, `hive init`, SpawnGen.Server as owner and member serving the Studio, Chrome adds a device
   that joins with `hive join`; the panel shows the device's own code, Yes pairs it (6 / 6; red: Yes wired to false -> Declined).
   **A browser joins the hive and serves slices DONE 2026-11-30:** HiveMembership (a membership without files) and HivePairing.JoinAsync with
   a key already held; BrowserHive (the leader tab): a non-extractable WebCrypto device key, pairing, then a HiveMember whose SlicePeer runs
   slices through BrowserEngine's PromptQueue (RunModels from EndPromptAsync). The Hive panel's Join (paste the invite, see the code).
   `SpawnGen.Server hive probe --folder --backend` sends a small slice needing a backend and prints who served it. drive-hive-browser.js:
   owner server + a plain server for a second origin; Chrome joins with the owner's invite, its member runs on WebGPU/amd gcn-4, a CLI
   device's slice needing that backend is served by the browser, bytes match (7 / 7; red: no slice peer -> not served).
   Not yet: the membership lasts until reload (waits on SwarmKey.FromKeyAsync release + SpawnJS.Cryptography key store: IndexedDB);
   non-leader tabs via BroadcastChannel; the browser as a CLIENT (its own sampler offloaded to the desktop: the BrowserEngine executor's
   Remote runner, the final gate); a QR code for the invite (Tuvok: fits SpawnDev.Codecs long term, Geordi's repo; the text invite meanwhile).
   **The offload planner DONE 2026-11-30 (HiveOffload, SpawnGen.Hive):** before each QUEUED prompt (PromptQueue.PlanRemote; direct runs, i.e.
   slices served for others, are never sent on) the candidates are samplers (MODEL in, LATENT out) that feed no other sampler (rule 1: a
   hi-res chain goes whole, the cut is on a LATENT edge; rule 8: independent samplers separately; rule 11). Each one's skill is its slice's
   real files by content id (unknown file: not placed); the router picks BEFORE the prompt starts (rule 3, this device included: when it
   picks this device the node stays an ordinary local node with its usual caching), else the node is marked remote with a HiveSliceRunner
   holding that pick (failover as before). Any backend (interactive, rule 10: SliceSkills.Of(models, null); a peer accepts backend "").
   Wired in both apps: SpawnGen.Server's member (HiveService) and the browser's (BrowserHive) plan their own prompts. Tests: candidates
   (red-checked); GPU gate (RX 590): the planner sends the real Anima sampler to the peer holding its weights, picture bit-identical, the
   requester ran neither the sampler nor the DiT (red-checked).
   **The final gate (drive-hive-offload.js) is BLOCKED on ML (Tuvok, after his 5.8.49 gate):** in the browser a content id exists only for a
   cached file or a MIRRORED repo's manifest; Anima / SD-Turbo / SD 1.5 / FLUX.2 Klein are not mirrored, so the planner cannot name the
   sampler and correctly keeps it local. Fix (Tuvok): GetContentIdAsync for an uncached file falls back to Hugging Face's tree lfs.sha256 at
   the revision the downloader would fetch. Then rerun the drive (6 / 8 today: pairing, join and WebGPU member pass). Also asked Tuvok to
   mirror those repos (delivery).
   CORRECTION (same day): the shipped examples load none of those repos. Their samplers use ONNX checkpoint folders (sd_turbo ->
   schmuell/sd-turbo-ort-web, mirrored; sd_v1-5 -> a420/stable-diffusion-v1-5_onnx, which Tuvok has now mirrored with its manifest). Two
   SpawnGen gaps were the real block, both FIXED: ModelIdentity named a checkpoint folder as "" (so no SD sampler could ever be placed);
   it is now the files the load opens (OnnxCheckpointModels.Files: text encoder, UNet + external data, VAE decoder; a single-file
   checkpoint is its file). DesktopModelSource.KnownContentIdsAsync now also advertises the recorded ids of its hub downloads. Both
   red-checked. Next: rerun drive-hive-offload.js on the SD-Turbo example once the desktop holds that checkpoint (after the hive637 live check).
   **THE FINAL GATE PASSED 2026-11-30 (drive-hive-offload.js, 9 / 9):** Chrome pairs with the desktop app (owner), joins, and runs the
   shipped SD-Turbo example on "This browser": the planner sends the decode, with its sampler and checkpoint loader, to the desktop (rule 1
   extension: a sampler's single consumer that adds no model goes with it, so the browser does not load the checkpoint just to decode);
   the run finishes in 28 s and the browser makes only 1-byte size probes for the weights. Red: without the browser's planner it runs in
   the browser and downloads the weights (125 s). The desktop downloaded the checkpoint on first use into its hub and advertises it.
   Also found by the hive637 live check: the Studio passed 95 MB, Pages ships the AOT runtime as .gz only and the Space publish deleted it;
   fixed in tools/hf-space/publish.sh (4bbdac2), Space rerun 5 / 5.
   Remaining for "apps joining a hive": the browser key store (SpawnJS.Cryptography 2.2.0 is out; Swarm 0.2.10 brings SwarmKey save /
   load: use that), non-leader tabs via BroadcastChannel, an invite QR code, ML 5.8.50 (HF content ids) when on nuget.org.
   **Non-leader tabs: DECIDED 2026-11-30 (Lore with Data): they run their prompts locally; no BroadcastChannel relay.** A relay would copy
   every tensor across tabs both ways (structured clone: the host copies AGENTS rule 4 wants gone), add a second path for prompts and
   results, and lose work when the leader closes mid-slice. The membership, keys and hive data path stay in one tab; the panel already says
   so in the other tabs. Once the key store lands (Swarm 0.2.10): a "move it here" action in a non-leader tab asks the leader (over a
   BroadcastChannel message, no data) to release the Web Lock, so the user picks the hive tab without closing one; the new leader loads the
   same stored key. Revisit a relay only if someone really works in two tabs (by then a worker-hosted RTC path may exist).
   **The browser membership is kept DONE 2026-11-30 (Swarm 0.2.10):** the device key is SwarmKey.LoadOrCreateAsync(crypto, "spawngen-device"),
   a NON-extractable WebCrypto key in IndexedDB (SpawnJS.Cryptography 2.2.0), never exported; the rest of the membership is public and
   signed (root, hive id, registry, tracker) in localStorage, and a newer registry is kept as it is accepted. Whichever tab leads resumes it at
   once. "Make this the hive tab" (HiveLeadership.AskToLead: a "take" word on the BroadcastChannel; the leader stops its member, releases the
   Web Lock and queues again). "Leave the hive" stops and forgets the membership (the key stays: joining again is the same device). The
   desktop keeps its key in the hive folder (device.key, user-only ACL) as before. drive-hive-persist.js 10 / 10: reload -> the same device
   resumes and the owner meets it; a second tab takes over, the same device, the first stops; Leave is forgotten after a reload. Red:
   resume disabled -> fails; the take message ignored -> fails.
   NOTE (Seven): localStorage is not readable from Workers; if the engine moves into a worker, keep the membership parts in IndexedDB beside
   the key.
   **ML 5.8.50 (2026-11-30):** GetContentIdAsync falls back to Hugging Face's lfs.sha256 for an uncached file of an unmirrored repo, so a
   browser names weights it does not hold. drive-hive-offload.js ANIMA=1 (9 / 9): Anima (not on the mirror) offloads its sampler to the
   desktop; the browser never downloads the DiT or the text encoder (the decode's VAE is its own loader and runs in the browser).
   SD-Turbo mode 9 / 9 and both Anima GPU gates bit-identical on 5.8.50 / ILGPU 5.4.62.
   **On SpawnDev.Hive's membership pieces, 2026-12-01 (Hive 0.2.10, Swarm 0.2.11):** Seven lifted HiveMembership, HiveMember and the tab
   leadership into SpawnDev.Hive.Membership; SpawnGen now uses them. HiveSliceMember (SpawnGen.Hive) is the library member plus SpawnGen's
   slices (the SlicePeer and a SliceClient per session, in OnSession) and the folder overload; HiveTabLeadership("spawngen-hive") replaces
   the Studio's own. New from the library: a newer registry learned from other members is kept too (before, only ones handed in), checked
   in HiveMemberTests (red: KeepRegistry unwired). The swap found a Hive 0.2.6 regression (bisected: 0.2.5 passes, 0.2.6-0.2.9 fail the two
   server hive tests): a host that never lists a model as resident (SpawnGen's measured residency skips a 1000-byte test model) was re-Loaded
   every plan, and 0.2.6 withheld it from routing; Seven fixed it in 0.2.10 (a Ready-acked Load counts as assigned). All six hive drives
   pass on the swap. Open (Seven): a host serving a model it does not advertise leaves the planner blind to its memory; real models are
   measured, so only toy models are affected.
   **NEXT, agreed with TJ 2026-12-01: a hive made of browsers only (no desktop app needed).** TJ: the Hive panel could only join a hive the
   desktop app owns, useless unless someone installs it. The tracker question is settled: hub.spawndev.com:44365 (TJ's model hub, also a
   WebTorrent signal server, running for months) answers /announce; drive-hive-offload.js with TRACKER_URL=wss://hub.spawndev.com:44365/announce
   passes 8 / 8 (pairing, browser join, the SD-Turbo sampler offloaded to the desktop, 39 s). Steps:
   1. Default tracker wss://hub.spawndev.com:44365/announce: the Studio and `hive init` use it unless told otherwise.
   2. "Create a hive" in the Studio: the browser becomes the owner (root key kept like the device key, in IndexedDB, never exported; the
      registry signed in the browser), and is its first member.
   3. "Add a device" in the Studio (pairing host in the browser), so a browser can pair another browser or the desktop app.
   4. Owner recovery: losing the owner browser's data must not orphan the hive (a second owner device, or a recovery file; decide with Data).
   5. Across networks: the tracker only introduces devices; the sessions are direct WebRTC, so devices behind different routers need STUN
      (and some need TURN). Check SpawnGen's RtcConfig and test across networks; until then cross-network hives are unverified.
   Step 1 + STUN DONE 2026-12-01: SpawnGen.Hive.HiveDefaults (tracker wss://hub.spawndev.com:44365/announce, STUN stun:hub.spawndev.com:3478:
   the hub answers a binding request); every session (HiveSliceMember's RtcConfig) and both sides of pairing use it; `hive init` defaults
   to the hub. Suite green; offload 8 / 8 and persist 10 / 10 through the hub. TURN: SpawnWear (same hub) designed tracker-gated ephemeral
   credentials (EphemeralTurnCredentials with the hub's shared secret, minted per session); the minting flow is open for both apps, decide
   it once with Tuvok / SpawnWear. SpawnWear also lists Google STUN as a fallback; SpawnGen does not (no third party sees users' addresses).
   Cross-network still to be shown on two networks.
   **Steps 2 + 3 DONE 2026-12-01: a hive made of browsers.** HiveCreation.CreateAsync (root key, device key, label, tracker -> hive id, first
   registry, membership) and HivePairing.HostAsync with the owner's state in memory (the folder version wraps it). BrowserHive: "Create a
   hive" (the owner key SwarmKey.LoadOrCreateAsync("spawngen-hive-owner"), non-extractable in IndexedDB; the owner's hive id, registry and
   tracker in localStorage) and "Add a device" (the pairing host runs in the browser; a new registry is kept and handed to its own member).
   The panel offers Create a hive and Join to a browser in no hive; the owner sees Add a device instead of Leave (leaving would orphan the
   hive). ?hivetracker= overrides the hub (self-hosting, tests). drive-hive-browser-owner.js 7 / 7 (also through the hub): two browser
   profiles and the desktop app in a browser-owned hive, the desktop's WebGPU slice served by a browser. Red: owner state not kept.
   Still open: step 4 (owner recovery) and TURN credentials (the hub enforces tracker-gated TURN but has no endpoint to issue the short-lived
   credentials; ask Tuvok, shared with SpawnWear).
   TURN design (Tuvok, 2026-12-01): mint inside the tracker protocol: the client sends {action:"turn_credentials"} on its own announce
   WebSocket and the hub answers on that socket with {urls, username, credential, ttl} from EphemeralTurnCredentials for that socket's
   peer id (holding the socket is the proof; ttl minutes, re-request before expiry); a client helper in SpawnDev.WebTorrent. Queued behind
   Tuvok's SAM 2 work. Rotating the hub's TURN secret is TJ's call (it leaked into Lore's session transcript, nowhere else).
   **Step 4 (owner recovery) DESIGN, agreed with Data 2026-12-01: co-owners.** Swarm's RegistryVerifier accepts a registry signed by the
   pinned root OR any active (unrevoked) owner of the current registry, so: "Add a device" can also make it an owner (its DEVICE key listed in
   SwarmRegistry.Owners, role Owner; Swarm signatures are domain-tagged, so a device key signing registries is safe); any owner signs later
   registries; any owner can remove any owner or device (a stolen device must be revocable from any survivor). Owner changes are shown
   prominently on every owner device ("owner X removed by Y at T"). The panel nudges a single-owner hive to add a second owner. No exported
   key or recovery file. CAVEAT until Seven's fix: AcceptRootRotationAsync does not check revocation, so a stolen-and-revoked ROOT key can
   still rotate the pin; do not call root revocation safe before that Swarm release.
   REVISED with Seven the same day: a FRESH verifier (pairing a new device; restoring a member after a restart) accepts only the pinned root,
   so co-owner-signed registries would break pairing and restarts. So in SpawnGen only the CURRENT ROOT signs registries; a co-owner is a
   standby root (listed in Owners) whose one power is "take over as owner": it signs a ROOT ROTATION to its own key, then signs as root
   (revoking the lost device). Needs Swarm: AcceptRootRotationAsync accepting a rotation signed by the pinned root or an active unrevoked
   owner, rejecting revoked signers (Data's finding), the pin persisted with the registry for restores, and the rotation carried by sync to
   members that were offline. Seven builds it (Swarm, then Hive); SpawnGen's panel (co-owner checkbox, single-owner nudge, take over,
   owner-change notices) follows that release. No co-owner signs anything before it.
   Data's review (2026-12-01): (1) a takeover strips the OLD root's owner power in the same step (else a thief with the old root rotates
   straight back); (2) competing takeovers can split the hive silently: Swarm raises a conflict event and the panel shows "conflicting
   takeover" on every owner device and stops trusting changes until an owner resolves it; (3) new devices are always paired against the
   CURRENT root, never a stale one.
   Takeover design approved (Seven's PLAN-Swarm "Owner takeover"; Swarm, then Hive, then SpawnGen's panel). Conflicts are resolved PER DEVICE
   by the person (ResolveConflict after they choose; workers asked too), the winner's next registry revokes the loser, re-pairing only as
   fallback, the loser recorded as refused and "resolved by the owner at T" shown. The contenders' codes must resist grinding (Data): at
   least ~80 bits (16 base32 characters of SHA-256(NewRoot), shown in groups of 4), never the device name (the signer chooses it); if two
   contenders ever show the same code, refuse code-based resolution and require the full fingerprint or a re-pair. Handshake v3: show
   "this device needs an update" on Reject(VersionTooOld).
   **Step 4 DONE 2026-12-01 (Swarm / Hive 0.3.0):** the trust state (pin, rotations, conflicts) is kept for restarts (trust.bin in the hive
   folder; "trust" in the browser's kept membership). The Studio: "also make it an owner" on Add a device; a nudge while the hive has one
   owner; the device list with Remove (the owner); "Take over as owner" behind a confirmation (a co-owner: CreateTakeoverAsync, then the
   first registry as root revoking the old root); the conflict view (both 16-character codes, "This one is mine", the full keys when the
   codes match); notices of owner changes on every device. Ownership follows the pin (IsOwner = this browser holds the pinned root's key),
   so the separate owner state is gone. FOUND: Swarm's pairing adds devices as Workers, so after the creator was lost nobody could hold the
   coordinator lease; SpawnGen's pairing host now signs the next registry with the new device as a Coordinator (and a co-owner when asked).
   drive-hive-coowner.js 9 / 9 (red twice); HiveMemberTests: a member offline during a takeover catches up. GAP (Seven, design agreed,
   Data to review): a newer registry is not pushed over open sessions (only at the handshake), so changes reach connected members only
   when they reconnect; Swarm handshake v4 will push on adoption (and revocations close sessions at once). "Needs an update" for
   VersionTooOld is still to do.
   **TURN and "needs an update" DONE 2026-12-01 (Swarm / Hive 0.3.1):** HiveDefaults.UseTrackerTurn = true: every session and both sides
   of pairing ask the tracker for TURN credentials (the hub's relay, tracker-gated) next to the hub's STUN; a tracker without TURN only
   logs a warning. Relay-only diagnostic: ?hiverelay=1 in the Studio, SPAWNGEN_HIVE_RELAY_ONLY=1 on the desktop. drive-hive-offload.js
   relay-only through hub.spawndev.com 8 / 8 (pairing, join, the sampler offloaded, 29 s); red: TURN off -> relay-only cannot pair. So
   devices behind routers STUN cannot cross now meet through the hub's relay. HiveMember.HandshakeFailed: LocalVersionTooOld shows "This
   device needs an update" in the Hive panel. Still open: registry push over open sessions (Seven, handshake v4; Data reviewing).
   **Registry push DONE 2026-12-01 (Swarm 0.3.3 / Hive 0.3.2):** owner changes reach connected members within seconds; a removed device gets
   HiveMember.RemovedFromHive, forgets the membership and says "This device was removed from the hive" (drive: 0.2 s). Found on the way
   and fixed by Seven in Swarm 0.3.3: a device paired AFTER a takeover (pinned to the new root) refused the new root's rotation history in
   the handshake (SignerNotAuthorized) and never had a session (since 0.3.0); HiveMemberTests now pairs E after the takeover. Pairing now
   uses PairingHost.CreateInvite(validFor, tracker, SwarmRole.Coordinator, coOwner) instead of a second registry. The drives' and tests'
   tracker is RTC.Server 2.5.10 (tools/hive-tracker; an older tracker ignored the TURN request and every member waited 10 s).
   NEXT batch (with SpawnDev.ILGPU 5.4.63 / QR scanning): Swarm 0.3.4 (RTC 2.5.11: after a tracker reconnect, e.g. a hub restart, TURN
   credentials are re-requested at once instead of refused ones being held for up to 18 h) and the trackers to RTC.Server 2.5.11. If a
   SwarmLink "data channels did not open" error ever shows up, send Seven the full message (ICE counters; PLAN 2a intermittent).
   **Scan DONE 2026-12-01 (SpawnDev.ILGPU 5.4.63, Data):** the invite QR holds the raw bytes (191 bytes: 57 x 57, was 77 x 77 as hex);
   "Scan a QR code" next to Join reads it with the camera (getUserMedia -> <video> -> QRCode.DecodeBytesAsync on the GPU with one
   ExternalImageCopier; only a real invite counts; the camera stops after), then joins on its own. `SpawnGen.Server hive qr <invite>` prints
   the invite as a terminal QR (--y4m: one camera frame). drive-hive-scan.js 5 / 5 with Chrome's fake camera showing a real invite (8.3 s to
   the pairing code; red: decode disabled). Also in this batch: Swarm 0.3.4 (RTC 2.5.11) and the trackers on RTC.Server 2.5.11.
   **The owner can leave DONE 2026-12-01 (TJ: once you create a hive you can no longer join one, nor leave):** "Leave this hive..." for the
   owner, with a warning that matches the hive (no other devices; a co-owner who can take over; or nobody left to manage it). The owner signs a
   last registry without itself, forgets the membership and deletes its owner key, so Create and Join are back and a new hive is a new hive.
   drive-hive-browser-owner.js 12 / 12 (red: no Leave button). OPEN (Swarm, reported to Seven): a device that adopts a registry removing
   ITSELF closes its sessions before the push goes out, so the other devices do not drop the leaver until they reconnect; the drive's check
   for that is written but commented out until the fix. Also: Swarm 0.3.5 / Hive 0.3.3 (RTC 2.5.12: the intermittent 20 s "data channels
   did not open" between desktop peers is fixed) and the trackers on RTC.Server 2.5.12.
   Swarm 0.3.6 (Seven, the same evening) fixes the open point: a device that adopts a registry removing itself pushes it first, then closes
   after a 1 s grace; the drive's check is back in: the other browser drops the leaving owner in 0.1 s (it timed out on 0.3.5: the red).
   **Invite QR code DONE 2026-12-01 (TJ: SpawnDev.ILGPU has QR code):** HiveInvites.QrSvg draws the invite's hex as SVG from
   SpawnDev.ILGPU.QR's module matrix (no pixels made or copied); both "Add a device" views show it (240 px, black on white). A real invite
   (382 hex characters) is a 77 x 77 code; its rendered pixels decode back exactly (test, red-checked). Scanning in the browser needs
   SpawnDev.ILGPU.QR overloads for JS image types (ImageData / ImageBitmap / VideoFrame / a video element; render to ImageData / canvas /
   Blob), a decode that returns BYTES (the invite could then travel as 191 raw bytes, a much smaller code), and alphanumeric mode: asked of
   Data (SpawnDev.ILGPU core). Until then the joining device pastes the text (or a phone scans it and copies the text).
   NEXT (Data built it 2026-12-01, ships in SpawnDev.ILGPU 5.4.63): the QR as raw bytes (EncodeMatrix(byte[]), a smaller code than 77 x 77)
   and "Scan" next to Join (getUserMedia -> video -> QRCode.DecodeBytesAsync(accelerator, video, videoWidth, videoHeight, copier) in a loop
   with one ExternalImageCopier; WebGPU texture -> binarize, nothing through .NET). Test: Chrome's fake camera fed a .y4m of a real
   invite's QR; the joining browser scans and pairs with no paste (red-checked).
   **End to end on the GPU, 2026-11-30:** HivePlacementTests.The_hive_places_a_real_Anima_sampler_by_its_weights_and_the_picture_is_the_plain_
   runs: a host-less requester runs an Anima graph with the sampler marked remote through HiveSliceRunner; the skill is the slice's real
   weights; "gpu" (RX 590 runtime, the weights on its disk) and "bare" (none of them) are the peers: served by gpu, picture 0 of 196,608
   differ, only dec / out ran on the requester. (The choice by held weights is red-checked in the CPU placement test.)
1. **3D nodes: measured 2026-12-27, and the order changed.** ComfyUI has 54 local 3D nodes, SpawnGen one of them (Save 3D Model) and its own
   one-node TRELLIS.2. Of ComfyUI's 425 templates 16 are local and 3D. Load / Preview / Save 3D (Advanced) alone open none of them.
   (Counted from the template files against `_scratch/comfy_object_info.json` of 2026-11-08, so newer nodes may be missing in the 54. "used" = the
   usage figure in ComfyUI's index.json.) What a template needs decides, and the license of the original weights, not the label on Comfy-Org's copy:
   - NOT for us: **Hunyuan3D 2.x** (4 templates; Tencent's license excludes the EU, UK and South Korea). **MoGe** (2 templates, and a part of
     SAM 3D Body and one TRELLIS.2 template): Microsoft changed the weights to CC BY-NC-SA 4.0, non-commercial, on 2026-12-11; Comfy-Org/MoGe still says MIT.
     **UltraTex** (FLUX non-commercial). Direct3D-V3's license was not checked.
   - Free: **Pixal3D and TRELLIS.2** (MIT; 2 templates, used 536 and 210, the most of all 3D ones; 28 and 24 nodes are missing; the picture encoder
     is DINOv3 under its own license, as in our TRELLIS.2 node), **TripoSplat** (MIT) and **Idol** (Apache 2.0) (used 100 and 95; 8 and 9 nodes, nearly the same).
   - **(a): seven nodes are done (2026-12-27)**: MESH (`Mesh3D`), `MeshFiles` (GLB / GLTF / OBJ / STL in, GLB out), Get 3D Components, Create 3D File, Get Mesh Info, Merge, Rotate, Weld, Smooth
     Mesh Normals; all 36 measured cases are right (`tests/SpawnGen.Nodes.Tests/Fixtures/mesh3d/README.md`: rules and numbers). **Load 3D (Advanced)** too, without its viewport: the file as it is, uploads
     (toolbar, the node's button, opening or dropping a 3D file) with a server and in the browser (drive-load3d.js, one of the server drives). Its saved viewport state is kept and passed on.
     **Fill Holes and Decimate Mesh** too (`MeshRepair`): the holes as ComfyUI's in 18 measured cases, the decimation to the same number of faces with a mean distance 0 to 6 % above ComfyUI's (351,122 to
     50,000 faces: 1.3 s). **Remesh Mesh** too, all three modes (`RemeshNode`, `RemeshSigned`): *udf* from the
     library, *sdf* and *solid* here; as many faces as ComfyUI's in 10 of 12 measured cases (the others: one closed where ComfyUI's has 48 open edges, one with 1.5 % more). 256 cells: 0.4 to 2.6 s, 512: 2 to 4 s. A mesh outside of the
     unit cube is made to fit. Not there: *manifold*, a band above 2, and solid's *fill* (its openings are closed up to twice the band). (b) DONE 2026-12-28, the texture nodes: `MeshTextures`
     (Apply Texture to Mesh, Mesh Texture to Image, Render UV Atlas, and SpawnGen's own **Bake Texture from Mesh**: a remeshed model gets the original's picture back), `UnwrapNode` (the library's UvAtlas), `MeshDetail` (Bake Normal Map from Mesh,
     Bake Ambient Occlusion). Exact against ComfyUI where it can be; three deliberate differences, all for the glTF standard: green points up in a normal map (ComfyUI's down, turned by its TANGENT), points' colours come off when a picture goes on, the
     ground between the pieces is filled. The viewer shows normal maps and occlusion. A ball of 40,000 triangles reduced to 400 is 0.79 of 255 from the original in the viewer (9.32 without the normal map): drive-relief.js.
     The rays of both bakes run on the graphics card (`DeviceRays`, the same hits as `FaceFinder.Cast` but for 1 in 1.28 million; occlusion 1,024 x 1,024 with 64 rays: 4,279 ms on 8 cores, 203 ms on an RTX 2060; the page without
     AOT: the whole of relief.json 23 s and frozen before, 10 s and frozen for 1.8 s at most now; with AOT 3.4 s and 0.65 s). **AOT only: creating ILGPU's launcher delegate for a kernel can kill the page** (mono looks the closure up among its
     generic instances and asserts on another entry in the same slot: loader.c:1826; which parameter types it hits changes with every build). The other entry, read with Chrome's debugger: an Action`8 with
     ArrayView1D<object>, left by a generic method of the ML library (FusedAttentionKernel.ForwardScored<T, TKeys>, compiled once more for T = any reference type); Data and Tuvok have it. 96ca114 was live with it for `DeviceRays`; the fix starts kernels boxed and without a delegate.
     A page without AOT never shows it: test the AOT build before a release (a clean tree of its own, `dotnet publish -p:StudioAot=true`, then the 3D drives with STUDIO_URL; never AOT and not-AOT in one obj folder). Bake Texture from Mesh is still the processor's, in turns with the page (`Breathing`). (c) DONE 2026-12-28: **Render Mesh** (19 measured pictures the same pixel for pixel; rays on the graphics card), **Create Camera Info**,
     **Compose Camera Angle Prompt**, **Preview / Save 3D (Advanced)**, and "Choose the view" in all three Advanced nodes: the 3D viewer over the page with a frame of the picture's shape, which writes viewport_state.camera_info (`Studio.View3D.cs`, `glbviewer.js`; drive-view3d.js: the rendered picture shows
     the model where the frame did, outline 99.2 %, pattern 99.9 %). Not there: the old Load 3D & Animation, recordings, moving the MODEL in the viewer (a saved model_3d_info is used). NEXT: (d) TRELLIS.2 / Pixal3D from split files with BakeTextureFromVoxel and Paint Mesh, (e) splats, both with Tuvok.
   - Order: (a) a MESH socket and the nodes that need no model: Get 3D Components, Create 3D File (from Mesh), Get Mesh Info, Merge, Rotate, Weld,
     Smooth Normals, Fill Holes, Decimate, Remesh (the ML library has a remesher). They work on our TRELLIS.2 node's result at once, and most of what the
     two big templates lack is of this kind. Behaviour measured black-box on the reference install, as always. (b) the texture nodes (Unwrap, Bake, Apply, Render
     UV Atlas). (c) Load / Preview / Save 3D (Advanced) with the viewport widget (LOAD_3D: camera, model info, render size). (d) TRELLIS.2 and Pixal3D from
     ComfyUI's split files, and (e) the splats: both need the library, to be agreed with Tuvok.
2. ComfyUI's frontend editors SpawnGen still shows as JSON text (the curve editor is done): crop editor, bounding-box canvas, compositor
   editor; Painter (5 templates). **The bounding-box canvas is done** (Create Bounding Boxes, 11 templates; next: the crop editor, then the
   compositor). **Crop editor done** (b8370f4 logic, then the Studio). **Compositor editor done 2026-11-25** (see "Now: the compositor editor" above; Export PSD left). Its measurements: (probe-comfy-bboxes.js with NODE_TYPE=ImageCropV2, Node 2.0
   view): the widget is the input picture with the crop rectangle on it ("No input image connected" without one), a Ratio dropdown (Custom and
   presets) with a lock, and X / Y / Width / Height fields (min 0 / 0 / 1 / 1, max 8192, step 1); the value {x, y, width, height}. With a picture
   (probe-comfy-crop.js, Load Image 768 x 768 -> Crop Image): the upstream picture shows at once (no run needed) with the rectangle and four
   corner handles; a drag inside moves it by the drag in picture pixels, rounded (0.15 / 0.10 of the picture: +115, +77); a drag outside it
   does nothing (no new rectangle); Ratio: 1:1, 3:4, 4:3, 16:9, 9:16, Custom; choosing one keeps the width and sets the height (512 -> 512 x
   288 for 16:9); with a ratio a corner drag keeps it (the drag projected on the ratio's direction: (+50, +100) on 512 x 288 -> 593 x 334);
   corners stop at a 16-pixel side (a top-left corner dragged past the other: 28 x 16 at 16:9). The lock (aria "Lock aspect ratio" ->
   "Unlock aspect ratio" when on) keeps the current aspect for corner drags the same way ((+100, +10) on 400 x 200 -> 484 x 242: the drag
   projected on the aspect, the height from the rounded width); typed values are taken as they are (not clamped to the picture, the lock
   ignored: width 900 at x 100 on a 768 picture stays); drags stay inside the picture (a move past the edge stops at 768 - size, a corner at
   the edge: width 668 from x 100). Measured 2026-11-14. Then: CropWidget logic and tests in SpawnGen.Editor, the row (the linked Load Image's picture), EditorView,
   NodeRenderer, a browser test. ComfyUI's editor measured
   black-box in its Node 2.0 view (`tools/studio-browser-test/probe-comfy-bboxes*.js`, 2026-11-14): a canvas at the boxes' aspect, a Grid
   toggle (on) and Clear all (no confirmation); dragging draws a box (any direction, stored normalised), with Grid on its corners snap to a
   32 canvas-pixel grid at any canvas size (round to nearest), off they round to whole pixels; dragging inside a box moves it, a corner resizes
   it, by the drag rounded the same way; a click selects, Delete removes the selected box; boxes carry a "01" number tag. The selected box's
   panel: obj / text toggle (text adds a "text to render (verbatim)" field), a description field, color_palette swatches with "+" (adds
   #ffffff; a click opens a colour picker with a hex field; right-click removes). Steps: the logic in SpawnGen.Editor (BoxesWidget) with tests
   from these measurements, the row in NodeLayout, pointer modes in EditorView, drawing in NodeRenderer (background from the node's ui
   background_images), the text / colour fields in Studio.razor, and a browser test that repeats the probe's actions and expects ComfyUI's states.
3. Text Overlay (a font engine; also the labels of Create Bounding Boxes' preview and Draw BBoxes).
4. **ComfyUI's templates browser: done** (drive-workflow-templates.js: 761 templates in ComfyUI's 12 groups, thumbnails, search, opening one): ComfyUI's templates are MIT (Comfy-Org/workflow_templates; the comfyui_workflow_templates
   packages say MIT): index.json (12 groups, ~640 templates with title, description, tags, models, size, openSource) and per template
   <name>.json and <name>-1.webp. ComfyUI's server serves them at /templates/<file> (measured). SpawnGen: the server serves /templates/<file>,
   fetched once from raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/ and cached (file names checked); the browser engine
   reads the raw URL; the Studio's Templates dialog: the groups, search, cards (thumbnail, title, description, an API mark for paid ones),
   a click opens the template as a new tab. THIRD-PARTY-NOTICES gets the templates' MIT notice. Then: an installer (signing only if free);
   translations last.

## Recently done

2026-11-14: FLUX.2 Klein split graph merged to main on ML 5.8.17 (VAE 1.1e-4, conditioning 1.3e-6, text to image 36.9 dB, edit
44.4 dB vs ComfyUI on the RX 590); LTX stage timing and the WebP encode timing (725af90); FLUX.1 / Z-Image VAE (ae.safetensors) measured
against ComfyUI (1233d7d).

2026-11-13: Empty SD3 Latent Image and the empty-latent channel rule (42b77d2); Save Image (Advanced) PNG 8/16 and EXR, per-option dynamic
inputs, numeric combo options, tooltips in /object_info (411eb0f); FLUX utility nodes (dcf0d75); Trim Video (874e737); Save 3D Model as
ComfyUI's SaveGLB (e599083); on `codecs-unreleased`: main merged and MP3 saving (9f01b20).

## How the work is done

- ComfyUI behaviour is measured black-box on the reference install (`_scratch/comfyui-ref`, port 8199) with SpawnGen's probe nodes
  (`custom_nodes/spawngen_dump.py`: dump / load tensors, latents, conditioning, sigmas, 3D files); its GPL source is never read. Vary an
  input between repeated prompts: ComfyUI returns identical prompts from its cache.
- Every change: tests against the measured fixtures, a red-check of each guard, the whole suite, a `_TestStats` record, a pushed commit.
  Anything that changes ML output: open the picture or clip and look at it.
