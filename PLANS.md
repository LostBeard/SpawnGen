# SpawnGen: what TJ asked for

Read this first after every reset, before `docs/PLANS.md` (the working plan with the details). A new wish goes in here the same turn, in TJ's words where possible.
Before every release, go through the open ones. Source: TJ's own messages in Lore's session logs since 2026-11-27; older ones from `docs/PLANS.md`, which has their dates and details.
State: OPEN, PART (what is missing), DONE, WAIT (and for what), CHECK (Lore does not know the state for certain).

Priority since 2026-12-28 (TJ, passed on by Data): BrainSpawn and the stack it runs on first, SpawnGen right after it. Quality first, performance second only to quality;
"it has to be professional and jaw droppingly powerful".

## Open

| Date | What TJ asked for | State |
|---|---|---|
| 11-20 | After a deploy the site has to work as a visitor finds it: it is the doorstep | every release: page drives and all examples on both sites |
| 11-25 | A workflow's models stay in graphics memory while its tab is open and there is room, and the user can set it | CHECK: the setting exists for the browser and as `ModelMemoryGb` on the desktop server; not tried on the desktop with several workflows |
| 12-02 | C# scripts at run time for scripted nodes, probably with a SpawnJS version of CodeRunner. Security planned first (ComfyUI runs scripts with all the app's rights), and trimming; "may need to wait for now" (from Data) | WAIT: a security plan, together with Data (CodeRunner) |
| 12-07 | "nodes labelled by the device they will/are run(ning) on and progress if possible", more information about what the hive does | PART: nodes carry the device they run on, the Hive panel says why, and since 12-29 the status bar says where and how far ("Running KSampler on desktop 7/20 35%", branch `engine-worker`; the offload drive checks it between a browser and the desktop app). Live since 12-29; the count is right on both devices, on both sites (drive-hive-live-sessions). To CHECK live: the status bar while another device works |
| 12-07 | Settings other than the defaults must not break; the test harness has to try them | PART: 134 variants of the examples exist, with the large settings; they do not all run before each release |
| 12-10 | The engine runs in a worker, not on the page's own thread ("I thought that when Spawngen runs in the browser, it would run the backend in a worker"); a blocked page also makes a hive peer look offline | PART: `?engine=worker` runs everything that way, the hive too since 12-29 (branch `engine-worker`; page drives, all examples and all nine hive drives pass; the page keeps the connections, so a busy engine no longer looks offline). Missing before it is the default: two devices live, Macs, iPhone, memory of a second .NET runtime |
| 12-13 | "get better models working": Wan 2.2 5B, then LTX-2, then Wan 2.2 14B as examples | PART: Wan 2.2 5B is on the site; LTX-2 and Wan 14B have no example |
| 12-13 | "improve our quality testing": look at what the results show | PART: every frame checked for grids and flat colour, results compared with references; not done: whether the picture fits the prompt, in the browser drives |
| 12-15 | Shorter test runs: "a single full test run takes a third of a day" is unsustainable | PART: before-release about an hour now; the AOT build is half of it |
| 12-15 | Test the hive with BrowserStack devices | PART: drive-hive-bs.js does two Macs and this PC; no larger hive yet |
| 12-23 | Qwen4 is the flagship: public pages, SpawnDev.AI and BrainSpawn, browser and desktop | PART: runs in ML and BrainSpawn; SpawnGen's Generate Text has not been tried with it |
| 12-24 | External bugs: a small GitHub repository that reproduces it, then the report | PART: three WebKit reproductions are on L:, two name a WebKit report (337393, 302733); which one is still to be filed: CHECK |
| 12-29 | When the browser's storage for models is full (from Data): a user who runs a workflow has decided to, so make room or stream without asking about each model; "open to a better way" | WAIT for ML's package (Tuvok writes); TJ said yes on 12-29 (from Data), the plan is agreed: (SpawnDev.AI, `Plans/when-storage-is-full.md`, branch data/ai-171). Lore's answers 12-29: never remove what the running and the next run need, the rest in the order "no workflow, saved, other open tabs, later runs in the queue (the last first)"; say what was removed; say it when a model is downloaded again every session |
| 12-29 | The site works in Safari 26 ("yes, publish it to /next/ and go live if it passes"; 12-30: "go for your recommended #2") | DONE 12-30: a923bfa is live on Pages and the HF Space (branch lore/ml-local7: no WebAssembly SIMD, SpawnDev.ILGPU.ML 5.8.89-local.7, ILGPU 5.4.103-local.4). Safari before going live 39 of 39 on nine device runs (Mac 26.4 and 27.0, iPhone 15, 17, 17 Pro, Air, iPad), 21 of 21 on the two live sites. **Do not run `pages.yml` with mode live before those two versions are on nuget.org and in main: it would put the old library back, and iPhones and SD-Turbo in Safari would fail again.** The live page as a file: prerelease next-final |
| 12-29 | (found with it) iPhones: Safari ends the page and loads it again, after 0 to 3 examples | DONE 12-30 for the four small examples (Depth map, Remove the background, Pose, Upscale). Cause: Safari keeps the memory of a destroyed GPU buffer as long as a bind group was made for it (tools/studio-browser-test/bs-webkit-buffers.js, cases 6 and 8), and the compiled program alone takes about 700 MB of the page's 2,016. Fixed: ILGPU drops the groups with their buffer, ML keeps no freed buffers in WebKit, iPhones get the page without AOT (light/). OPEN: Upscale still loses about 23 MB a run (1,440 MB left after 1, 1,280 after 8, one run each); SD-Turbo and the larger models are not tried on an iPhone |
| always | Clean up what we store on TJ's disks, and write down what has to stay | every session: `README-KEEP.md` in data folders, sizes of `_scratch` and the model caches |

## Done

| Date | What TJ asked for | State |
|---|---|---|
| 12-01 | A hive made of browsers only, without the desktop app; leave a hive and join another; the QR code fits in the window | DONE 12-01 |
| 12-10 | The page stays usable during big runs | DONE: no block above 5 s allowed by the drives |
| 12-10 | Off the Blazor renderer, onto SpawnDev.SpawnJS.RazorRenderer | DONE 12-11 |
| 12-12 | Version and build date in the UI, for reports | DONE 12-12 (Settings, Copy build info) |
| 12-12 | Every deploy goes to both sites, Pages and the Hugging Face Space | DONE, part of the release script |
| 12-13 | LTX-Video at TJ's settings gives a real clip, not grids | DONE 12-13, a test at these exact settings |
| 12-27 | Remeshing and more 3D ("Sounds interesting", "no specific use in mind, go with your order") | DONE: live since 12-27/28; next in that order: TRELLIS.2 / Pixal3D from split files, splats |

TJ also gave Lore SpawnDev.PatchStreams (12-27), beside MultiMedia, EBML and AsyncFileSystem. Wishes about BrainSpawn go to Worf the same day.
