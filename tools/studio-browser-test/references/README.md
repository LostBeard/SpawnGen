# Example result references (known good)

Each Example's result pictures from a known-good run (2026-12-15, build metal-fix: SpawnDev.ILGPU 5.4.77, ILGPU.ML 5.8.71, Codecs 1.1.16,
NV1080 RTX 2060, Chrome D3D12), named `<example slug>-<n>.<ext>` as drive-site-examples saves them. The drive compares every new result
with the file of the same name here (64x64 RGB thumbnails, mean absolute difference > REF_MAE fails; animated results by their first frame).

Measured: the same results from an Apple M6 (BrowserStack, Metal) differ from these by at most 1 level in under 0.5% of pixels (mean
difference < 0.01); Apple Metal's broken results (live site ef42c4b, 2026-12-15) were 27-165 away. Regenerate after an intended change to
an Example or a model (run drive-site-examples, look at every picture, then copy out/site-results here).
