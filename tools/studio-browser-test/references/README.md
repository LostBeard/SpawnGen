# Example result references (known good)

Each Example's result pictures from a known-good run (2026-12-15, build metal-fix: SpawnDev.ILGPU 5.4.77, ILGPU.ML 5.8.71, Codecs 1.1.16,
NV1080 RTX 2060, Chrome D3D12), named `<example slug>-<n>.<ext>` as drive-site-examples saves them. The drive compares every new result
with the file of the same name here (64x64 RGB thumbnails, mean absolute difference > REF_MAE fails; animated results by their first frame).

Measured: the same results from an Apple M6 (BrowserStack, Metal) differ from these by at most 1 level in under 0.5% of pixels (mean
difference < 0.01); Apple Metal's broken results (live site ef42c4b, 2026-12-15) were 27-165 away. Regenerate after an intended change to
an Example or a model (run drive-site-examples, look at every picture, then copy out/site-results here).

2026-12-17: text-to-video-ltx-video-2b-1.webp and text-to-video-wan-2-2-5b-turbo-1.webp re-baselined from the live 169943e run (ML 5.8.77,
ILGPU 5.4.80). They had moved 0.6 / 0.9 of 255 (correlation 1.000 / 0.999). Isolated: ML 5.8.74 with only ILGPU raised to 5.4.79 gives the
same shift, bit-identical to 169943e's output, so it is ILGPU 5.4.79's correctly rounded 1/x on WebGPU (Tuvok's reading), not ML. The other
16 references stay unchanged (still 0.0 on 5.4.80).

2026-12-25: picture-to-video-ltx-video-2b-1.webp from ML's main branch d4803b7b (ILGPU 5.4.97), 1.9 of 255 from the one before by this drive's measure. Intended: the
start picture is roughened first, as Lightricks' own code does it (LtxCondition.Compression, "picture compression" in the node, 50), and the woman waves now
where she raised her hand half way. With 0 the clip is the old one in every value. The other 17 result files are the same in every value as on ML 5.8.85, at
full size (this drive only compares thumbnails).

2026-12-25, evening: the three videos (picture to video and text to video with LTX, text to video with Wan) from ILGPU 5.4.99 with ML's main branch 0b4896a7. At full size,
against ML 5.8.85 with ILGPU 5.4.92, text to video had moved by 0.73 of 255 on average with LTX (27 at most) and by 1.46 with Wan (123 at most); looked at, the same scenes, as
good as before. Isolated: the same ML with ILGPU 5.4.97 gives both old files in every value, so it is ILGPU 5.4.99. Which of its changes was not isolated (its Pow is new). The still
pictures moved by 1 of 255 at most and keep their references.

2026-12-28: 3d-model-to-picture-toy-castle-flux-2-klein-1.png (the drawing of the model) and -2.png (the photo made from it), new with the example, ML 5.8.86 / ILGPU 5.4.99.
