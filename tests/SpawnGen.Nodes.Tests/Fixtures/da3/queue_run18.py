# Anima run 18 (Lore, 2026-11-29): Depth Anything 3 rules Tuvok could not see in run 17 (it had no sky, one 8-bit square picture).
# A: example.png (ComfyUI's, 768 x 768, 8-bit, 20% sky) -> DA3Inference (504, upper_bound_resize, mono) -> geometry + renders: depth v2_style
#    TWICE (two DA3Render nodes on the same geometry: are they bit-identical?), v2_style + sky clip, min_max, depth_colored v2, sky_mask (grey and colored).
# B: sky_cand_kandinsky.png (a template thumbnail, 400 x 400, 18% sky) -> ImageScale bilinear to 600 x 392 (NOT 8-bit, NOT square) -> its
#    IMAGE dumped -> DA3Inference -> geometry + depth v2, v2 + sky clip, min_max, sky_mask.
# The model input tap records both inferences' preprocessed pictures (shapes tell A from B).
import json, urllib.request, os
D = os.path.abspath('run18-da3-sky').replace(os.sep, '/')
p = {
 "2": {"class_type": "LoadDA3Model", "inputs": {"model_name": "depth_anything_3_mono_large.safetensors", "weight_dtype": "default"}},
 "3": {"class_type": "SpawnGenHookDA3Input", "inputs": {"da3_model": ["2", 0], "name": "da3_in", "folder": D, "calls": 2}},
 "a1": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
 "a4": {"class_type": "DA3Inference", "inputs": {"da3_model": ["3", 0], "image": ["a1", 0], "resolution": 504, "resize_method": "upper_bound_resize", "mode": "mono"}},
 "a5": {"class_type": "SpawnGenDumpAny", "inputs": {"value": ["a4", 0], "name": "A_geometry", "folder": D}},
 "b1": {"class_type": "LoadImage", "inputs": {"image": "sky_cand_kandinsky.png"}},
 "b2": {"class_type": "ImageScale", "inputs": {"image": ["b1", 0], "upscale_method": "bilinear", "width": 600, "height": 392, "crop": "disabled"}},
 "b3": {"class_type": "SpawnGenDumpAny", "inputs": {"value": ["b2", 0], "name": "B_image_in", "folder": D}},
 "b4": {"class_type": "DA3Inference", "inputs": {"da3_model": ["3", 0], "image": ["b2", 0], "resolution": 504, "resize_method": "upper_bound_resize", "mode": "mono"}},
 "b5": {"class_type": "SpawnGenDumpAny", "inputs": {"value": ["b4", 0], "name": "B_geometry", "folder": D}},
}
renders = [
 ("A", "depth_v2", {"output": "depth", "output.normalization": "v2_style", "output.apply_sky_clip": False}),
 ("A", "depth_v2_again", {"output": "depth", "output.normalization": "v2_style", "output.apply_sky_clip": False}),
 ("A", "depth_v2_skyclip", {"output": "depth", "output.normalization": "v2_style", "output.apply_sky_clip": True}),
 ("A", "depth_minmax", {"output": "depth", "output.normalization": "min_max", "output.apply_sky_clip": False}),
 ("A", "depth_minmax_skyclip", {"output": "depth", "output.normalization": "min_max", "output.apply_sky_clip": True}),
 ("A", "depth_colored_v2", {"output": "depth_colored", "output.normalization": "v2_style", "output.apply_sky_clip": False}),
 ("A", "sky_mask", {"output": "sky_mask", "output.colored": False}),
 ("A", "sky_mask_colored", {"output": "sky_mask", "output.colored": True}),
 ("B", "depth_v2", {"output": "depth", "output.normalization": "v2_style", "output.apply_sky_clip": False}),
 ("B", "depth_v2_skyclip", {"output": "depth", "output.normalization": "v2_style", "output.apply_sky_clip": True}),
 ("B", "depth_minmax", {"output": "depth", "output.normalization": "min_max", "output.apply_sky_clip": False}),
 ("B", "sky_mask", {"output": "sky_mask", "output.colored": False}),
]
for i, (src, tag, inputs) in enumerate(renders):
    p[f"r{i}"] = {"class_type": "DA3Render", "inputs": {"da3_geometry": [f"{src.lower()}4", 0], **inputs}}
    p[f"d{i}"] = {"class_type": "SpawnGenDumpAny", "inputs": {"value": [f"r{i}", 0], "name": f"{src}_render_{tag}", "folder": D}}
r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8199/prompt", data=json.dumps({"prompt": p}).encode(), headers={"Content-Type": "application/json"}))
print(r.read().decode()[:300])
