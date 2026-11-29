# Anima run 17 (Lore, 2026-11-29): Depth Anything 3 as the image_anima_lllite_depth_control_to_image template runs it, for Tuvok's native DA3:
# Load Depth Anything 3 (depth_anything_3_mono_large.safetensors, default dtype) -> DA3 Inference (resolution 504, upper_bound_resize, mono:
# the template's) on compositor-a.png (512 x 512) -> DA3 Render: depth v2_style (the template's, sky clip off), depth v2_style with sky clip,
# depth min_max, depth_colored v2_style, sky_mask (confidence: refused for a Mono model, "run with Small/Base models"). Dumps (raw f32, the paths in each JSON): the DA3_GEOMETRY's tensors, every
# render's IMAGE, and the first module's call arguments inside the DA3_MODEL (the preprocessed picture).
import json, urllib.request, os
D = os.path.abspath('run17-da3-depth').replace(os.sep, '/')
p = {
 "1": {"class_type": "LoadImage", "inputs": {"image": "compositor-a.png"}},
 "2": {"class_type": "LoadDA3Model", "inputs": {"model_name": "depth_anything_3_mono_large.safetensors", "weight_dtype": "default"}},
 "3": {"class_type": "SpawnGenHookDA3Input", "inputs": {"da3_model": ["2", 0], "name": "da3_in", "folder": D, "calls": 2}},
 "4": {"class_type": "DA3Inference", "inputs": {"da3_model": ["3", 0], "image": ["1", 0], "resolution": 504, "resize_method": "upper_bound_resize", "mode": "mono"}},
 "5": {"class_type": "SpawnGenDumpAny", "inputs": {"value": ["4", 0], "name": "geometry", "folder": D}},
}
renders = {
 "depth_v2": {"output": "depth", "output.normalization": "v2_style", "output.apply_sky_clip": False},
 "depth_v2_skyclip": {"output": "depth", "output.normalization": "v2_style", "output.apply_sky_clip": True},
 "depth_minmax": {"output": "depth", "output.normalization": "min_max", "output.apply_sky_clip": False},
 "depth_colored_v2": {"output": "depth_colored", "output.normalization": "v2_style", "output.apply_sky_clip": False},
 "sky_mask": {"output": "sky_mask", "output.colored": False},
}
for i, (tag, inputs) in enumerate(renders.items()):
    p[f"r{i}"] = {"class_type": "DA3Render", "inputs": {"da3_geometry": ["4", 0], **inputs}}
    p[f"d{i}"] = {"class_type": "SpawnGenDumpAny", "inputs": {"value": [f"r{i}", 0], "name": f"render_{tag}", "folder": D}}
r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8199/prompt", data=json.dumps({"prompt": p}).encode(), headers={"Content-Type": "application/json"}))
print(r.read().decode()[:300])
