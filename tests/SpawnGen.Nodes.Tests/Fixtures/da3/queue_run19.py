# Anima run 19 (Lore, 2026-11-29): DA3Render depth_colored with min_max (with and without the sky clip) on run 18's A picture (example.png,
# mono, 504, upper_bound_resize), for Tuvok to gate the Turbo of min_max; the geometry dumped again so the renders pair with it.
import json, urllib.request, os
D = os.path.abspath('run19-da3-colored-minmax').replace(os.sep, '/')
p = {
 "2": {"class_type": "LoadDA3Model", "inputs": {"model_name": "depth_anything_3_mono_large.safetensors", "weight_dtype": "default"}},
 "a1": {"class_type": "LoadImage", "inputs": {"image": "example.png"}},
 "a4": {"class_type": "DA3Inference", "inputs": {"da3_model": ["2", 0], "image": ["a1", 0], "resolution": 504, "resize_method": "upper_bound_resize", "mode": "mono"}},
 "a5": {"class_type": "SpawnGenDumpAny", "inputs": {"value": ["a4", 0], "name": "A_geometry", "folder": D}},
 "r0": {"class_type": "DA3Render", "inputs": {"da3_geometry": ["a4", 0], "output": "depth_colored", "output.normalization": "min_max", "output.apply_sky_clip": False}},
 "d0": {"class_type": "SpawnGenDumpAny", "inputs": {"value": ["r0", 0], "name": "A_render_depth_colored_minmax", "folder": D}},
 "r1": {"class_type": "DA3Render", "inputs": {"da3_geometry": ["a4", 0], "output": "depth_colored", "output.normalization": "min_max", "output.apply_sky_clip": True}},
 "d1": {"class_type": "SpawnGenDumpAny", "inputs": {"value": ["r1", 0], "name": "A_render_depth_colored_minmax_skyclip", "folder": D}},
}
print(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8199/prompt", data=json.dumps({"prompt": p}).encode(), headers={"Content-Type": "application/json"})).read().decode()[:200])
