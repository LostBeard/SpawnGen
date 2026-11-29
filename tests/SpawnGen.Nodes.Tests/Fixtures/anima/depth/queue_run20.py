# Anima run 20 (Lore, 2026-11-29): the image_anima_lllite_depth_control_to_image template graph as the template wires it (Load Image -> Resize
# Image/Mask "scale total pixels" -> Run Depth Anything 3 (504, upper_bound_resize, mono) -> Render Depth Anything 3 (depth, v2_style, no sky
# clip) -> Preview Image -> Get Image Size -> Apply Anima LLLite with anima-lllite-depth-1 and no mask, the latent the picture's size), turbo
# OFF (4 steps, cfg 4, euler / simple, seed 42), 0.25 MP (the template's 1) on compositor-a.png. The render ComfyUI fed the LLLite is dumped
# raw (v2_style's bounds are sampled at random, so a re-render differs): SpawnGen's test provides it to check the rest exactly.
import json, urllib.request, os
D = os.path.abspath('run20-depth-template').replace(os.sep, '/')
p = {
 "91": {"class_type": "LoadImage", "inputs": {"image": "compositor-a.png"}},
 "693": {"class_type": "ResizeImageMaskNode", "inputs": {"input": ["91", 0], "resize_type": "scale total pixels", "resize_type.megapixels": 0.25, "scale_method": "lanczos"}},
 "m": {"class_type": "LoadDA3Model", "inputs": {"model_name": "depth_anything_3_mono_large.safetensors", "weight_dtype": "default"}},
 "688": {"class_type": "DA3Inference", "inputs": {"da3_model": ["m", 0], "image": ["693", 0], "resolution": 504, "resize_method": "upper_bound_resize", "mode": "mono"}},
 "687": {"class_type": "DA3Render", "inputs": {"da3_geometry": ["688", 0], "output": "depth", "output.normalization": "v2_style", "output.apply_sky_clip": False}},
 "dr": {"class_type": "SpawnGenDumpAny", "inputs": {"value": ["687", 0], "name": "render", "folder": D}},
 "92": {"class_type": "PreviewImage", "inputs": {"images": ["687", 0]}},
 "76": {"class_type": "GetImageSize", "inputs": {"image": ["92", 0]}},
 "78": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion", "device": "default"}},
 "79": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
 "81": {"class_type": "EmptyLatentImage", "inputs": {"width": ["76", 0], "height": ["76", 1], "batch_size": 1}},
 "82": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["78", 0], "text": "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"}},
 "84": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["78", 0], "text": "a girl with red eyes, anime"}},
 "85": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima-base-v1.0.safetensors", "weight_dtype": "default"}},
 "86": {"class_type": "ModelPatchLoader", "inputs": {"name": "anima-lllite-depth-1.safetensors"}},
 "87": {"class_type": "AnimaLLLiteApply", "inputs": {"model": ["85", 0], "model_patch": ["86", 0], "image": ["92", 0], "strength": 1.0, "start_percent": 0.0, "end_percent": 1.0}},
 "900": {"class_type": "SpawnGenDumpModelCall", "inputs": {"model": ["87", 0], "name": "call", "folder": D, "calls": 4}},
 "106": {"class_type": "KSampler", "inputs": {"model": ["900", 0], "positive": ["84", 0], "negative": ["82", 0], "latent_image": ["81", 0],
         "seed": 42, "steps": 4, "cfg": 4.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
 "902": {"class_type": "SpawnGenDumpLatent", "inputs": {"samples": ["106", 0], "name": "out", "folder": D}},
 "105": {"class_type": "VAEDecode", "inputs": {"samples": ["106", 0], "vae": ["79", 0]}},
 "46": {"class_type": "SaveImage", "inputs": {"images": ["105", 0], "filename_prefix": "anima_run20"}},
}
print(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8199/prompt", data=json.dumps({"prompt": p}).encode(), headers={"Content-Type": "application/json"})).read().decode()[:200])
