# Anima run 16 (Lore, 2026-11-29): the image_anima_lllite_any_control_to_image template graph as the template wires it (Load Image -> Canny
# 0.17 / 0.45 -> Image Invert -> Preview Image -> Resize Image/Mask "scale total pixels" -> Get Image Size -> the subgraph: Apply Anima LLLite
# with anima-lllite-any-test-like-v2 and NO mask, the latent the picture's size), turbo switch OFF (base branch, 30 steps cut to 4, cfg 4),
# 0.25 megapixels (the template's 1, cut for a CPU reference) on compositor-a.png, KSampler seed 42. Dumps: the first two model calls,
# the LLLite picture as the node got it, the final latent; the picture is Save Image's.
import json, urllib.request, os
D = os.path.abspath('run16b-any-control-4calls').replace(os.sep, '/')
p = {
 "91": {"class_type": "LoadImage", "inputs": {"image": "compositor-a.png"}},
 "90": {"class_type": "Canny", "inputs": {"image": ["91", 0], "low_threshold": 0.17, "high_threshold": 0.45}},
 "93": {"class_type": "ImageInvert", "inputs": {"image": ["90", 0]}},
 "92": {"class_type": "PreviewImage", "inputs": {"images": ["93", 0]}},
 "75": {"class_type": "ResizeImageMaskNode", "inputs": {"input": ["92", 0], "resize_type": "scale total pixels", "resize_type.megapixels": 0.25, "scale_method": "lanczos"}},
 "76": {"class_type": "GetImageSize", "inputs": {"image": ["75", 0]}},
 "78": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion", "device": "default"}},
 "79": {"class_type": "VAELoader", "inputs": {"vae_name": "qwen_image_vae.safetensors"}},
 "81": {"class_type": "EmptyLatentImage", "inputs": {"width": ["76", 0], "height": ["76", 1], "batch_size": 1}},
 "82": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["78", 0], "text": "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts, sepia"}},
 "84": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["78", 0], "text": "a girl with red eyes, anime"}},
 "85": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima-base-v1.0.safetensors", "weight_dtype": "default"}},
 "86": {"class_type": "ModelPatchLoader", "inputs": {"name": "anima-lllite-any-test-like-v2.safetensors"}},
 "87": {"class_type": "AnimaLLLiteApply", "inputs": {"model": ["85", 0], "model_patch": ["86", 0], "image": ["75", 0], "strength": 1.0, "start_percent": 0.0, "end_percent": 1.0}},
 "900": {"class_type": "SpawnGenDumpModelCall", "inputs": {"model": ["87", 0], "name": "call", "folder": D, "calls": 4}},
 "106": {"class_type": "KSampler", "inputs": {"model": ["900", 0], "positive": ["84", 0], "negative": ["82", 0], "latent_image": ["81", 0],
         "seed": 42, "steps": 4, "cfg": 4.0, "sampler_name": "euler", "scheduler": "simple", "denoise": 1.0}},
 "902": {"class_type": "SpawnGenDumpLatent", "inputs": {"samples": ["106", 0], "name": "out", "folder": D}},
 "105": {"class_type": "VAEDecode", "inputs": {"samples": ["106", 0], "vae": ["79", 0]}},
 "46": {"class_type": "SaveImage", "inputs": {"images": ["105", 0], "filename_prefix": "anima_run16b"}},
 "95": {"class_type": "SaveImage", "inputs": {"images": ["75", 0], "filename_prefix": "anima_run16b_control"}},
}
r = urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8199/prompt", data=json.dumps({"prompt": p}).encode(), headers={"Content-Type": "application/json"}))
print(r.read().decode()[:200])
