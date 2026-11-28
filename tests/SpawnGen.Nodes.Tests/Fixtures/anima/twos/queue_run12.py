# Anima run 12 (Lore, 2026-11-28): dpmpp_2s_ancestral (and its cfg_pp) from sigma 1 on a flow model. Run 9 showed ComfyUI's second call at
# sigma 0.9999 with input 0.9999 x + 1e-4 D (SpawnGen gives NaN there). Three calls dumped so call 2's input shows the step's end (before and
# after the renoise to 0.5); once at the model's shift (3) and once through ModelSamplingSD3 shift 6, to see whether 0.9999 follows the shift.
# Seed 7, sigmas 1, 0.5, 0, cfg 1 (cfg_pp: cfg 1 still evaluates the negative), 128 x 128, prompt "a cat" (run 9's).
import json, urllib.request, os
D = os.path.abspath('run12-2s-ancestral').replace(os.sep, '/')
p = {
 "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima-preview3-base.safetensors", "weight_dtype": "default"}},
 "2": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["1", 0], "shift": 6.0}},
 "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion", "device": "default"}},
 "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": "a cat"}},
 "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 128, "height": 128, "batch_size": 1}},
 "6": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.5, 0"}},
}
i = 0
for shift, model in (("s3", "1"), ("s6", "2")):
    for s in ("dpmpp_2s_ancestral", "dpmpp_2s_ancestral_cfg_pp"):
        tag = f"{shift}_{s}"
        p[f"d{i}"] = {"class_type": "SpawnGenDumpModelCall", "inputs": {"model": [model, 0], "name": tag, "folder": D, "calls": 3}}
        p[f"k{i}"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": s}}
        p[f"c{i}"] = {"class_type": "SamplerCustom", "inputs": {"model": [f"d{i}", 0], "add_noise": True, "noise_seed": 7, "cfg": 1.0, "positive": ["4", 0], "negative": ["4", 0],
            "sampler": [f"k{i}", 0], "sigmas": ["6", 0], "latent_image": ["5", 0]}}
        p[f"o{i}"] = {"class_type": "SpawnGenDumpLatent", "inputs": {"samples": [f"c{i}", 0], "name": f"out_{tag}", "folder": D}}
        i += 1
print(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8199/prompt", data=json.dumps({"prompt": p}).encode(), headers={"Content-Type": "application/json"})).read().decode()[:120])
