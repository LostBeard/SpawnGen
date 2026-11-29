# Anima run 14 (Lore, 2026-11-29): the CFG++ samplers (and dpm_2_ancestral) on a flow model, which run 9 could not settle (its replay had no
# unconditional estimate). SamplerCustom, cfg 4 with a real negative so the unconditional estimate matters, seed 7, sigmas 1, 0.5, 0, 128 x 128;
# per sampler the first three model calls (both rows) and the final latent.
import json, urllib.request, os
D = os.path.abspath('run14-cfgpp').replace(os.sep, '/')
S = ["euler_cfg_pp", "euler_ancestral_cfg_pp", "dpmpp_2m_cfg_pp", "dpmpp_2s_ancestral_cfg_pp", "res_multistep_cfg_pp", "res_multistep_ancestral_cfg_pp",
     "gradient_estimation_cfg_pp", "dpm_2_ancestral", "euler"]
p = {
 "1": {"class_type": "UNETLoader", "inputs": {"unet_name": "anima-preview3-base.safetensors", "weight_dtype": "default"}},
 "3": {"class_type": "CLIPLoader", "inputs": {"clip_name": "qwen_3_06b_base.safetensors", "type": "stable_diffusion", "device": "default"}},
 "4": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": "a cat"}},
 "4n": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["3", 0], "text": "blurry, low quality"}},
 "5": {"class_type": "EmptyLatentImage", "inputs": {"width": 128, "height": 128, "batch_size": 1}},
 "6": {"class_type": "ManualSigmas", "inputs": {"sigmas": "1.0, 0.5, 0"}},
}
for i, s in enumerate(S):
    p[f"d{i}"] = {"class_type": "SpawnGenDumpModelCall", "inputs": {"model": ["1", 0], "name": f"s_{s}", "folder": D, "calls": 3}}
    p[f"k{i}"] = {"class_type": "KSamplerSelect", "inputs": {"sampler_name": s}}
    p[f"c{i}"] = {"class_type": "SamplerCustom", "inputs": {"model": [f"d{i}", 0], "add_noise": True, "noise_seed": 7, "cfg": 4.0, "positive": ["4", 0], "negative": ["4n", 0],
        "sampler": [f"k{i}", 0], "sigmas": ["6", 0], "latent_image": ["5", 0]}}
    p[f"o{i}"] = {"class_type": "SpawnGenDumpLatent", "inputs": {"samples": [f"c{i}", 0], "name": f"out_{s}", "folder": D}}
print(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8199/prompt", data=json.dumps({"prompt": p}).encode(), headers={"Content-Type": "application/json"})).read().decode()[:120])
