"""Runs ComfyUI's own WebP saving (comfy_api ImageSaveHelper: _create_webp_metadata and save_animated_webp, i.e. Pillow's save_all) on a small batch and
writes the frames, the prompt / extra_pnginfo strings and Pillow's files to save_webp/ for SpawnGen's Save Animated WEBP tests.

    python make_save_webp.py <ComfyUI folder>

Cases: a 3-frame lossy animation (quality 80, method 4: libwebp's WebPAnimEncoder, which SpawnDev.Codecs ports), a 3-frame lossless one (the default) and
1-frame lossy and lossless saves (Pillow's still path), plus the EXIF bytes alone for several metadata sets.
"""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, sys.argv[1])
from comfy.cli_args import args  # noqa: E402
args.cpu = True
import folder_paths  # noqa: E402
from comfy_api.latest._ui import ImageSaveHelper, FolderType  # noqa: E402

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "save_webp")
os.makedirs(HERE, exist_ok=True)
W, H = 48, 32


class Hidden:
    def __init__(self, prompt, extra):
        self.prompt, self.extra_pnginfo = prompt, extra


class Cls:
    hidden = None


def frames(n):
    y, x = np.mgrid[0:H, 0:W]
    out = []
    for k in range(n):
        rgb = np.stack([(x * 5 + k * 30) % 256, (y * 7 + k * 11) % 256, ((x * y) // 3 + k * 50) % 256], -1).astype(np.float32) / 255.0
        rgb[6:14, 4 + 10 * k:16 + 10 * k] = [0.95, 0.12, 0.10]
        out.append(rgb)
    return torch.from_numpy(np.stack(out))


PROMPT = {"3": {"class_type": "KSampler", "inputs": {"seed": 7, "text": "café \"quoted\""}}}
EXTRA = {"workflow": {"nodes": [1, 2, 3], "version": 0.4}, "other": "x"}

if __name__ == "__main__":
    folder_paths.set_output_directory(HERE)
    Cls.hidden = Hidden(PROMPT, EXTRA)
    cases = []
    # method: libwebp's 0 (ComfyUI's "fastest"), 4 ("default"), 6 ("slowest")
    for name, n, lossless, method in [("anim_lossy", 3, False, 4), ("anim_lossless", 3, True, 4), ("one_lossy", 1, False, 4), ("one_lossless", 1, True, 4),
                                      ("anim_lossy_fastest", 3, False, 0), ("anim_lossy_slowest", 3, False, 6)]:
        imgs = frames(n)
        r = ImageSaveHelper.save_animated_webp(imgs, name, FolderType.output, Cls, fps=6.0, lossless=lossless, quality=80, method=method)
        os.replace(os.path.join(HERE, r.filename), os.path.join(HERE, name + ".webp"))
        cases.append({"name": name, "frames": n, "lossless": lossless, "method": method})
    frames(3).numpy().astype("<f4").tofile(os.path.join(HERE, "frames.f32"))  # 3 x H x W x 3, little-endian float32
    # A real clip (Geordi 2026-12-08: long clips with blended sub-frames carry ALPH chunks the 48x32 one never did): the LTX t2v Example's first
    # five frames, 512x352, kept as an 8-bit PNG strip (ltx_frames.png, written by SpawnGen's LtxWebpFixtureTests); fed as (v + 0.5) / 255 so
    # ComfyUI's truncation gives back exactly those bytes.
    from PIL import Image
    strip = os.path.join(HERE, "ltx_frames.png")
    if os.path.exists(strip):
        px = np.asarray(Image.open(strip).convert("RGB"), dtype=np.float32).reshape(5, 352, 512, 3)
        ltx = torch.from_numpy((px + 0.5) / 255.0)
        for name, method in [("ltx_lossy_m4", 4), ("ltx_lossy_m0", 0)]:
            r = ImageSaveHelper.save_animated_webp(ltx, name, FolderType.output, Cls, fps=24.0, lossless=False, quality=90, method=method)
            os.replace(os.path.join(HERE, r.filename), os.path.join(HERE, name + ".webp"))
    exif = []
    for prompt, extra in [(PROMPT, EXTRA), (PROMPT, None), ({"1": {}}, {"a": 1}), ({"1": {"inputs": {"t": "odd"}}}, {"k1": "v", "k2": [1], "k3": {}})]:
        from PIL import Image
        Cls.hidden = Hidden(prompt, extra)
        b = ImageSaveHelper._create_webp_metadata(Image.new("RGB", (2, 2)), Cls).tobytes()
        meta = [["prompt", json.dumps(prompt)]] + [[k, json.dumps(v)] for k, v in (extra or {}).items()]
        exif.append({"metadata": meta, "hex": b.hex()})
    Cls.hidden = Hidden(PROMPT, EXTRA)
    with open(os.path.join(HERE, "cases.json"), "w") as fh:
        json.dump({"width": W, "height": H, "fps": 6.0, "prompt": json.dumps(PROMPT),
                   "extra": [[k, json.dumps(v)] for k, v in EXTRA.items()], "cases": cases, "exif": exif}, fh, indent=1)
    for f in sorted(os.listdir(HERE)):
        print(f, os.path.getsize(os.path.join(HERE, f)))
