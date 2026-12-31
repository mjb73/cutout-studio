"""PixelMatte (PRX-7B) hair/edge matte worker.

Runs standalone in the ComfyUI venv (torch + cv2 + the RMBG node's vendored pipeline), because
ComfyUI-RMBG's node calls the pipeline with refine=True which tries a full-frame refiner conv and
OOMs on anything above ~10 MP. Here the main model produces the base alpha at its working size and
the High-Pass Refiner is applied tile by tile at the source's own resolution, with a halo wider
than its receptive field (39 px), then the global blur term once at full size.

Invoked as:  python pixelmatte_worker.py <job.json>
job.json: {"source": png, "mask": grayscale png (white = subject), "out": alpha png,
           "tightness": 1.0 (passthrough; the panel applies it after), "seed": 42}
Prints one JSON line: {"ok": true, "size": [w,h], "base_s":..., "refine_s":..., "soft_px":...}
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

RMBG = os.environ.get("CUTOUT_RMBG_DIR",
                      os.path.expanduser("~/comfy/ComfyUI/custom_nodes/ComfyUI-RMBG"))
CKPT = os.environ.get("CUTOUT_PIXELMATTE_DIR",
                      os.path.expanduser("~/comfy/ComfyUI/models/RMBG/PixelMatte/PRX-7B"))
sys.path.insert(0, os.path.join(RMBG, "models"))
os.chdir(os.path.join(RMBG, "models"))
from pixelmatte.pipeline import PixelMattePipeline  # noqa: E402


def _morph(m, radius, kind):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    img8 = (m.astype(np.uint8) * 255)
    out = cv2.dilate(img8, k) if kind == "max" else cv2.erode(img8, k)
    return out > 127


def main(job_path: str) -> int:
    with open(job_path, encoding="utf-8") as fh:
        job = json.load(fh)
    src_path, mask_path, out_path = job["source"], job["mask"], job["out"]
    seed = int(job.get("seed", 42))

    img = Image.open(src_path).convert("RGB")
    W, H = img.size
    mask_im = Image.open(mask_path).convert("L")
    if mask_im.size != (W, H):
        mask_im = mask_im.resize((W, H), Image.NEAREST)
    m = np.asarray(mask_im) > 127
    if not m.any():
        raise RuntimeError("mask is empty — nothing to matte")

    # Trimap radii scaled to the picture's width: 24/40 px on a 5120 px document.
    scale = W / 5120.0
    r_core = max(3, int(round(24 * max(scale, 0.25))))
    r_band = max(5, int(round(40 * max(scale, 0.25))))
    core = _morph(m, r_core, "min")
    band = _morph(m, r_band, "max")
    tri = np.zeros(m.shape, np.uint8)
    tri[band] = 128
    tri[core] = 255

    t0 = time.time()
    pipe = PixelMattePipeline.from_single_file(
        os.path.join(CKPT, "model.safetensors"), device="cuda", low_vram=True,
        config_path=os.path.join(CKPT, "config.json"))
    t_load = time.time() - t0

    t = time.time()
    alpha0 = np.asarray(pipe(img, tri, seed=seed, refine=False, layer_shift=True), dtype=np.float32)
    alpha0 = alpha0.reshape(alpha0.shape[-2], alpha0.shape[-1])
    base_s = time.time() - t

    # High-Pass Refiner at full resolution, in tiles with a halo wider than its 39 px field.
    ref = pipe.refiner
    pipe.release()
    ref.to("cuda").eval()
    rgb_full = torch.from_numpy(np.asarray(img).copy()).to("cuda").permute(2, 0, 1)[None].float() / 255 * 2 - 1
    tri_t = torch.from_numpy(tri.copy()).to("cuda")
    sign = ((tri_t == 255).float() - (tri_t == 0).float())[None, None]
    alpha_t = torch.from_numpy(alpha0.astype(np.float32)).to("cuda")[None, None]
    unknown = (sign == 0).float()
    TILE, HALO = 1024, 48
    d_full = torch.zeros((H, W), dtype=torch.float32, device="cuda")
    t = time.time()
    for iy in range((H + TILE - 1) // TILE):
        for ix in range((W + TILE - 1) // TILE):
            y0, x0 = iy * TILE, ix * TILE
            y1, x1 = min(H, y0 + TILE), min(W, x0 + TILE)
            py0, px0 = max(0, y0 - HALO), max(0, x0 - HALO)
            py1, px1 = min(H, y1 + HALO), min(W, x1 + HALO)
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                d = ref.residual(
                    rgb_full[:, :, py0:py1, px0:px1].contiguous(memory_format=torch.channels_last),
                    sign[:, :, py0:py1, px0:px1],
                    alpha_t[:, :, py0:py1, px0:px1])
            d_full[y0:y1, x0:x1] = d[0, 0, y0 - py0:y0 - py0 + (y1 - y0),
                                      x0 - px0:x0 - px0 + (x1 - x0)].float()
    refine_s = time.time() - t

    t = time.time()
    k = ref.kernel.to("cuda")
    r = k.numel() // 2
    un = unknown
    num = F.conv2d(F.conv2d(un * d_full, k.view(1, 1, 1, -1), padding=(0, r)),
                   k.view(1, 1, -1, 1), padding=(r, 0))
    den = F.conv2d(F.conv2d(un, k.view(1, 1, 1, -1), padding=(0, r)),
                   k.view(1, 1, -1, 1), padding=(r, 0))
    d_adj = d_full - num / den.clamp_min(1e-3)
    out = (alpha_t[0, 0] + un[0, 0] * d_adj).clamp(0, 1)
    out = torch.where(tri_t == 0, torch.zeros_like(out), out)
    out = torch.where(tri_t == 255, torch.ones_like(out), out)
    alpha = out.float().cpu().numpy()
    alpha = alpha.reshape(H, W).astype(np.float32)   # un[0,0] * d_adj broadcasts to (1,1,H,W)
    blur_s = time.time() - t
    del pipe, ref, rgb_full, alpha_t, d_full, out, un, tri_t, sign
    torch.cuda.empty_cache()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray((np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8), "L").save(out_path)
    print(json.dumps({"ok": True, "size": [W, H], "load_s": round(t_load, 1),
                      "base_s": round(base_s, 1), "refine_s": round(refine_s, 1),
                      "blur_s": round(blur_s, 1),
                      "soft_px": int(((alpha > 0.03) & (alpha < 0.97)).sum()),
                      "opaque_px": int((alpha >= 0.97).sum())}), flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(json.dumps({"ok": False, "error": "usage: pixelmatte_worker.py <job.json>"}))
        sys.exit(2)
    try:
        sys.exit(main(sys.argv[1]))
    except Exception as e:  # noqa: BLE001 - the caller reads the JSON error
        print(json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"}), flush=True)
        sys.exit(1)
