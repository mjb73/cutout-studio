"""Hair/edge matte: PixelMatte alpha + edge tightening + fringe colour propagation.

Shared by the Cutout tab ("Hair edge — PixelMatte" in matte mode) and the Finish macro's subject
mask. The heavy inference runs in pixelmatte_worker.py under the ComfyUI venv (torch + the
ComfyUI-RMBG vendored pipeline); everything here is numpy/PIL so the panel's own venv stays light.

Why the colour step is not the usual `(c - (1-a)b)/a`: on a backlit portrait the render's hair
edge carries a bright, out-of-focus veil that is *lighter* than the backdrop, so dividing by alpha
clips to white and leaves a pale halo on any dark backdrop. For every partially transparent pixel
the fringe colour is therefore propagated from the local solid hair (block means of the opaque
pixels), which keeps the strand alpha intact and makes the fringe read as hair.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import Optional

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
WORKER = os.path.join(HERE, "pixelmatte_worker.py")
COMFY_PY = os.environ.get("CUTOUT_COMFY_PYTHON",
                          os.path.expanduser("~/comfy/ComfyUI/venv/bin/python"))
MODEL_DIR = os.environ.get("CUTOUT_PIXELMATTE_DIR",
                           os.path.expanduser("~/comfy/ComfyUI/models/RMBG/PixelMatte/PRX-7B"))
WEIGHTS = os.path.join(MODEL_DIR, "model.safetensors")
CONFIG = os.path.join(MODEL_DIR, "config.json")

# Defaults the user settled on with the hair-edge trials: a gamma 1.8 skirt push with a 0.04 floor.
DEFAULT_TIGHTNESS = 1.8
DEFAULT_FLOOR = 0.04
MODEL_NAME = "pixelmatte_prx7b"


def available() -> bool:
    """True when the worker, the ComfyUI venv and the PRX-7B weights are all in place."""
    return (os.path.isfile(WORKER) and os.path.isfile(COMFY_PY)
            and os.path.isfile(WEIGHTS) and os.path.isfile(CONFIG))


def tighten_alpha(alpha: np.ndarray, tightness: float = DEFAULT_TIGHTNESS,
                  floor: float = DEFAULT_FLOOR) -> np.ndarray:
    """Push the low-alpha skirt down: floor below -> 0, then a gamma curve on what is left.

    The slider value (1.0..2.5) is mapped to a gamma so the ENDS are visibly apart:
    1.0 -> gamma 0.5 (loose: keeps the soft halo and every wisp), 1.8 -> 1.80 (the long-standing
    default, unchanged), 2.5 -> 2.94 (tight: thins the defocus veil hard). A higher gamma keeps the
    0.5..1 range nearly intact while thinning the faint veil, so wisps survive the tight end.
    """
    a = alpha.astype(np.float32)
    t = float(tightness if tightness else 1.0)
    f = max(0.0, min(0.5, float(floor or 0.0)))
    g = 0.5 + 1.625 * (t - 1.0)
    if abs(g - 1.0) < 1e-4 and f <= 0.0:
        return a
    a = np.clip((a - f) / (1.0 - f), 0.0, 1.0)
    if abs(g - 1.0) >= 1e-4:
        a = np.power(a, np.float32(g), dtype=np.float32)
    return a.astype(np.float32)


def _block_mean(vals: np.ndarray, weight: np.ndarray, block: int):
    h8, w8 = weight.shape[0] // block, weight.shape[1] // block
    if vals.ndim == 2:
        v = vals[:h8 * block, :w8 * block].reshape(h8, block, w8, block)
        w = weight[:h8 * block, :w8 * block].reshape(h8, block, w8, block)
        num = (v * w).sum(axis=(1, 3))
        den = w.sum(axis=(1, 3))
        return num / np.maximum(den, 1e-6), den
    v = vals[:h8 * block, :w8 * block].reshape(h8, block, w8, block, vals.shape[2])
    w = weight[:h8 * block, :w8 * block].reshape(h8, block, w8, block)
    num = (v * w[..., None]).sum(axis=(1, 3))
    den = w.sum(axis=(1, 3))
    return num / np.maximum(den, 1e-6)[..., None], den


def _fill_empty(low: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Blocks with no samples take the mean of their valid 4-neighbours, iteratively."""
    squeeze = low.ndim == 2
    out = low[..., None].copy() if squeeze else low.copy()
    valid = (den > 0).copy()
    for _ in range(400):
        if valid.all():
            break
        v = valid.astype(np.float32)
        s = np.zeros_like(out)
        c = np.zeros(v.shape, np.float32)
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            vs = np.roll(v, (dy, dx), (0, 1))
            os_ = np.roll(out, (dy, dx), (0, 1))
            if dy == 1:
                vs[0, :] = 0; os_[0, :] = 0
            if dy == -1:
                vs[-1, :] = 0; os_[-1, :] = 0
            if dx == 1:
                vs[:, 0] = 0; os_[:, 0] = 0
            if dx == -1:
                vs[:, -1] = 0; os_[:, -1] = 0
            s += os_ * vs[..., None]
            c += vs
        fill = (~valid) & (c > 0)
        if not fill.any():
            break
        out[fill] = s[fill] / c[fill][..., None]
        valid |= fill
    return out[..., 0] if squeeze else out


def propagate_fg_colour(rgb: np.ndarray, alpha: np.ndarray, block: int = 8,
                        opaque: float = 0.95, partial_hi: float = 0.995) -> np.ndarray:
    """Give every partially transparent pixel the colour of the nearby solid foreground.

    `rgb` is HxWx3 float 0..1. Opaque pixels keep their own colour; pixels with alpha <= 0.02
    become black (they are transparent anyway); everything between takes the local solid-foreground
    block mean, filled outward where a block has no solid pixels (e.g. far out in the fringe).
    """
    H, W = alpha.shape
    fgmask = (alpha >= opaque).astype(np.float32)
    fg_low, fg_den = _block_mean(rgb, fgmask, block)
    if not (fg_den > 0).any():
        return rgb.copy()
    fg_low = _fill_empty(fg_low, fg_den)

    def _up(arr):
        return np.dstack([
            np.asarray(Image.fromarray(arr[..., c].astype(np.float32), "F").resize((W, H),
                                                                                   Image.BILINEAR),
                        dtype=np.float32)
            for c in range(arr.shape[2])])

    fgp = _up(fg_low)
    out = rgb.copy()
    partial = (alpha > 0.02) & (alpha < partial_hi)
    out[partial] = fgp[partial]
    out[alpha <= 0.02] = 0.0
    return out


def run(src_path: str, mask: np.ndarray, out_png: str,
        tightness: float = DEFAULT_TIGHTNESS, floor: float = DEFAULT_FLOOR,
        timeout: float = 900.0) -> dict:
    """Compute the hair matte for `src_path` + binary `mask` and write an RGBA cut-out PNG.

    Returns the matte stats dict ({path, soft_px, opaque_px, matte_seconds, matte_model, ...}).
    """
    if not available():
        raise RuntimeError("PixelMatte is not installed (worker, ComfyUI venv or PRX-7B weights missing)")
    t0 = time.time()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hairmatte-") as tmp:
        mask_png = os.path.join(tmp, "mask.png")
        raw_alpha = os.path.join(tmp, "alpha.png")
        job_path = os.path.join(tmp, "job.json")
        m = np.asarray(mask) > 0
        Image.fromarray((m.astype(np.uint8) * 255), "L").save(mask_png)
        with open(job_path, "w", encoding="utf-8") as fh:
            json.dump({"source": src_path, "mask": mask_png, "out": raw_alpha, "seed": 42}, fh)

        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        env.pop("LD_LIBRARY_PATH", None)
        env["PYTHONUNBUFFERED"] = "1"
        try:
            proc = subprocess.run([COMFY_PY, "-u", WORKER, job_path], capture_output=True, text=True,
                                  timeout=timeout, env=env)
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(f"PixelMatte timed out after {int(timeout)} s") from e
        lines = [l.strip() for l in (proc.stdout or "").splitlines() if l.strip()]
        info = None
        for line in reversed(lines):
            if line.startswith("{"):
                try:
                    info = json.loads(line)
                    break
                except ValueError:
                    continue
        if proc.returncode != 0 or not info or not info.get("ok"):
            err = (info or {}).get("error") or (proc.stderr or "").strip()[-400:] or "worker failed"
            raise RuntimeError(f"PixelMatte failed: {err}")
        if not os.path.isfile(raw_alpha):
            raise RuntimeError("PixelMatte reported success but wrote no alpha")

        alpha = np.asarray(Image.open(raw_alpha).convert("L"), dtype=np.float32) / 255.0
        src_im = Image.open(src_path).convert("RGB")
        if alpha.shape != (src_im.height, src_im.width):
            alpha = np.asarray(Image.fromarray((alpha * 255 + 0.5).astype(np.uint8), "L").resize(
                src_im.size, Image.BICUBIC), dtype=np.float32) / 255.0
        alpha = tighten_alpha(alpha, tightness, floor)
        rgb = np.asarray(src_im, dtype=np.float32) / 255.0
        out_rgb = propagate_fg_colour(rgb, alpha)
        rgba = Image.fromarray((np.clip(out_rgb, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB").convert("RGBA")
        rgba.putalpha(Image.fromarray((np.clip(alpha, 0, 1) * 255 + 0.5).astype(np.uint8), "L"))
        rgba.save(out_png)

    return {"path": out_png, "width": rgba.width, "height": rgba.height,
            "soft_px": int(((alpha > 0.03) & (alpha < 0.97)).sum()),
            "opaque_px": int((alpha >= 0.97).sum()),
            "matte_seconds": round(time.time() - t0, 1),
            "matte_model": MODEL_NAME,
            "tightness": float(tightness), "floor": float(floor),
            "worker": {k: info.get(k) for k in ("load_s", "base_s", "refine_s", "blur_s")}}


if __name__ == "__main__":
    print(json.dumps({"available": available(), "weights": WEIGHTS, "python": COMFY_PY}))
