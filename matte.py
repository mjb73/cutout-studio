"""Hair-accurate alpha, computed here instead of delegated to PhotoCraft's feather-based refine.

BiRefNet-portrait (the ONNX matte rembg ships) gives a per-pixel alpha — real partially transparent
strands. On its own it ghosts the hair body, so the SAM3 mask provides a solid core and the matte is
only trusted in the rim band and on the strands outside it. Finally the edge colour is
decontaminated (the model's alpha keeps background colour in semi-transparent pixels, which looks
like a halo once composited).
"""
import json
import os
import time
import uuid

import numpy as np
import requests
from PIL import Image

MODEL = os.path.expanduser("~/.rembg/models/birefnet-portrait/birefnet-portrait.onnx")
V2_MODEL = "birefnet_v2_dis5k_bf16.safetensors"   # ComfyUI background_removal model
_session = None
_V2_RETRY_S = 60.0
_v2_state: dict = {}   # {"ok": bool, "host": str, "input_dir": str, "output_dir": str}


def _config() -> dict:
    try:
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _v2_backend() -> "dict | None":
    """The ComfyUI stack that answers AND lists the v2 matte model, or None.

    Checked once per process: the node's combo is rebuilt per request, so a stack that already
    knows the file answers immediately, and a stack without it (or not running) costs one probe.
    """
    # Positive answers are cached for the process; a failed probe is retried after a TTL so a
    # ComfyUI restart does not leave every later matte on the weaker ONNX fallback.
    if "ok" in _v2_state:
        if _v2_state["ok"] or (time.time() - _v2_state.get("at", 0.0)) < _V2_RETRY_S:
            return _v2_state if _v2_state["ok"] else None
    host, stack_dir = None, None
    for b in _config().get("backends") or []:
        if ":8188" in str(b.get("host", "")):
            host, stack_dir = b["host"].rstrip("/"), b.get("dir")
    if not host:
        host, stack_dir = "http://127.0.0.1:8188", "~/comfy/ComfyUI"
    try:
        r = requests.get(f"{host}/object_info/LoadBackgroundRemovalModel", timeout=5)
        opts = r.json()["LoadBackgroundRemovalModel"]["input"]["required"]["bg_removal_name"]
        opts = opts[-1].get("options", []) if isinstance(opts[-1], dict) else opts
        ok = r.status_code == 200 and V2_MODEL in opts
    except (requests.exceptions.RequestException, ValueError, KeyError, IndexError, TypeError):
        ok = False
    _v2_state.update({"ok": ok, "at": time.time(), "host": host,
                      "input_dir": os.path.expanduser(os.path.join(stack_dir or "", "input")),
                      "output_dir": os.path.expanduser(os.path.join(stack_dir or "", "output"))})
    return _v2_state if ok else None


def _v2_alpha(img: Image.Image, size: int = 1024) -> "np.ndarray | None":
    """BiRefNet v2 DIS5K through ComfyUI's RemoveBackground -> MaskToImage -> SaveImage.

    Returns the raw sigmoid alpha at the image's own resolution, or None to fall back to the ONNX
    portrait model (stack down, node missing, model not listed, or the job errored).
    """
    be = _v2_backend()
    if not be:
        return None
    tag = uuid.uuid4().hex[:10]
    src_name = f"matte_in_{tag}.png"
    src_path = os.path.join(be["input_dir"], src_name)
    try:
        os.makedirs(be["input_dir"], exist_ok=True)
        img.convert("RGB").save(src_path)
        wf = {
            "1": {"class_type": "LoadImage", "inputs": {"image": src_name}},
            "2": {"class_type": "LoadBackgroundRemovalModel", "inputs": {"bg_removal_name": V2_MODEL}},
            "3": {"class_type": "RemoveBackground",
                  "inputs": {"image": ["1", 0], "bg_removal_model": ["2", 0],
                             "resolution": int(size)}},
            "4": {"class_type": "MaskToImage", "inputs": {"mask": ["3", 0]}},
            "5": {"class_type": "SaveImage", "inputs": {"images": ["4", 0],
                                                        "filename_prefix": f"matte_{tag}"}},
        }
        r = requests.post(f"{be['host']}/prompt", json={"prompt": wf}, timeout=30)
        if r.status_code != 200:
            return None
        prompt_id = r.json()["prompt_id"]
        path = None
        deadline = time.time() + 60
        while time.time() < deadline and path is None:
            h = requests.get(f"{be['host']}/history/{prompt_id}", timeout=15).json()
            if prompt_id in h:
                entry = h[prompt_id]
                if entry.get("status", {}).get("status_str") == "error":
                    return None
                for out in (entry.get("outputs") or {}).values():
                    for im in out.get("images") or []:
                        if str(im.get("filename", "")).startswith(f"matte_{tag}"):
                            p = os.path.join(be["output_dir"], im.get("subfolder") or "", im["filename"])
                            if os.path.isfile(p):
                                path = p
                if not path and entry.get("outputs"):
                    break
            if path is None:
                time.sleep(0.2)
        if path is None:
            return None
        a = np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0
        try:
            os.remove(path)
        except OSError:
            pass
        return a
    except (requests.exceptions.RequestException, OSError, ValueError, KeyError):
        return None
    finally:
        try:
            os.remove(src_path)
        except OSError:
            pass


def _load():
    global _session
    if _session is None:
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 0
        _session = ort.InferenceSession(MODEL, sess_options=opts,
                                         providers=["CPUExecutionProvider"])
    return _session


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def raw_alpha(img: Image.Image, size: int = 1024) -> np.ndarray:
    """The model's own alpha for an RGB image, at the image's own resolution.

    BiRefNet v2 DIS5K via ComfyUI first (0.25 s on GPU, ~2x stronger strand alpha and half the
    background haze of the portrait model); the ONNX BiRefNet-portrait session is the fallback
    when that stack is down or has no v2 model. Both return raw sigmoid alpha 0..1.
    """
    a = _v2_alpha(img, size)
    if a is not None and a.shape[:2] == (img.size[1], img.size[0]):
        return a.astype(np.float32)
    s = _load()
    w, h = img.size
    small = img.convert("RGB").resize((size, size), Image.BILINEAR)
    x = np.asarray(small, dtype=np.float32) / 255.0
    x = (x - 0.5) / 1.0
    x = x.transpose(2, 0, 1)[None, ...]
    name = s.get_inputs()[0].name
    out = s.run(None, {name: x})[0]
    a = np.asarray(out, dtype=np.float32)
    a = a.reshape(a.shape[-2], a.shape[-1]) if a.ndim == 4 else a.reshape(a.shape[-2:])
    a = _sigmoid(a)
    a = (a - a.min()) / max(a.max() - a.min(), 1e-6)
    return np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR),
                      dtype=np.float32) / 255.0


def _erode(m: np.ndarray, r: int) -> np.ndarray:
    out = m.copy()
    for _ in range(r):
        e = out.copy()
        e[1:, :] &= out[:-1, :]
        e[:-1, :] &= out[1:, :]
        e[:, 1:] &= out[:, :-1]
        e[:, :-1] &= out[:, 1:]
        e[0, :] = False
        e[-1, :] = False
        e[:, 0] = False
        e[:, -1] = False
        out = e
    return out


def _blur(a: np.ndarray, r: int) -> np.ndarray:
    if r < 1:
        return a
    pad = np.pad(a, r, mode="edge")
    acc = np.zeros_like(a)
    n = 0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            acc += pad[r + dy:r + dy + a.shape[0], r + dx:r + dx + a.shape[1]]
            n += 1
    return acc / n


def compose(img: Image.Image, mask: np.ndarray, core_erode: int = 6,
            rim_scale: bool = True, outside_gain: float = 0.95,
            outside_floor: float = 0.08) -> dict:
    """alpha = 1 inside an eroded core, matte alpha in the rim, strand alpha outside the polygon.

    outside_floor is the matte value below which a pixel outside the polygon counts as background.
    v2 DIS5K's narrow edge puts the faintest real strands just under the old 0.15 cut, so 0.08.
    """
    t0 = time.time()
    matte = raw_alpha(img)
    t_alpha = time.time() - t0
    mask = mask.astype(bool)
    core = _erode(mask, core_erode)
    rim = mask & ~core

    alpha = np.zeros(mask.shape, np.float32)
    scale = 1.0
    if rim.any():
        hi = float(np.percentile(matte[rim], 90)) if rim_scale else 1.0
        scale = 1.0 / max(hi, 1e-3)
        alpha[rim] = np.clip(matte[rim] * scale, 0.0, 1.0)
    alpha[core] = 1.0
    out = (~mask) & (matte > outside_floor)
    alpha[out] = np.clip((matte[out] - outside_floor) / max(0.85 - outside_floor, 1e-3),
                         0.0, 1.0) * outside_gain
    # a half-pixel of smoothing stops the core edge from looking like a cut-out
    alpha = np.clip(_blur(alpha, 1), 0.0, 1.0)
    alpha[core] = np.maximum(alpha[core], 0.999)

    return {"alpha": alpha, "matte_seconds": round(t_alpha, 2), "rim_scale": round(scale, 3),
            "core_px": int(core.sum()), "rim_px": int(rim.sum()),
            "strand_px": int(out.sum()),
            "matte_model": V2_MODEL if _v2_state.get("ok") else os.path.basename(MODEL)}


def decontaminate(img: Image.Image, alpha: np.ndarray, bg_radius: int = 9,
                   floor: float = 0.06) -> Image.Image:
    """Remove background colour from partially transparent pixels (f = (c - (1-a)b) / a).

    Without this the strands keep the old background's colour and the result shows a halo the
    moment it is composited over anything else.
    """
    rgb = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    a = alpha[..., None]
    # background estimate: alpha-weighted local mean of the pixels that are certainly background
    bgmask = (alpha <= floor).astype(np.float32)
    num = np.zeros_like(rgb)
    den = np.zeros(alpha.shape, np.float32)
    r = bg_radius
    pad_rgb = np.pad(rgb, ((r, r), (r, r), (0, 0)), mode="edge")
    pad_w = np.pad(bgmask, r, mode="edge")
    for dy in range(-r, r + 1, 2):
        for dx in range(-r, r + 1, 2):
            num += pad_rgb[r + dy:r + dy + rgb.shape[0], r + dx:r + dx + rgb.shape[1]] * \
                pad_w[r + dy:r + dy + alpha.shape[0], r + dx:r + dx + alpha.shape[1]][..., None]
            den += pad_w[r + dy:r + dy + alpha.shape[0], r + dx:r + dx + alpha.shape[1]]
    bg = num / np.maximum(den, 1e-6)[..., None]
    out = rgb.copy()
    partial = (alpha > floor) & (alpha < 0.995)
    fg = (rgb - (1.0 - a) * bg) / np.maximum(a, 0.08)
    out[partial] = np.clip(fg[partial], 0.0, 1.0)
    return Image.fromarray((out * 255).astype(np.uint8))
