"""Small PNG/JPEG helpers: colormaps + panel rendering (PIL only)."""
from __future__ import annotations

import base64
import io

import numpy as np
from PIL import Image

_LUTS: dict[str, np.ndarray] = {}


def _lut(name: str) -> np.ndarray:
    if name not in _LUTS:
        import matplotlib

        cmap = matplotlib.colormaps[name]
        lut = (cmap(np.linspace(0, 1, 256))[:, :3] * 255).astype(np.uint8)
        _LUTS[name] = lut
    return _LUTS[name]


def apply_lut(values: np.ndarray, lut_name: str) -> np.ndarray:
    v = np.clip(values, 0.0, 1.0)
    idx = (v * 255).astype(np.uint8)
    return _lut(lut_name)[idx]


def gray(values: np.ndarray) -> np.ndarray:
    v = np.clip(values, 0.0, 1.0)
    g = (v * 255).astype(np.uint8)
    return np.stack([g, g, g], axis=-1)


def overlay(ct: np.ndarray, pred: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """CT gray with liver=green / tumor=red translucent overlay."""
    base = gray(ct).astype(np.float32)
    out = base.copy()
    liver = pred == 1
    tumor = pred == 2
    green = np.array([40.0, 220.0, 80.0], dtype=np.float32)
    red = np.array([255.0, 40.0, 40.0], dtype=np.float32)
    out[liver] = (1 - alpha * 0.7) * out[liver] + (alpha * 0.7) * green
    out[tumor] = (1 - alpha) * out[tumor] + alpha * red
    return np.clip(out, 0, 255).astype(np.uint8)


def heat_on_ct(ct: np.ndarray, heat: np.ndarray, lut: str = "jet", alpha: float = 0.6) -> np.ndarray:
    base = gray(ct).astype(np.float32)
    colored = apply_lut(heat, lut).astype(np.float32)
    w = (np.clip(heat, 0, 1) * alpha)[..., None]
    return np.clip((1 - w) * base + w * colored, 0, 255).astype(np.uint8)


def overlay_gt(ct: np.ndarray, gt: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """CT with ground-truth liver=green / tumor=red overlay."""
    return overlay(ct, gt.astype(np.uint8), alpha)


def diff_tumor(ct: np.ndarray, pred: np.ndarray, gt: np.ndarray, alpha: float = 0.6) -> np.ndarray:
    """CT with tumor prediction-vs-GT difference: green=match, red=false positive, yellow=missed."""
    base = gray(ct).astype(np.float32)
    out = base.copy()
    p = pred == 2
    g = gt == 2
    layers = [
        (p & g, np.array([50.0, 200.0, 90.0], np.float32)),    # true positive
        (p & ~g, np.array([245.0, 60.0, 60.0], np.float32)),   # false positive
        (g & ~p, np.array([250.0, 205.0, 60.0], np.float32)),  # false negative
    ]
    for mask, color in layers:
        out[mask] = (1 - alpha) * out[mask] + alpha * color
    return np.clip(out, 0, 255).astype(np.uint8)


def to_jpeg_b64(rgb: np.ndarray, width: int = 192) -> str:
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if img.width != width:
        img = img.resize((width, max(1, int(img.height * width / img.width))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=72)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def to_png_bytes(rgb: np.ndarray, width: int = 512) -> bytes:
    img = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    if img.width != width:
        img = img.resize((width, max(1, int(img.height * width / img.width))), Image.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def patch_previews(ct_slice: np.ndarray, prob_slice: np.ndarray, pred_slice: np.ndarray,
                   mode: str) -> dict[str, str]:
    """Live side-by-side previews for one patch centre slice."""
    if mode == "stage1":
        return {
            "ct": to_jpeg_b64(gray(ct_slice)),
            "prob": to_jpeg_b64(heat_on_ct(ct_slice, prob_slice, "viridis", 0.75)),
            "pred": to_jpeg_b64(overlay(ct_slice, (pred_slice > 0.5).astype(np.uint8) * 1)),
        }
    return {
        "ct": to_jpeg_b64(gray(ct_slice)),
        "prob": to_jpeg_b64(heat_on_ct(ct_slice, prob_slice, "jet", 0.8)),
        "pred": to_jpeg_b64(overlay(ct_slice, pred_slice.astype(np.uint8))),
    }
