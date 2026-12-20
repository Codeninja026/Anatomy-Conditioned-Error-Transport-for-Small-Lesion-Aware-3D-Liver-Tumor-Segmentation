"""Label-free CT loading with the exact training preprocessing parity.

Training (src/data.py) does: resample z -> 1.5 mm, window_ct(-100..250 HU),
resize in-plane -> 256x256. This module reproduces that for a single uploaded
NIfTI without needing a ground-truth label file.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage

IMAGE_SIZE = 256
TARGET_Z_SPACING = 1.5
MAX_DEPTH = 640  # safety cap for extremely anisotropic uploads


def window_ct(x: np.ndarray, lo: float = -100.0, hi: float = 250.0) -> np.ndarray:
    x = np.clip(x, lo, hi)
    return (x - lo) / (hi - lo)


def _fit_xy(img: np.ndarray, size: int) -> np.ndarray:
    """img: (A, B, D) -> exactly (size, size, D), centre crop/pad if needed."""
    a, b, d = img.shape
    if (a, b) == (size, size):
        return img
    out = np.zeros((size, size, d), dtype=img.dtype)
    ya0, yb0 = max(a // 2 - size // 2, 0), max(b // 2 - size // 2, 0)
    za0, zb0 = max(size // 2 - a // 2, 0), max(size // 2 - b // 2, 0)
    h = min(size, a)
    w = min(size, b)
    out[za0:za0 + h, zb0:zb0 + w, :] = img[ya0:ya0 + h, yb0:yb0 + w, :]
    return out


def load_ct(path: str | Path) -> dict:
    """Load one CT NIfTI.

    Returns dict with:
      image: float32 (256, 256, D) window-normalized (cache layout HxWxD)
      spacing_xyz: (sx, sy, sz) in mm after resampling
      original_shape / original_spacing for reporting
    """
    nii = nib.load(str(path))
    data = np.asarray(nii.get_fdata(dtype=np.float32))
    if data.ndim == 4:  # squeeze trailing singleton/channel dims
        data = data[..., 0] if data.shape[-1] <= 4 else data[:, :, :, 0]
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D CT volume, got shape {data.shape}")
    original_shape = tuple(int(v) for v in data.shape)
    zooms = [float(v) for v in nii.header.get_zooms()[:3]]
    spacing = [v if (v and np.isfinite(v) and v > 0) else 1.0 for v in zooms]
    if len(spacing) < 3:
        spacing += [TARGET_Z_SPACING] * (3 - len(spacing))

    # --- z resampling to 1.5 mm (same target as training) ---
    sz = spacing[2]
    if abs(sz - TARGET_Z_SPACING) > 1e-3:
        factor = sz / TARGET_Z_SPACING
        new_depth = int(round(data.shape[2] * factor))
        if new_depth > MAX_DEPTH:  # cap pathological uploads
            factor = MAX_DEPTH / max(data.shape[2], 1)
            new_depth = MAX_DEPTH
        if new_depth >= 1 and abs(factor - 1.0) > 1e-3:
            data = ndimage.zoom(data, (1.0, 1.0, factor), order=1)
            sz = spacing[2] / factor if factor else TARGET_Z_SPACING

    # --- windowing + in-plane resize (training parity) ---
    data = window_ct(data)
    a, b, _ = data.shape
    if (a, b) != (IMAGE_SIZE, IMAGE_SIZE):
        data = ndimage.zoom(data, (IMAGE_SIZE / a, IMAGE_SIZE / b, 1.0), order=1)
        data = _fit_xy(data, IMAGE_SIZE)
    data = np.ascontiguousarray(data, dtype=np.float32)

    # spacing after in-plane resize (mirrors src/data.py:135)
    spacing_xyz = (spacing[0] * original_shape[0] / IMAGE_SIZE,
                   spacing[1] * original_shape[1] / IMAGE_SIZE,
                   float(sz))
    return {
        "image": data,
        "spacing_xyz": tuple(float(v) for v in spacing_xyz),
        "original_shape": original_shape,
        "original_spacing": tuple(float(v) for v in spacing),
    }


def load_gt_mask(path: str | Path, target_shape_hwd: tuple[int, int, int]) -> np.ndarray:
    """Load an optional ground-truth mask and align it to the CT grid."""
    nii = nib.load(str(path))
    data = np.asarray(nii.get_fdata(dtype=np.float32))
    if data.ndim == 4:
        data = data[..., 0]
    if data.ndim != 3:
        raise ValueError(f"Expected a 3D GT mask, got shape {data.shape}")
    th, tw, td = target_shape_hwd
    a, b, d = data.shape
    if (a, b, d) != (th, tw, td):
        zoom_factors = (th / a, tw / b, td / d)
        data = ndimage.zoom(data, zoom_factors, order=0)
        # centre-fit to exact shape
        out = np.zeros((th, tw, td), dtype=np.float32)
        h, w, dd = min(th, data.shape[0]), min(tw, data.shape[1]), min(td, data.shape[2])
        out[:h, :w, :dd] = data[:h, :w, :dd]
        data = out
    return np.clip(np.round(data), 0, 2).astype(np.uint8)
