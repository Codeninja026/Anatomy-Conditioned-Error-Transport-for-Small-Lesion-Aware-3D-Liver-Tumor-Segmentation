"""Two-stage cascade inference with live per-patch callbacks.

Stage 1: plain 3D U-Net (base 16) liver+tumor union localizer, patch 16x128x128.
Stage 2: ACET-Net (base 32, seed44 "full"), patch 32x128x128, run only inside
         the Stage-1 ROI box (threshold 0.05, 50 mm pad by default — same
         protocol as src/generate_rois.py in the parent project).
Both stages use 1/2-patch stride + Gaussian importance blending, matching
src/volume_eval.py. Arrays are canonical (D, H, W) = (z, y, x).
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from imaging import patch_previews
from model_def import get_model

APP_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_DIR = APP_ROOT / "weights"

STAGE1_WEIGHTS = WEIGHTS_DIR / "stage1_unet16.pt"
STAGE2_WEIGHTS = WEIGHTS_DIR / "stage2_acet_seed44.pt"
STAGE1_PATCH = (16, 128, 128)
STAGE2_PATCH = (32, 128, 128)


def _axis_starts(length: int, size: int, step: int) -> list[int]:
    if length <= size:
        return [0]
    vals = list(range(0, length - size + 1, step))
    if vals[-1] != length - size:
        vals.append(length - size)
    return vals


def _gaussian_weight(shape: tuple[int, int, int]) -> np.ndarray:
    axes = []
    for size in shape:
        center = (size - 1) / 2.0
        sigma = max(size * 0.125, 1.0)
        axis = np.arange(size, dtype=np.float32)
        axes.append(np.exp(-0.5 * ((axis - center) / sigma) ** 2))
    w = axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]
    return (w / w.max()).clip(min=1e-4)


def _load_model(weights: Path, base: int, arch: str, device: torch.device) -> torch.nn.Module:
    model = get_model(1, base, arch)
    ckpt = torch.load(weights, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


class CascadePredictor:
    def __init__(self, device: str | None = None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self._stage1: torch.nn.Module | None = None
        self._stage2: torch.nn.Module | None = None

    # ------------------------------------------------------------- models
    def models_info(self) -> dict:
        return {
            "device": str(self.device),
            "cuda_available": bool(torch.cuda.is_available()),
            "stage1": "3D U-Net base16 (union liver localizer)",
            "stage2": "ACET-Net base32 seed44 full (liver+tumor)",
            "stage1_loaded": self._stage1 is not None,
            "stage2_loaded": self._stage2 is not None,
        }

    def _ensure_models(self) -> None:
        if self._stage1 is None:
            self._stage1 = _load_model(STAGE1_WEIGHTS, 16, "unet", self.device)
        if self._stage2 is None:
            self._stage2 = _load_model(STAGE2_WEIGHTS, 32, "acet", self.device)

    # ------------------------------------------------------------- patches
    @staticmethod
    def _starts(shape_zyx: tuple[int, int, int], patch: tuple[int, int, int],
                origin: tuple[int, int, int] = (0, 0, 0)) -> list[tuple[int, int, int]]:
        pd, ph, pw = patch
        sd, sh, sw = (max(pd // 2, 1), max(ph // 2, 1), max(pw // 2, 1))
        return [(origin[0] + z, origin[1] + y, origin[2] + x)
                for z in _axis_starts(shape_zyx[0], pd, sd)
                for y in _axis_starts(shape_zyx[1], ph, sh)
                for x in _axis_starts(shape_zyx[2], pw, sw)]

    def _forward_prob(self, model: torch.nn.Module, patch_np: np.ndarray,
                      tta: bool = False) -> np.ndarray:
        """patch_np: (pd,ph,pw) -> (3,pd,ph,pw) softmax probabilities."""
        x = torch.from_numpy(patch_np[None, None].astype(np.float32)).to(self.device)
        with torch.no_grad():
            if self.device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    out = model(x)
            else:
                out = model(x)
            logits = out["logits"].float()
            if tta:
                probs = [logits.softmax(1)]
                for dims in ((3,), (4,), (3, 4)):
                    xa = torch.flip(x, dims=dims)
                    la = model(xa)["logits"].float()
                    probs.append(torch.flip(la, dims=dims).softmax(1))
                return torch.stack(probs).mean(0)[0].cpu().numpy()
            return logits.softmax(1)[0].cpu().numpy()

    def _run_patches(self, model: torch.nn.Module, vol_zyx: np.ndarray,
                     patch: tuple[int, int, int], region_shape: tuple[int, int, int],
                     origin: tuple[int, int, int], union: bool, tta: bool,
                     callback: Callable[[dict], None] | None,
                     stage_label: str, started: float) -> np.ndarray:
        """Gaussian-blended probability volume for the given region."""
        pd_, ph_, pw_ = patch
        D, H, W = vol_zyx.shape
        weight = _gaussian_weight(patch)
        starts = self._starts(region_shape, patch, origin)
        total = len(starts)
        if union:
            acc = np.zeros((D, H, W), dtype=np.float32)
        else:
            # NOTE: do NOT seed background=1 here — it would also pollute the
            # inside-ROI blend. Outside-ROI background is filled after blending.
            acc = np.zeros((3, D, H, W), dtype=np.float32)
        wsum = np.zeros(region_shape, dtype=np.float32)
        oz, oy, ox = origin

        for idx, (z, y, x) in enumerate(starts):
            crop = vol_zyx[z:z + pd_, y:y + ph_, x:x + pw_]
            vd, vh, vw = crop.shape
            padded = np.pad(crop, [(0, pd_ - vd), (0, ph_ - vh), (0, pw_ - vw)], mode="edge")
            prob = self._forward_prob(model, padded, tta=tta)  # (3,pd,ph,pw)
            prob_crop = prob[:, :vd, :vh, :vw]
            wgt = weight[:vd, :vh, :vw]
            wz, wy, wx = z - oz, y - oy, x - ox
            if union:
                p = prob_crop[1:3].sum(axis=0)
                acc[z:z + vd, y:y + vh, x:x + vw] += p.astype(np.float32) * wgt
            else:
                acc[:, z:z + vd, y:y + vh, x:x + vw] += prob_crop.astype(np.float32) * wgt[None]
            wsum[wz:wz + vd, wy:wy + vh, wx:wx + vw] += wgt

            if callback is not None:
                cz, cy, cx = vd // 2, vh // 2, vw // 2
                ct_slice = padded[cz]
                if union:
                    prob_slice = prob_crop[1:3].sum(axis=0)[cz]
                    pred_slice = prob_crop.argmax(axis=0)[cz] > 0
                    previews = patch_previews(ct_slice, prob_slice,
                                              pred_slice.astype(np.uint8), "stage1")
                    stats = {"union_prob_mean": round(float(prob_slice.mean()), 4)}
                else:
                    prob_slice = prob_crop[2][cz]
                    pred_slice = prob_crop.argmax(axis=0)[cz]
                    previews = patch_previews(ct_slice, prob_slice, pred_slice, "stage2")
                    stats = {
                        "tumor_prob_mean": round(float(prob_slice.mean()), 4),
                        "tumor_prob_max": round(float(prob_slice.max()), 4),
                        "tumor_pixels_slice": int(np.count_nonzero(pred_slice == 2)),
                    }
                elapsed = time.time() - started
                eta = elapsed / max(idx + 1, 1) * (total - idx - 1)
                callback({
                    "type": "patch", "stage": stage_label, "idx": idx + 1,
                    "total": total, "start_zyx": [int(z), int(y), int(x)],
                    "patch_zyx": [int(pd_), int(ph_), int(pw_)],
                    "slice_z": int(z + cz),
                    "previews": previews, "stats": stats,
                    "elapsed_sec": round(elapsed, 2), "eta_sec": round(eta, 1),
                    "progress": round((idx + 1) / total, 4),
                })

        wfill = np.maximum(wsum, 1e-6)
        if union:
            # normalize only inside the region (wsum is region-shaped)
            region_view = acc[oz:oz + region_shape[0], oy:oy + region_shape[1], ox:ox + region_shape[2]]
            region_view /= wfill
            return acc
        region_view = acc[:, oz:oz + region_shape[0], oy:oy + region_shape[1], ox:ox + region_shape[2]]
        region_view /= wfill[None]
        # inside-ROI probabilities may sum slightly off 1 at borders — renormalize.
        s = region_view.sum(axis=0, keepdims=True)
        region_view /= np.maximum(s, 1e-6)
        region_copy = region_view.copy()  # view shares memory with acc — copy first
        # outside ROI: pure background probability
        acc[0] = 1.0
        acc[1] = 0.0
        acc[2] = 0.0
        acc[:, oz:oz + region_shape[0], oy:oy + region_shape[1], ox:ox + region_shape[2]] = region_copy
        return acc

    # ------------------------------------------------------------- cascade
    def predict(self, image_hwd: np.ndarray, spacing_xyz: tuple[float, float, float],
                roi_threshold: float = 0.05, pad_mm: float = 50.0,
                tta: bool = False,
                callback: Callable[[dict], None] | None = None) -> dict:
        """image_hwd: (256,256,D) normalized CT. Returns prob/pred/roi/timings."""
        self._ensure_models()
        t_all = time.time()
        vol = np.ascontiguousarray(image_hwd.transpose(2, 0, 1))  # (D,H,W) zyx
        D, H, W = vol.shape
        spacing_zyx = (spacing_xyz[2], spacing_xyz[1], spacing_xyz[0])
        timings: dict[str, float] = {}

        # ---- Stage 1
        t0 = time.time()
        if callback:
            callback({"type": "stage_start", "stage": "stage1",
                      "label": "Stage 1 · Liver localizer (3D U-Net)",
                      "patch_zyx": list(STAGE1_PATCH)})
        s1_prob = self._run_patches(
            self._stage1, vol, STAGE1_PATCH, (D, H, W), (0, 0, 0),
            union=True, tta=False, callback=callback,
            stage_label="stage1", started=t0)
        timings["stage1_sec"] = round(time.time() - t0, 2)
        if callback:
            callback({"type": "stage_done", "stage": "stage1",
                      "elapsed_sec": timings["stage1_sec"]})

        # ---- ROI box from Stage-1 union probability
        mask = s1_prob > float(roi_threshold)
        if not mask.any():
            roi_box = [0, 0, 0, D, H, W]
        else:
            coords = np.argwhere(mask)
            lo = coords.min(axis=0)
            hi = coords.max(axis=0) + 1
            pad = np.array([math.ceil(pad_mm / max(spacing_zyx[0], 1e-6)),
                            math.ceil(pad_mm / max(spacing_zyx[1], 1e-6)),
                            math.ceil(pad_mm / max(spacing_zyx[2], 1e-6))])
            lo2 = np.maximum(lo - pad, 0)
            hi2 = np.minimum(hi + pad, np.array([D, H, W]))
            roi_box = [int(v) for v in (*lo2, *hi2)]
        if callback:
            callback({"type": "roi", "roi_box_zyx": roi_box,
                      "roi_threshold": float(roi_threshold), "pad_mm": float(pad_mm)})

        # ---- Stage 2 inside ROI
        t0 = time.time()
        if callback:
            callback({"type": "stage_start", "stage": "stage2",
                      "label": "Stage 2 · ACET-Net tumor specialist",
                      "patch_zyx": list(STAGE2_PATCH), "tta": bool(tta)})
        rz, ry, rx = roi_box[0], roi_box[1], roi_box[2]
        region_shape = (roi_box[3] - rz, roi_box[4] - ry, roi_box[5] - rx)
        prob = self._run_patches(
            self._stage2, vol, STAGE2_PATCH, region_shape, (rz, ry, rx),
            union=False, tta=tta, callback=callback,
            stage_label="stage2", started=t0)
        timings["stage2_sec"] = round(time.time() - t0, 2)
        timings["total_sec"] = round(time.time() - t_all, 2)
        if callback:
            callback({"type": "stage_done", "stage": "stage2",
                      "elapsed_sec": timings["stage2_sec"]})

        pred = prob.argmax(axis=0).astype(np.uint8)
        return {
            "prob_zyx": prob, "pred_zyx": pred, "stage1_prob_zyx": s1_prob,
            "roi_box_zyx": roi_box, "timings": timings,
            "spacing_zyx": tuple(float(v) for v in spacing_zyx),
        }

    # ------------------------------------------------------------- Grad-CAM
    def gradcam_best_patch(self, image_hwd: np.ndarray, prob_zyx: np.ndarray) -> dict:
        """Tumor Grad-CAM (final decoder feature) on the most tumor-confident patch."""
        import torch.nn.functional as F

        self._ensure_models()
        model = self._stage2
        vol = np.ascontiguousarray(image_hwd.transpose(2, 0, 1))
        D, H, W = vol.shape
        tumor_prob = prob_zyx[2]
        flat = int(np.argmax(tumor_prob))
        cz, cy, cx = np.unravel_index(flat, tumor_prob.shape)
        pd_, ph_, pw_ = STAGE2_PATCH
        z0 = int(np.clip(cz - pd_ // 2, 0, max(D - pd_, 0)))
        y0 = int(np.clip(cy - ph_ // 2, 0, max(H - ph_, 0)))
        x0 = int(np.clip(cx - pw_ // 2, 0, max(W - pw_, 0)))
        crop = vol[z0:z0 + pd_, y0:y0 + ph_, x0:x0 + pw_]
        vd, vh, vw = crop.shape
        padded = np.pad(crop, [(0, pd_ - vd), (0, ph_ - vh), (0, pw_ - vw)], mode="edge")
        x = torch.from_numpy(padded[None, None].astype(np.float32)).to(self.device)

        activation: dict = {}

        def hook(_m, _i, out):
            out.retain_grad()
            activation["value"] = out

        handle = model.decoders[-1].register_forward_hook(hook)
        model.zero_grad(set_to_none=True)
        out = model(x)
        score = out["logits"][:, 2].mean()
        score.backward()
        feat = activation["value"]
        weights = feat.grad.mean(dim=(2, 3, 4), keepdim=True)
        cam = F.relu((weights * feat).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="trilinear", align_corners=False)
        cam = (cam / (cam.amax() + 1e-6))[0, 0].detach().cpu().numpy()
        handle.remove()
        model.zero_grad(set_to_none=True)
        return {
            "cam_zyx": cam.astype(np.float32),
            "patch_start_zyx": [z0, y0, x0],
            "patch_shape_zyx": [pd_, ph_, pw_],
            "valid_shape_zyx": [vd, vh, vw],
            "best_voxel_zyx": [int(cz), int(cy), int(cx)],
        }
