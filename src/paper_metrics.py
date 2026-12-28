"""Paper-facing 3-D segmentation metrics with explicit empty-mask handling."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import ndimage


CLASSES = {"liver": 1, "tumor": 2}


def _surface(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    return mask & ~ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1), border_value=0)


def _ratio(numerator: float, denominator: float) -> float | None:
    return float(numerator / denominator) if denominator else None


def volume_metrics(prediction: np.ndarray, target: np.ndarray, spacing_xyz: tuple[float, float, float]) -> dict[str, Any]:
    """Compute per-class voxel and surface metrics on z-y-x arrays.

    ASD/HD95 use millimetres. RVD is signed (predicted - reference)/reference
    and is also reported as a percentage. If the reference is empty RVD is
    undefined; if either surface is empty ASD/HD95 are undefined (null).
    """
    prediction = np.asarray(prediction)
    target = np.asarray(target)
    if prediction.shape != target.shape or prediction.ndim != 3:
        raise ValueError(f"Expected matching 3-D arrays, got {prediction.shape} and {target.shape}")
    spacing_zyx = tuple(float(v) for v in reversed(spacing_xyz))
    if any(not math.isfinite(v) or v <= 0 for v in spacing_zyx):
        raise ValueError(f"Invalid voxel spacing: {spacing_xyz}")
    result: dict[str, Any] = {}
    for name, class_id in CLASSES.items():
        p = prediction == class_id
        y = target == class_id
        tp = int(np.count_nonzero(p & y))
        fp = int(np.count_nonzero(p & ~y))
        fn = int(np.count_nonzero(~p & y))
        tn = int(p.size - tp - fp - fn)
        p_count = tp + fp
        y_count = tp + fn
        denom = 2 * tp + fp + fn
        dice = 2 * tp / denom if denom else None
        iou = tp / (tp + fp + fn) if (tp + fp + fn) else None
        # Surface distances need only the joint foreground bounding box. Keep
        # one voxel of zero padding so erosion still sees the true exterior;
        # otherwise large air/background margins make each EDT needlessly
        # expensive for full CT volumes.
        foreground = p | y
        if foreground.any():
            coords = np.nonzero(foreground)
            lo = [max(int(axis.min()) - 1, 0) for axis in coords]
            hi = [min(int(axis.max()) + 2, prediction.shape[d]) for d, axis in enumerate(coords)]
            crop = tuple(slice(lo[d], hi[d]) for d in range(3))
            p_surface_input, y_surface_input = p[crop], y[crop]
        else:
            p_surface_input, y_surface_input = p, y
        surface_p, surface_y = _surface(p_surface_input), _surface(y_surface_input)
        if surface_p.any() and surface_y.any():
            to_y = ndimage.distance_transform_edt(~surface_y, sampling=spacing_zyx)
            to_p = ndimage.distance_transform_edt(~surface_p, sampling=spacing_zyx)
            distances = np.concatenate((to_y[surface_p], to_p[surface_y]))
            asd = float(distances.mean())
            hd95 = float(np.percentile(distances, 95))
            surface_status = "defined"
        else:
            asd = hd95 = None
            surface_status = "both_empty" if not surface_p.any() and not surface_y.any() else ("prediction_empty" if not surface_p.any() else "reference_empty")
        rvd = _ratio(p_count - y_count, y_count)
        result[name] = {
            "dice": float(dice) if dice is not None else None,
            "iou": float(iou) if iou is not None else None,
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "specificity": _ratio(tn, tn + fp),
            "asd_mm": asd,
            "hd95_mm": hd95,
            "rvd": rvd,
            "rvd_percent": 100.0 * rvd if rvd is not None else None,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "prediction_voxels": p_count,
            "reference_voxels": y_count,
            "surface_status": surface_status,
        }
    return result


def _mean_std(values: list[float]) -> dict[str, float | int | None]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"mean": None, "std": None, "n_defined": 0}
    return {
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean, ddof=1)) if len(clean) > 1 else 0.0,
        "n_defined": len(clean),
    }


def summarize_patients(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Return patient-macro means/SDs and pooled voxel metrics."""
    out: dict[str, Any] = {"patients": len(rows), "macro_patient_mean_sd": {}, "pooled_voxel_metrics": {}}
    for name in CLASSES:
        fields = ("dice", "iou", "precision", "recall", "specificity", "asd_mm", "hd95_mm", "rvd", "rvd_percent")
        out["macro_patient_mean_sd"][name] = {
            field: _mean_std([row["metrics"][name].get(field) for row in rows])
            for field in fields
        }
        totals = {key: sum(float(row["metrics"][name][key]) for row in rows) for key in ("tp", "fp", "fn", "tn", "prediction_voxels", "reference_voxels")}
        tp, fp, fn, tn = (totals[k] for k in ("tp", "fp", "fn", "tn"))
        rvd = _ratio(totals["prediction_voxels"] - totals["reference_voxels"], totals["reference_voxels"])
        out["pooled_voxel_metrics"][name] = {
            **totals,
            "dice": _ratio(2 * tp, 2 * tp + fp + fn),
            "iou": _ratio(tp, tp + fp + fn),
            "precision": _ratio(tp, tp + fp),
            "recall": _ratio(tp, tp + fn),
            "specificity": _ratio(tn, tn + fp),
            "rvd": rvd,
            "rvd_percent": 100.0 * rvd if rvd is not None else None,
            "asd_mm_patient_macro": _mean_std([row["metrics"][name].get("asd_mm") for row in rows]),
            "hd95_mm_patient_macro": _mean_std([row["metrics"][name].get("hd95_mm") for row in rows]),
        }
    for group in ("small_lt_15mm", "medium_15_to_40mm", "large_gt_40mm"):
        entries = [row.get("lesion_size_metrics", {}).get(group, {}) for row in rows]
        n = sum(int(e.get("lesions", 0)) for e in entries)
        if n:
            recall_hits = sum(float(e.get("detection_recall") or 0.0) * int(e.get("lesions", 0)) for e in entries)
            local_dice = sum(float(e.get("local_dice") or 0.0) * int(e.get("lesions", 0)) for e in entries)
            out.setdefault("lesion_size_metrics", {})[group] = {"lesions": n, "detection_recall": recall_hits / n, "local_dice": local_dice / n}
        else:
            out.setdefault("lesion_size_metrics", {})[group] = {"lesions": 0, "detection_recall": None, "local_dice": None}
    return out
