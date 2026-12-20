"""Per-scan report: volumes, confidence, lesions, recommendations.

Honesty rule: without a ground-truth mask there is NO Dice/IoU to report.
Default metrics are derived from predicted probabilities (confidence,
uncertainty, volumes, lesions). Dice/IoU/ASD/HD95 are computed only when the
user uploads a GT mask (research mode), using the same definitions as
src/paper_metrics.py in the parent project.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import ndimage


def _entropy(prob: np.ndarray) -> np.ndarray:
    p = np.clip(prob, 1e-6, 1.0)
    return -(p * np.log(p)).sum(axis=0) / math.log(3.0)  # normalized 0..1


def _size_group(diameter_mm: float) -> str:
    if diameter_mm < 15:
        return "small (<15 mm)"
    if diameter_mm <= 40:
        return "medium (15-40 mm)"
    return "large (>40 mm)"


def lesion_table(pred_zyx: np.ndarray, tumor_prob_zyx: np.ndarray,
                 spacing_zyx: tuple[float, float, float], max_rows: int = 20) -> list[dict]:
    mask = pred_zyx == 2
    if not mask.any():
        return []
    structure = ndimage.generate_binary_structure(3, 2)
    labels, count = ndimage.label(mask, structure=structure)
    voxel_vol = float(np.prod(spacing_zyx))
    rows = []
    objects = ndimage.find_objects(labels)
    for lid, sl in enumerate(objects, start=1):
        if sl is None:
            continue
        region = labels[sl] == lid
        n = int(region.sum())
        if n == 0:
            continue
        vol_mm3 = n * voxel_vol
        diameter = 2.0 * (3.0 * vol_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0)
        coords = np.argwhere(region)
        centroid = coords.mean(axis=0) + np.array([s.start for s in sl])
        probs = tumor_prob_zyx[sl][region]
        rows.append({
            "lesion": lid,
            "voxels": n,
            "volume_ml": round(vol_mm3 / 1000.0, 3),
            "equiv_diameter_mm": round(float(diameter), 1),
            "size_group": _size_group(diameter),
            "centroid_zyx": [round(float(v), 1) for v in centroid],
            "bbox_zyx": [[int(s.start), int(s.stop - 1)] for s in sl],
            "mean_tumor_prob": round(float(probs.mean()), 3),
            "max_tumor_prob": round(float(probs.max()), 3),
        })
    rows.sort(key=lambda r: r["voxels"], reverse=True)
    return rows[:max_rows]


def gt_metrics(pred_zyx: np.ndarray, gt_zyx: np.ndarray,
               spacing_zyx: tuple[float, float, float]) -> dict:
    """Dice/IoU/precision/recall/specificity/ASD/HD95 per class (GT supplied)."""
    out: dict[str, dict] = {}
    for name, cid in (("liver", 1), ("tumor", 2)):
        p = pred_zyx == cid
        y = gt_zyx == cid
        tp = int(np.count_nonzero(p & y))
        fp = int(np.count_nonzero(p & ~y))
        fn = int(np.count_nonzero(~p & y))
        tn = int(p.size - tp - fp - fn)
        out[name] = {
            "dice": round(2 * tp / (2 * tp + fp + fn), 4) if (2 * tp + fp + fn) else None,
            "iou": round(tp / (tp + fp + fn), 4) if (tp + fp + fn) else None,
            "precision": round(tp / (tp + fp), 4) if (tp + fp) else None,
            "recall": round(tp / (tp + fn), 4) if (tp + fn) else None,
            "specificity": round(tn / (tn + fp), 4) if (tn + fp) else None,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        }
        # surface distances (mm) when both surfaces exist
        def surf(m):
            return m & ~ndimage.binary_erosion(m, structure=ndimage.generate_binary_structure(3, 1), border_value=0)

        sp, sy = surf(p), surf(y)
        if sp.any() and sy.any():
            to_y = ndimage.distance_transform_edt(~sy, sampling=spacing_zyx)
            to_p = ndimage.distance_transform_edt(~sp, sampling=spacing_zyx)
            dist = np.concatenate((to_y[sp], to_p[sy]))
            out[name]["asd_mm"] = round(float(dist.mean()), 2)
            out[name]["hd95_mm"] = round(float(np.percentile(dist, 95)), 2)
        else:
            out[name]["asd_mm"] = None
            out[name]["hd95_mm"] = None
    return out


def build_recommendation(metrics: dict, lesions: list[dict]) -> dict:
    """Explainable rule-based recommendation (NOT a clinical diagnosis)."""
    tumor_vol = metrics["tumor_volume_ml"]
    liver_vol = metrics["liver_volume_ml"]
    conf = metrics["confidence"]
    lines: list[str] = []
    priority = "routine"
    if tumor_vol <= 0 or not lesions:
        headline = "No tumor region detected by the model in this scan."
        lines.append(
            "The model found no voxels classified as tumor. This does not rule out a "
            "lesion — small or low-contrast tumors can be missed (your model's small-lesion "
            "recall is its weakest setting).")
        lines.append("Action: radiologist review of the liver if clinical suspicion exists; "
                     "no follow-up imaging is suggested by the model alone.")
    else:
        largest = lesions[0]
        burden = (100.0 * tumor_vol / liver_vol) if liver_vol > 0 else 0.0
        headline = (
            f"{len(lesions)} tumor lesion(s) detected; largest ≈ "
            f"{largest['equiv_diameter_mm']} mm ({largest['volume_ml']} mL), "
            f"total tumor burden ≈ {burden:.1f}% of predicted liver volume.")
        if largest["equiv_diameter_mm"] >= 20 or burden > 5:
            priority = "prompt review"
        elif largest["equiv_diameter_mm"] >= 10:
            priority = "near-term review"
        lines.append("Action: priority radiologist review of the flagged region(s) in the "
                     "slice viewer; correlate with history, labs and prior imaging.")
        if conf["mean_tumor_prob_in_tumor"] < 0.6:
            priority = "prompt review"
            lines.append(
                f"Mean model confidence inside the tumor is low "
                f"({conf['mean_tumor_prob_in_tumor']:.2f}) — treat the boundary as uncertain "
                f"and review the probability heatmap and uncertainty map before reporting.")
        if metrics["uncertainty"]["mean_entropy_in_foreground"] > 0.35:
            lines.append("Prediction uncertainty is elevated in the liver region; "
                         "second-reader review is advised.")
    if conf["max_tumor_prob"] > 0 and conf["max_tumor_prob"] < 0.5:
        lines.append("Maximum tumor probability is below 0.50 — findings are marginal; "
                     "consider the threshold sensitivity table in the report.")
    return {
        "headline": headline,
        "priority": priority,
        "points": lines,
        "disclaimer": (
            "Research demonstration only — not a medical diagnosis or treatment advice. "
            "All findings require confirmation by a qualified clinician/radiologist."),
    }


def build_report(*, pred_zyx: np.ndarray, prob_zyx: np.ndarray,
                 spacing_zyx: tuple[float, float, float],
                 stage1_prob_zyx: np.ndarray | None = None,
                 roi_box_zyx: list[int] | None = None,
                 threshold_mode: str = "argmax",
                 tumor_threshold: float | None = None,
                 gt_zyx: np.ndarray | None = None,
                 timings: dict | None = None,
                 models: dict | None = None) -> dict:
    voxel_vol_mm3 = float(np.prod(spacing_zyx))
    liver_n = int(np.count_nonzero(pred_zyx == 1))
    tumor_n = int(np.count_nonzero(pred_zyx == 2))
    liver_vol_ml = liver_n * voxel_vol_mm3 / 1000.0
    tumor_vol_ml = tumor_n * voxel_vol_mm3 / 1000.0

    tumor_prob = prob_zyx[2]
    liver_prob = prob_zyx[1]
    in_tumor = pred_zyx == 2
    in_liver = pred_zyx == 1
    fg = in_liver | in_tumor

    # entropy in z-chunks to bound memory
    ent_sum, ent_fg_sum, ent_fg_n = 0.0, 0.0, 0
    for z0 in range(0, prob_zyx.shape[1], 32):
        chunk = prob_zyx[:, z0:z0 + 32].astype(np.float32)
        ent = _entropy(chunk)
        ent_sum += float(ent.sum())
        fgc = fg[z0:z0 + 32]
        ent_fg_sum += float(ent[fgc].sum()) if fgc.any() else 0.0
        ent_fg_n += int(fgc.sum())
    total_vox = int(pred_zyx.size)

    max_prob = prob_zyx.max(axis=0)
    uncertain_fg = int(np.count_nonzero(fg & (max_prob < 0.70)))

    metrics = {
        "threshold_mode": threshold_mode,
        "tumor_threshold": tumor_threshold,
        "spacing_zyx_mm": [round(float(v), 4) for v in spacing_zyx],
        "voxel_volume_mm3": round(voxel_vol_mm3, 4),
        "liver_voxels": liver_n,
        "tumor_voxels": tumor_n,
        "liver_volume_ml": round(liver_vol_ml, 2),
        "tumor_volume_ml": round(tumor_vol_ml, 2),
        "tumor_burden_percent_of_liver": round(100.0 * tumor_vol_ml / liver_vol_ml, 2) if liver_vol_ml else 0.0,
        "confidence": {
            "mean_tumor_prob_in_tumor": round(float(tumor_prob[in_tumor].mean()), 3) if tumor_n else 0.0,
            "mean_liver_prob_in_liver": round(float(liver_prob[in_liver].mean()), 3) if liver_n else 0.0,
            "max_tumor_prob": round(float(tumor_prob.max()), 3),
            "mean_max_class_prob_in_foreground": round(float(max_prob[fg].mean()), 3) if fg.any() else 0.0,
        },
        "uncertainty": {
            "mean_entropy_normalized": round(ent_sum / max(total_vox, 1), 4),
            "mean_entropy_in_foreground": round(ent_fg_sum / max(ent_fg_n, 1), 4),
            "uncertain_foreground_voxels_maxprob_lt_0.70": uncertain_fg,
            "uncertain_foreground_percent": round(100.0 * uncertain_fg / max(int(fg.sum()), 1), 2),
        },
        "threshold_sensitivity_tumor_voxels": {
            str(t): int(np.count_nonzero(tumor_prob >= t)) for t in (0.3, 0.5, 0.7, 0.9)
        },
        "roi_box_zyx": roi_box_zyx,
    }
    lesions = lesion_table(pred_zyx, tumor_prob, spacing_zyx)
    report = {
        "metrics": metrics,
        "lesions": lesions,
        "lesion_count": int(ndimage.label(pred_zyx == 2,
                                           structure=ndimage.generate_binary_structure(3, 2))[1])
        if tumor_n else 0,
        "recommendation": build_recommendation(metrics, lesions),
        "timings_sec": timings or {},
        "models": models or {},
        "gt_metrics": gt_metrics(pred_zyx, gt_zyx, spacing_zyx) if gt_zyx is not None else None,
        "notes": (
            "Dice/IoU/ASD/HD95 require a ground-truth mask; without one this report shows "
            "probability-derived confidence, volumes and lesion statistics only."),
    }
    return report
