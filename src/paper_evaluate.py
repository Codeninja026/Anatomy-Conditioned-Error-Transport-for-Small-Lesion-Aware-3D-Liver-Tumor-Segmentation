"""Resumable, paper-facing evaluation of completed ACET seed runs.

This module is evaluation only: it loads each seed's validation-selected
best.pt, never trains, and keeps LiTS test and 3DIRCADb results separate.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shutil
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy import ndimage
from torch.profiler import ProfilerActivity, profile
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .config import Config
from .data import (
    Patient,
    PatientPatch3DDataset,
    discover_lits,
    discover_prepared_cohort,
    load_volume,
    make_splits,
    prepare_cache,
)
from .model import get_model
from .paper_metrics import summarize_patients, volume_metrics
from .utils import load_checkpoint
from .volume_eval import evaluate_volume_loader


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _atomic_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()})
    tmp.replace(path)


def _checkpoint_best_epoch(checkpoint_path: Path) -> int:
    raw = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return int(raw.get("epoch", 0))


def _tumor_size_info(target_zyx: np.ndarray, spacing_xyz: tuple[float, float, float]) -> dict[str, Any]:
    """Describe tumor burden by the largest GT lesion's equivalent-sphere diameter."""
    labels, count = ndimage.label(
        np.asarray(target_zyx) == 2,
        structure=ndimage.generate_binary_structure(3, 2),
    )
    voxel_volume_mm3 = float(np.prod(spacing_xyz))
    component_sizes = np.bincount(labels.ravel())[1:count + 1]
    diameters = [
        2.0 * (3.0 * float(voxels) * voxel_volume_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0)
        for voxels in component_sizes
    ]
    largest_mm = max(diameters, default=0.0)
    if largest_mm < 15.0:
        group = "small_lt_15mm"
        group_label = "Small (<15 mm)"
    elif largest_mm <= 40.0:
        group = "medium_15_to_40mm"
        group_label = "Medium (15–40 mm)"
    else:
        group = "large_gt_40mm"
        group_label = "Large (>40 mm)"
    return {
        "largest_gt_lesion_equivalent_sphere_diameter_mm": float(largest_mm),
        "largest_gt_lesion_size_group": group,
        "largest_gt_lesion_size_group_label": group_label,
        "gt_tumor_lesion_count": int(count),
        "gt_lesion_equivalent_diameters_mm": sorted((float(x) for x in diameters), reverse=True),
        "diameter_definition": "equivalent-sphere diameter from 3-D GT lesion voxel volume and physical voxel spacing",
    }


def _select_size_stratified_cases(
    patients: list[Patient], target_z_spacing: float, cache_root: Path, n_cases: int,
) -> list[dict[str, Any]]:
    """Choose cases by GT lesion size, without inspecting predictions."""
    groups = ("small_lt_15mm", "medium_15_to_40mm", "large_gt_40mm")
    candidates: dict[str, list[dict[str, Any]]] = {group: [] for group in groups}
    for patient in tqdm(patients, desc="Prepare size-stratified LiTS examples", unit="patient"):
        _, label, spacing = load_volume(patient, target_z_spacing, cache_root, 256)
        target_zyx = np.asarray(label).transpose(2, 0, 1)
        size = _tumor_size_info(target_zyx, spacing)
        if size["gt_tumor_lesion_count"]:
            candidates[size["largest_gt_lesion_size_group"]].append({
                "patient_id": patient.patient_id,
                **size,
            })

    # Round-robin by size, selecting at most two per category where possible.
    selected: list[dict[str, Any]] = []
    per_group_counts = {group: 0 for group in groups}
    while len(selected) < n_cases:
        added = False
        for group in groups:
            if per_group_counts[group] >= 2 or not candidates[group]:
                continue
            selected.append(candidates[group].pop(0))
            per_group_counts[group] += 1
            added = True
            if len(selected) >= n_cases:
                break
        if not added:
            # If a size band has too few cases, fill remaining slots by the
            # next available GT-positive cases, still in deterministic order.
            remaining = sorted(
                (item for rows in candidates.values() for item in rows),
                key=lambda item: item["patient_id"],
            )
            if not remaining:
                break
            selected.append(remaining[0])
            candidates[remaining[0]["largest_gt_lesion_size_group"]].remove(remaining[0])
    return selected


def _save_qualitative_case(
    output_dir: Path,
    patient_id: str,
    image_zyx: np.ndarray,
    prediction_zyx: np.ndarray,
    target_zyx: np.ndarray,
    spacing_xyz: tuple[float, float, float],
    size_info: dict[str, Any],
) -> dict[str, Any]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tumor_area = np.count_nonzero(target_zyx == 2, axis=(1, 2))
    slice_index = int(np.argmax(tumor_area)) if tumor_area.max(initial=0) else int(np.argmax(np.count_nonzero(target_zyx > 0, axis=(1, 2))))
    ct = image_zyx[slice_index]
    gt = target_zyx[slice_index]
    pred = prediction_zyx[slice_index]
    gt_tumor, pred_tumor = gt == 2, pred == 2
    tp = gt_tumor & pred_tumor
    fp = ~gt_tumor & pred_tumor
    fn = gt_tumor & ~pred_tumor
    error_rgb = np.zeros((*gt.shape, 3), dtype=np.float32)
    error_rgb[tp] = (1.0, 0.12, 0.12)   # red: true positive
    error_rgb[fp] = (0.12, 0.85, 0.20)  # green: false positive
    error_rgb[fn] = (0.12, 0.35, 1.0)   # blue: false negative

    out = output_dir / "individual"
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6), constrained_layout=True)
    axes[0].imshow(ct, cmap="gray", vmin=0, vmax=1)
    axes[0].set_title(f"CT | {patient_id} | axial z={slice_index}")
    axes[1].imshow(ct, cmap="gray", vmin=0, vmax=1)
    axes[1].imshow(np.ma.masked_where(gt == 0, gt), cmap="viridis", alpha=0.48, vmin=1, vmax=2, interpolation="nearest")
    axes[1].set_title("Reference mask")
    axes[2].imshow(ct, cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(np.ma.masked_where(pred == 0, pred), cmap="viridis", alpha=0.48, vmin=1, vmax=2, interpolation="nearest")
    axes[2].set_title("ACET prediction")
    axes[3].imshow(ct, cmap="gray", vmin=0, vmax=1)
    axes[3].imshow(error_rgb, alpha=0.82, interpolation="nearest")
    axes[3].set_title("Tumor TP red / FP green / FN blue")
    size_text = (
        f"Largest GT lesion: {size_info['largest_gt_lesion_equivalent_sphere_diameter_mm']:.1f} mm "
        f"(equivalent-sphere diameter) | {size_info['largest_gt_lesion_size_group_label']} | "
        f"{size_info['gt_tumor_lesion_count']} GT lesion(s)"
    )
    fig.suptitle(size_text, fontsize=11)
    for ax in axes:
        ax.axis("off")
    fig.savefig(out / f"{patient_id}.png", dpi=180)
    plt.close(fig)
    arrays = out / "arrays"
    arrays.mkdir(exist_ok=True)
    np.savez_compressed(
        arrays / f"{patient_id}.npz",
        ct=ct.astype(np.float16), gt=gt.astype(np.uint8), pred=pred.astype(np.uint8),
        slice_index=np.asarray(slice_index), spacing_xyz=np.asarray(spacing_xyz, dtype=np.float32),
        tumor_size_mm=np.asarray(size_info["largest_gt_lesion_equivalent_sphere_diameter_mm"], dtype=np.float32),
        tumor_size_group=np.asarray(size_info["largest_gt_lesion_size_group_label"]),
        tumor_lesion_count=np.asarray(size_info["gt_tumor_lesion_count"], dtype=np.int16),
    )
    return {
        **size_info,
        "patient_id": patient_id,
        "slice_index_zyx": slice_index,
        "slice_selection": "largest ground-truth tumor cross-section; if no tumor, largest foreground cross-section",
        "target_tumor_area_voxels": int(tumor_area[slice_index]),
        "image": str((out / f"{patient_id}.png").as_posix()),
    }


def _has_sized_qualitative_artifacts(output_dir: Path, patient_id: str) -> bool:
    """Return true only if both image and arrays include the new size annotation."""
    image_path = output_dir / "individual" / f"{patient_id}.png"
    array_path = output_dir / "individual" / "arrays" / f"{patient_id}.npz"
    if not image_path.is_file() or not array_path.is_file():
        return False
    try:
        with np.load(array_path) as data:
            return all(key in data for key in ("tumor_size_mm", "tumor_size_group", "tumor_lesion_count"))
    except Exception:
        return False


@torch.no_grad()
def _render_missing_qualitative_cases(
    *, model: torch.nn.Module, patients: list[Patient], selection_by_id: dict[str, dict[str, Any]],
    output_dir: Path, cfg: Config, cache_root: Path, device: torch.device, batch_size: int,
) -> None:
    """Re-infer only selected cases whose qualitative panels are not yet saved."""
    missing = [patient for patient in patients if not _has_sized_qualitative_artifacts(output_dir, patient.patient_id)]
    if not missing:
        return
    dataset = PatientPatch3DDataset(
        missing, (cfg.patch_depth, cfg.patch_height, cfg.patch_width), False,
        cfg.max_train_patches_per_patient, cfg.seed, cfg.target_z_spacing,
        cache_root, stride=(max(cfg.patch_depth // 2, 1), max(cfg.patch_height // 2, 1), max(cfg.patch_width // 2, 1)),
        roi_boxes={},
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    def save_panel(**volume):
        patient_id = volume["patient_id"]
        if patient_id not in selection_by_id:
            return
        info = _save_qualitative_case(
            output_dir, patient_id, volume["image"], volume["prediction"], volume["target"],
            volume["spacing_xyz"], selection_by_id[patient_id],
        )
        _write_json(output_dir / "individual" / f"{patient_id}.json", info)

    evaluate_volume_loader(
        model, loader, missing, (cfg.patch_depth, cfg.patch_height, cfg.patch_width),
        cfg.target_z_spacing, cache_root, device, tta=False, roi_boxes={}, volume_callback=save_panel,
    )


def _prune_unselected_qualitative_cases(output_dir: Path, selected_ids: list[str]) -> None:
    """Remove stale panels from older qualitative-selection versions."""
    keep = set(selected_ids)
    individual = output_dir / "individual"
    if not individual.is_dir():
        return
    for path in individual.iterdir():
        if path.is_file() and path.suffix.lower() in {".png", ".json"} and path.stem not in keep:
            path.unlink()
    arrays = individual / "arrays"
    if arrays.is_dir():
        for path in arrays.glob("*.npz"):
            if path.stem not in keep:
                path.unlink()


def _build_seed_grid(seed_dir: Path, patient_ids: list[str], seed: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    array_dir = seed_dir / "images" / "qualitative_test" / "individual" / "arrays"
    available = [pid for pid in patient_ids if (array_dir / f"{pid}.npz").is_file()]
    if not available:
        return
    fig, axes = plt.subplots(len(available), 4, figsize=(14, max(3.2 * len(available), 5)), squeeze=False, constrained_layout=True)
    for row, pid in enumerate(available):
        with np.load(array_dir / f"{pid}.npz") as data:
            ct, gt, pred = data["ct"].astype(np.float32), data["gt"], data["pred"]
            size_mm = float(data["tumor_size_mm"]) if "tumor_size_mm" in data else float("nan")
            size_group = str(data["tumor_size_group"]) if "tumor_size_group" in data else "size unavailable"
        axes[row, 0].imshow(ct, cmap="gray", vmin=0, vmax=1); axes[row, 0].set_ylabel(f"{pid}\n{size_mm:.1f} mm\n{size_group}", fontsize=8)
        axes[row, 1].imshow(ct, cmap="gray", vmin=0, vmax=1); axes[row, 1].imshow(np.ma.masked_where(gt == 0, gt), cmap="viridis", alpha=.5, vmin=1, vmax=2)
        axes[row, 2].imshow(ct, cmap="gray", vmin=0, vmax=1); axes[row, 2].imshow(np.ma.masked_where(pred == 0, pred), cmap="viridis", alpha=.5, vmin=1, vmax=2)
        gt_t, pred_t = gt == 2, pred == 2
        rgb = np.zeros((*gt.shape, 3), dtype=np.float32)
        rgb[gt_t & pred_t] = (1, .12, .12); rgb[~gt_t & pred_t] = (.12, .85, .2); rgb[gt_t & ~pred_t] = (.12, .35, 1)
        axes[row, 3].imshow(ct, cmap="gray", vmin=0, vmax=1); axes[row, 3].imshow(rgb, alpha=.82)
    titles = ("CT", "Ground truth", "ACET prediction", "TP red / FP green / FN blue")
    for col, title in enumerate(titles): axes[0, col].set_title(title)
    for ax in axes.ravel(): ax.set_xticks([]); ax.set_yticks([])
    out = seed_dir / "images" / "qualitative_test" / f"qualitative_grid_{len(available)}_cases.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)


def _load_rows(folder: Path) -> list[dict[str, Any]]:
    path = folder / "per_patient.json"
    if not path.is_file():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def _write_cohort_summary(folder: Path, cohort: str, mode: str, dataset_root: Path, rows: list[dict[str, Any]], elapsed: float) -> dict[str, Any]:
    summary = summarize_patients(rows)
    summary.update({
        "cohort": cohort,
        "condition": mode,
        "inference_seconds_total": float(elapsed),
        "inference_seconds_per_patient_mean": float(np.mean([r["inference_seconds"] for r in rows])) if rows else None,
        "inference_seconds_per_patient_median": float(np.median([r["inference_seconds"] for r in rows])) if rows else None,
        "dataset_root": str(dataset_root),
        "test_threshold": "argmax default; no threshold fitted on test/external cohort",
    })
    _write_json(folder / "summary.json", summary)
    _write_json(folder / "per_patient.json", rows)
    flat_rows = []
    for row in rows:
        flat = {k: v for k, v in row.items() if k not in ("metrics", "lesion_size_metrics", "metric_counts")}
        for cls, metrics in row.get("metrics", {}).items():
            flat.update({f"{cls}_{k}": v for k, v in metrics.items() if k not in ("surface_status",)})
        for cls, counts in row.get("metric_counts", {}).items():
            flat.update({f"{cls}_count_{k}": v for k, v in counts.items()})
        flat_rows.append(flat)
    _atomic_csv(folder / "per_patient.csv", flat_rows)
    return summary


def _run_cohort_condition(
    *, model: torch.nn.Module,
    patients: list[Patient], cfg: Config, device: torch.device,
    cohort: str, mode_name: str, tta: bool, cache_root: Path | None,
    out_dir: Path, dataset_root: Path, batch_size: int,
    visual_callback=None,
    volume_image_patient_ids: set[str] | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = {row["patient_id"]: row for row in _load_rows(out_dir)}
    per_patient = [existing[patient.patient_id] for patient in patients if patient.patient_id in existing]
    started_all = time.perf_counter()
    pending = [p for p in patients if p.patient_id not in existing]
    for patient in tqdm(pending, desc=f"{cohort} {mode_name}", unit="volume"):
        one_started = time.perf_counter()
        if cache_root is not None:
            prepare_cache([patient], cache_root, 256, cfg.target_z_spacing)
        dataset = PatientPatch3DDataset(
            [patient], (cfg.patch_depth, cfg.patch_height, cfg.patch_width), False,
            cfg.max_train_patches_per_patient, cfg.seed, cfg.target_z_spacing,
            cache_root, stride=(max(cfg.patch_depth // 2, 1), max(cfg.patch_height // 2, 1), max(cfg.patch_width // 2, 1)),
            roi_boxes={},
        )
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        callback_result: dict[str, Any] = {}
        def on_volume(**volume):
            callback_result["metrics"] = volume_metrics(volume["prediction"], volume["target"], volume["spacing_xyz"])
            if visual_callback is not None:
                visual_callback(**volume)
        result = evaluate_volume_loader(
            model, loader, [patient], (cfg.patch_depth, cfg.patch_height, cfg.patch_width),
            cfg.target_z_spacing, cache_root, device, tta=tta, roi_boxes={},
            volume_callback=on_volume, volume_image_patient_ids=volume_image_patient_ids,
        )
        patient_row = {
            "patient_id": patient.patient_id,
            "metrics": callback_result["metrics"],
            "metric_counts": {
                cls: {key: int(result["_metric_counts"][f"{cls}_{key}"]) for key in ("intersection", "predicted", "target", "false_positive", "false_negative")}
                for cls in ("liver", "tumor")
            },
            "lesion_size_metrics": result.get("lesion_size_metrics", {}),
            "lesion_details": result.get("lesion_details", []),
            "inference_seconds": float(time.perf_counter() - one_started),
            "volumes": int(result.get("volumes", 0)),
            "tta": bool(tta),
        }
        per_patient.append(patient_row)
        per_patient.sort(key=lambda row: row["patient_id"])
        _write_json(out_dir / "per_patient.json", per_patient)
        _atomic_csv(out_dir / "per_patient.csv", [
            {"patient_id": row["patient_id"], "inference_seconds": row["inference_seconds"],
             **{f"{cls}_{key}": val for cls, metrics in row["metrics"].items() for key, val in metrics.items() if key != "surface_status"}}
            for row in per_patient
        ])
        del dataset, loader, result
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    # Per-case timings are persisted, so a resumed run reports the full cohort
    # time instead of only the work completed in its final session.
    elapsed = float(sum(row.get("inference_seconds", 0.0) for row in per_patient))
    return _write_cohort_summary(out_dir, cohort, mode_name, dataset_root, per_patient, elapsed)


def _benchmark_model(model: torch.nn.Module, cfg: Config, device: torch.device, sample: torch.Tensor, out_path: Path) -> dict[str, Any]:
    hardware = torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
    if out_path.is_file():
        saved = json.loads(out_path.read_text(encoding="utf-8"))
        if saved.get("hardware") == hardware and tuple(saved.get("input_shape", ())) == tuple(sample.shape):
            return saved
    sample = sample.to(device)
    model.eval()
    warmup = 5
    repeats = 30
    with torch.inference_mode():
        for _ in range(warmup): model(sample)
        if device.type == "cuda": torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
        timings = []
        for _ in range(repeats):
            if device.type == "cuda":
                start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start_event.record(); model(sample); end_event.record(); end_event.synchronize()
                timings.append(float(start_event.elapsed_time(end_event)))
            else:
                start = time.perf_counter(); model(sample); timings.append((time.perf_counter() - start) * 1000.0)
    activities = [ProfilerActivity.CPU]
    if device.type == "cuda": activities.append(ProfilerActivity.CUDA)
    profiler_flops = 0
    op_flops = []
    profiler_error = None
    try:
        with torch.inference_mode(), profile(activities=activities, with_flops=True, record_shapes=False, profile_memory=False) as prof:
            model(sample)
            if device.type == "cuda": torch.cuda.synchronize(device)
        for event in prof.key_averages():
            flops = int(getattr(event, "flops", 0) or 0)
            profiler_flops += flops
            if flops: op_flops.append({"operator": event.key, "estimated_flops": flops})
        op_flops.sort(key=lambda item: item["estimated_flops"], reverse=True)
    except Exception as error:
        profiler_error = f"{type(error).__name__}: {error}"
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if device.type == "cuda" else None
    mean_ms = float(np.mean(timings))
    result = {
        "hardware": hardware,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "input_shape": list(sample.shape),
        "parameters": int(parameter_count),
        "parameters_millions": parameter_count / 1e6,
        "model_forward_latency_ms_mean": mean_ms,
        "model_forward_latency_ms_median": float(np.median(timings)),
        "model_forward_latency_ms_p95": float(np.percentile(timings, 95)),
        "model_forward_patches_per_second_median": 1000.0 / float(np.median(timings)),
        "model_forward_peak_gpu_memory_gb": peak,
        "torch_profiler_flops_per_patch_supported_ops": int(profiler_flops),
        "torch_profiler_macs_estimate_supported_ops": profiler_flops / 2.0,
        "torch_profiler_error": profiler_error,
        "flops_scope_note": "torch.profiler with_flops counts supported operators; unsupported/custom attention and elementwise operations may be omitted. Treat this as a profiler estimate and report the tool and patch shape.",
        "profiler_operator_flops_top": op_flops[:12],
        "warmup_iterations": warmup,
        "timed_iterations": repeats,
        "timing_scope": "model forward only, one 32x128x128 patch; volume-level time is reported separately per patient",
    }
    _write_json(out_path, result)
    return result


def _prepare_ircadb(source_root: Path, output_root: Path) -> list[Patient]:
    existing = list(output_root.rglob("volume-*.nii.gz")) if output_root.exists() else []
    if len(existing) == 20:
        return discover_prepared_cohort(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    from .prepare_ircadb import convert_patient
    source_patients = sorted(source_root.glob("3Dircadb1.*"))
    if len(source_patients) != 20:
        raise RuntimeError(f"Expected 20 3DIRCADb patient folders under {source_root}, found {len(source_patients)}")
    for patient_dir in tqdm(source_patients, desc="Preparing 3DIRCADb for evaluation", unit="patient"):
        target_dir = output_root / patient_dir.name
        if (target_dir / f"volume-{patient_dir.name}.nii.gz").is_file() and (target_dir / f"segmentation-{patient_dir.name}.nii.gz").is_file():
            continue
        convert_patient(patient_dir, target_dir)
    patients = discover_prepared_cohort(output_root)
    if len(patients) != 20:
        raise RuntimeError(f"Expected 20 prepared 3DIRCADb volumes, got {len(patients)}")
    return patients


def _summary_for_seed(seed_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"seed": int(seed_dir.name.replace("evaluation_seed", ""))}
    meta_path = seed_dir / "evaluation_metadata.json"
    if meta_path.is_file(): result["evaluation_metadata"] = json.loads(meta_path.read_text(encoding="utf-8"))
    for folder_name in (
        "lits_without_tta_test", "lits_with_tta_test",
        "3dircadb_without_tta_test", "3dircadb_with_tta_test",
    ):
        path = seed_dir / folder_name / "summary.json"
        if path.is_file(): result[folder_name] = json.loads(path.read_text(encoding="utf-8"))
    efficiency = seed_dir / "efficiency.json"
    if efficiency.is_file(): result["efficiency"] = json.loads(efficiency.read_text(encoding="utf-8"))
    _write_json(seed_dir / "summary_metrics.json", result)
    return result


def _package_seed_result(seed_dir: Path, output_root: Path, seed: int) -> Path:
    """Save one completed seed to /kaggle/working/seedNN_evaluation_full.zip."""
    import zipfile

    working_root = output_root.parent
    outer_dir = working_root / f"eval_full_seed_{seed}"
    staging_dir = working_root / f".eval_full_seed_{seed}.tmp"
    zip_path = working_root / f"seed{seed}_evaluation_full.zip"
    zip_tmp = working_root / f"seed{seed}_evaluation_full.zip.tmp"

    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir(parents=True)
    shutil.copytree(seed_dir, staging_dir / f"evaluation_seed{seed}")
    _write_json(staging_dir / "SEED_COMPLETE.json", {
        "status": "complete",
        "seed": seed,
        "completed_conditions": [
            "lits_without_tta_test", "lits_with_tta_test",
            "3dircadb_without_tta_test", "3dircadb_with_tta_test",
        ],
        "result_source": str(seed_dir),
    })

    if outer_dir.exists():
        shutil.rmtree(outer_dir)
    staging_dir.replace(outer_dir)
    if zip_tmp.exists():
        zip_tmp.unlink()
    with zipfile.ZipFile(zip_tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
        for path in sorted(outer_dir.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(working_root).as_posix())
    zip_tmp.replace(zip_path)
    print(f"SEED {seed} COMPLETE — saved folder: {outer_dir}")
    print(f"SEED {seed} COMPLETE — saved ZIP: {zip_path}")
    # In Kaggle notebooks, render a direct download link as soon as this seed
    # finishes. This remains useful even when callers pass more than one seed.
    try:
        from IPython.display import FileLink, display
        display(FileLink(str(zip_path), result_html_prefix=f"Download seed {seed} results: "))
    except Exception:
        pass
    return zip_path


def _completed_seed_numbers(output_root: Path) -> list[int]:
    conditions = (
        "lits_without_tta_test", "lits_with_tta_test",
        "3dircadb_without_tta_test", "3dircadb_with_tta_test",
    )
    completed = []
    for seed in (44, 45, 46, 47, 48):
        path = output_root / f"evaluation_seed{seed}" / "summary_metrics.json"
        if not path.is_file():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        if all(summary.get(name, {}).get("patients") == 20 for name in conditions):
            completed.append(seed)
    return completed


def _aggregate_seed_summaries(output_root: Path, seeds: list[int]) -> None:
    summaries = []
    for seed in seeds:
        p = output_root / f"evaluation_seed{seed}" / "summary_metrics.json"
        if p.is_file(): summaries.append(json.loads(p.read_text(encoding="utf-8")))
    _write_json(output_root / "all_seeds_summary.json", summaries)
    import scipy.stats
    across_seed: dict[str, Any] = {}
    for condition in ("lits_without_tta_test", "lits_with_tta_test", "3dircadb_without_tta_test", "3dircadb_with_tta_test"):
        condition_rows = [s[condition] for s in summaries if condition in s]
        if not condition_rows: continue
        across_seed[condition] = {}
        for cls in ("liver", "tumor"):
            across_seed[condition][cls] = {}
            for metric in ("dice", "iou", "precision", "recall", "specificity", "asd_mm", "hd95_mm", "rvd", "rvd_percent"):
                values = [row["macro_patient_mean_sd"][cls][metric]["mean"] for row in condition_rows]
                values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
                if not values:
                    stats = {"mean": None, "std": None, "ci95_low": None, "ci95_high": None, "n_seeds": 0}
                else:
                    mean = float(np.mean(values))
                    std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                    half = float(scipy.stats.t.ppf(.975, len(values) - 1) * std / math.sqrt(len(values))) if len(values) > 1 else None
                    stats = {"mean": mean, "std": std,
                             "ci95_low": mean - half if half is not None else None,
                             "ci95_high": mean + half if half is not None else None,
                             "n_seeds": len(values)}
                across_seed[condition][cls][metric] = stats
    _write_json(output_root / "five_seed_mean_sd_ci95.json", {
        "aggregation_unit": "per-seed macro patient mean; sample standard deviation and Student-t 95% CI across seeds",
        "seeds_included": [s["seed"] for s in summaries],
        "conditions": across_seed,
    })
    rows = []
    for seed_summary in summaries:
        seed = seed_summary["seed"]
        for condition in ("lits_without_tta_test", "lits_with_tta_test", "3dircadb_without_tta_test", "3dircadb_with_tta_test"):
            cohort = seed_summary.get(condition)
            if not cohort: continue
            for cls in ("liver", "tumor"):
                macro = cohort["macro_patient_mean_sd"][cls]
                rows.append({"seed": seed, "condition": condition, "class": cls,
                             **{metric: macro[metric]["mean"] for metric in macro}})
    _atomic_csv(output_root / "all_seeds_metrics.csv", rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    conditions = ("lits_without_tta_test", "lits_with_tta_test", "3dircadb_without_tta_test", "3dircadb_with_tta_test")
    metrics = ("dice", "asd_mm", "rvd_percent")
    fig, axes = plt.subplots(len(conditions), len(metrics), figsize=(15, 13), squeeze=False, constrained_layout=True)
    for r, condition in enumerate(conditions):
        for c, metric in enumerate(metrics):
            ax = axes[r, c]
            for si, summary in enumerate(summaries):
                cohort = summary.get(condition)
                if not cohort: continue
                vals = cohort["macro_patient_mean_sd"]["tumor"][metric]
                value = vals["mean"]
                if value is not None:
                    ax.scatter(si, value, s=35)
                    if vals["std"] is not None:
                        ax.errorbar(si, value, yerr=vals["std"], capsize=3, linewidth=1)
            ax.set_xticks(range(len(summaries)), [str(s["seed"]) for s in summaries])
            ax.set_xlabel("Seed")
            ax.set_ylabel(metric)
            ax.set_title(f"{condition}: tumor {metric}")
            ax.grid(axis="y", alpha=.25)
    out = output_root / "all_seeds_metrics_grid.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170)
    plt.close(fig)

    # Cross-seed qualitative grid: same fixed cases, one prediction column per seed.
    available = []
    case_root = output_root / "evaluation_seed44" / "images" / "qualitative_test" / "individual" / "arrays"
    if case_root.exists():
        for f in sorted(case_root.glob("*.npz")):
            pid = f.stem
            if all((output_root / f"evaluation_seed{s}" / "images/qualitative_test/individual/arrays" / f"{pid}.npz").is_file() for s in seeds):
                available.append(pid)
    if available:
        fig, axes = plt.subplots(len(available), len(seeds) + 2, figsize=(4 * (len(seeds) + 2), max(2.5 * len(available), 5)), squeeze=False, constrained_layout=True)
        for row, pid in enumerate(available):
            base = np.load(output_root / f"evaluation_seed{seeds[0]}" / "images/qualitative_test/individual/arrays" / f"{pid}.npz")
            ct, gt = base["ct"].astype(np.float32), base["gt"]
            size_mm = float(base["tumor_size_mm"]) if "tumor_size_mm" in base else float("nan")
            size_group = str(base["tumor_size_group"]) if "tumor_size_group" in base else "size unavailable"
            axes[row, 0].imshow(ct, cmap="gray", vmin=0, vmax=1); axes[row, 0].set_ylabel(f"{pid}\n{size_mm:.1f} mm\n{size_group}", fontsize=8)
            axes[row, 1].imshow(ct, cmap="gray", vmin=0, vmax=1); axes[row, 1].imshow(np.ma.masked_where(gt == 0, gt), cmap="viridis", alpha=.5, vmin=1, vmax=2)
            for col, seed in enumerate(seeds, 2):
                data = np.load(output_root / f"evaluation_seed{seed}" / "images/qualitative_test/individual/arrays" / f"{pid}.npz")
                pred = data["pred"]
                rgb = np.zeros((*gt.shape, 3), dtype=np.float32)
                rgb[(gt == 2) & (pred == 2)] = (1, .12, .12)
                rgb[(gt != 2) & (pred == 2)] = (.12, .85, .2)
                rgb[(gt == 2) & (pred != 2)] = (.12, .35, 1)
                axes[row, col].imshow(ct, cmap="gray", vmin=0, vmax=1); axes[row, col].imshow(rgb, alpha=.82)
        titles = ["CT", "Ground truth"] + [f"Seed {seed}: TP/FP/FN" for seed in seeds]
        for col, title in enumerate(titles): axes[0, col].set_title(title)
        for ax in axes.ravel(): ax.set_xticks([]); ax.set_yticks([])
        out = output_root / f"cross_seed_qualitative_grid_{len(available)}_cases.png"
        fig.savefig(out, dpi=170)
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--ircadb-root", required=True)
    parser.add_argument("--output-root", default="/kaggle/working/acet_paper_evaluation")
    parser.add_argument("--seeds", nargs="+", type=int, default=[44, 45, 46, 47, 48])
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-qualitative-cases", type=int, default=6)
    args = parser.parse_args()

    allowed_seeds = {44, 45, 46, 47, 48}
    if not args.seeds or len(args.seeds) != len(set(args.seeds)) or not set(args.seeds).issubset(allowed_seeds):
        raise ValueError(f"--seeds must be a non-empty, duplicate-free subset of {sorted(allowed_seeds)}")

    bundle_root, data_root, cache_root, ircadb_root, output_root = map(Path, (args.bundle_root, args.data_root, args.cache_root, args.ircadb_root, args.output_root))
    output_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda": raise RuntimeError("A Kaggle CUDA GPU is required for the full five-seed evaluation.")
    print(f"Device: {torch.cuda.get_device_name(0)} | torch={torch.__version__} | cuda={torch.version.cuda}")
    lits_patients = discover_lits(data_root)
    if len(lits_patients) != 131: raise RuntimeError(f"Expected exactly 131 LiTS patients, found {len(lits_patients)}")
    ircadb_patients = _prepare_ircadb(ircadb_root, output_root / "_prepared_3dircadb")
    roi_path = bundle_root / "assets" / "stage1" / "roi_manifest.json"
    if not roi_path.is_file(): raise FileNotFoundError(f"Missing Stage-1 ROI manifest: {roi_path}")

    selected_qualitative_ids: list[str] = []
    qualitative_selection: list[dict[str, Any]] | None = None
    lits_eval_cache = output_root / "_eval_cache_lits_test"
    ircadb_eval_cache = output_root / "_eval_cache_3dircadb"
    all_seed_dirs = []
    for seed in args.seeds:
        seed_run = bundle_root / "runs" / "acet_stage2_5seed" / f"seed_{seed}"
        cfg_path = seed_run / "config.json"
        checkpoint_path = seed_run / "checkpoints" / "best.pt"
        if not cfg_path.is_file() or not checkpoint_path.is_file(): raise FileNotFoundError(f"Seed {seed}: missing config or best.pt under {seed_run}")
        cfg = Config.load(cfg_path)
        if cfg.seed != seed or cfg.epochs != 20: raise RuntimeError(f"Seed {seed} config mismatch: seed={cfg.seed}, epochs={cfg.epochs}")
        cfg.data_root, cfg.cache_root, cfg.roi_manifest = str(data_root), str(cache_root), str(roi_path)
        train_patients, val_patients, test_patients = make_splits(lits_patients, cfg.split_seed, cfg.train_patients, cfg.val_patients, cfg.test_patients)
        if len(test_patients) != 20: raise RuntimeError(f"Seed {seed}: expected 20 LiTS test patients")
        if qualitative_selection is None:
            qualitative_selection = _select_size_stratified_cases(
                test_patients, cfg.target_z_spacing, lits_eval_cache, args.num_qualitative_cases,
            )
            _write_json(output_root / "qualitative_case_selection.json", {
                "selection_basis": "ground-truth tumor size only; no model predictions or scores used",
                "size_measure": "largest 3-D GT lesion equivalent-sphere diameter from voxel volume and physical spacing",
                "requested_cases": args.num_qualitative_cases,
                "selected_cases": qualitative_selection,
                "size_groups": {"small": "<15 mm", "medium": "15-40 mm", "large": ">40 mm"},
            })
        for split_name, split_patients in (("train", train_patients), ("val", val_patients), ("test", test_patients)):
            split_path = seed_run / "splits" / f"{split_name}.txt"
            if split_path.is_file():
                expected_ids = [patient.patient_id for patient in split_patients]
                saved_ids = split_path.read_text(encoding="utf-8").splitlines()
                if saved_ids != expected_ids:
                    raise RuntimeError(f"Seed {seed} saved {split_name} split does not match the current LiTS discovery/split protocol")
        seed_out = output_root / f"evaluation_seed{seed}"
        seed_out.mkdir(parents=True, exist_ok=True)
        checkpoint_sha = _sha256(checkpoint_path)
        best_epoch = _checkpoint_best_epoch(checkpoint_path)
        meta = {"seed": seed, "checkpoint": str(checkpoint_path), "checkpoint_sha256": checkpoint_sha,
                "best_checkpoint_epoch": best_epoch, "epoch_target": cfg.epochs,
                "LiTS_test_patient_count": len(test_patients), "3DIRCADb_patient_count": len(ircadb_patients),
                "threshold_policy": "argmax default; no test/external tuning", "roi_inference": False,
                "split_seed": cfg.split_seed,
                "training_protocol": {key: getattr(cfg, key) for key in (
                    "architecture", "ablation", "cerc_mode", "loss_mode", "base_channels",
                    "batch_size", "patch_depth", "patch_height", "patch_width", "lr",
                    "lr_warmup_epochs", "min_lr", "max_train_patches_per_patient",
                    "instance_balanced", "boundary_focus_weight", "amp", "split_seed",
                )}}
        metadata_path = seed_out / "evaluation_metadata.json"
        if metadata_path.exists():
            old_meta = json.loads(metadata_path.read_text(encoding="utf-8"))
            for key in ("seed", "checkpoint_sha256", "best_checkpoint_epoch", "epoch_target", "split_seed"):
                if old_meta.get(key) != meta.get(key): raise RuntimeError(f"Existing evaluation output does not match current checkpoint/protocol: {metadata_path} ({key})")
        else: _write_json(metadata_path, meta)

        model = get_model(1, cfg.base_channels, cfg.architecture, cfg.cerc_mode, cfg.dropout, cfg.cerc_dropout, cfg.ablation).to(device)
        model.set_correction_scale(1.0)
        load_checkpoint(checkpoint_path, model, device=device)
        model.eval()
        print(f"\nSeed {seed}: best checkpoint epoch {best_epoch}; SHA256 {checkpoint_sha[:16]}")

        sample_ds = PatientPatch3DDataset([train_patients[0]], (cfg.patch_depth, cfg.patch_height, cfg.patch_width), False,
                                          cfg.max_train_patches_per_patient, cfg.seed, cfg.target_z_spacing,
                                          cache_root, stride=(cfg.patch_depth, cfg.patch_height, cfg.patch_width), roi_boxes={})
        sample = sample_ds[0]["image"].unsqueeze(0)
        efficiency = _benchmark_model(model, cfg, device, sample, seed_out / "efficiency.json")
        train_history_path = seed_run / "metrics" / "history.json"
        if train_history_path.is_file():
            training_history = json.loads(train_history_path.read_text(encoding="utf-8"))
            efficiency["training_epochs_recorded"] = len(training_history)
            efficiency["training_seconds_sum_from_epoch_log"] = float(sum(row.get("train", {}).get("seconds", 0.0) for row in training_history))
            efficiency["training_epoch_wall_seconds_sum_from_epoch_log"] = float(sum(row.get("val", {}).get("epoch_seconds", 0.0) for row in training_history))
            efficiency["training_time_source"] = str(train_history_path)
            _write_json(seed_out / "efficiency.json", efficiency)
        del sample_ds, sample

        qual_dir = seed_out / "images" / "qualitative_test"
        selection_by_id = {item["patient_id"]: item for item in (qualitative_selection or [])}
        selected_qualitative_ids = [item["patient_id"] for item in (qualitative_selection or [])]
        _write_json(qual_dir / "selection.json", {
            "selection_basis": "ground-truth tumor size only; no model predictions or scores used",
            "size_measure": "largest 3-D GT lesion equivalent-sphere diameter from voxel volume and physical spacing",
            "requested_cases": args.num_qualitative_cases,
            "selected_cases": qualitative_selection or [],
            "size_groups": {"small": "<15 mm", "medium": "15-40 mm", "large": ">40 mm"},
        })
        def visual_callback(**volume):
            pid = volume["patient_id"]
            if pid not in selection_by_id: return
            if _has_sized_qualitative_artifacts(qual_dir, pid): return
            info = _save_qualitative_case(
                qual_dir, pid, volume["image"], volume["prediction"], volume["target"],
                volume["spacing_xyz"], selection_by_id[pid],
            )
            _write_json(qual_dir / "individual" / f"{pid}.json", info)

        conditions = []
        for tta, condition, folder in ((False, "without_tta", "lits_without_tta_test"), (True, "with_tta", "lits_with_tta_test")):
            summary = _run_cohort_condition(
                model=model, patients=test_patients, cfg=cfg, device=device, cohort="LiTS",
                # Test patients are absent from the read-only training cache.
                # Keep a separate working cache shared across both TTA modes
                # and all seeds; rebuilding these volumes for every seed was
                # needlessly repeating expensive NIfTI preprocessing.
                mode_name=condition, tta=tta, cache_root=lits_eval_cache,
                out_dir=seed_out / folder, dataset_root=data_root, batch_size=args.batch_size,
                visual_callback=visual_callback if not tta else None,
                volume_image_patient_ids=set(selection_by_id) if not tta else set(),
            )
            conditions.append(summary)
        selected_patients = [patient for patient in test_patients if patient.patient_id in selection_by_id]
        _render_missing_qualitative_cases(
            model=model, patients=selected_patients, selection_by_id=selection_by_id,
            output_dir=qual_dir, cfg=cfg, cache_root=lits_eval_cache,
            device=device, batch_size=args.batch_size,
        )
        _prune_unselected_qualitative_cases(qual_dir, selected_qualitative_ids)
        if len(selected_qualitative_ids) > args.num_qualitative_cases:
            selected_qualitative_ids = selected_qualitative_ids[:args.num_qualitative_cases]
        _build_seed_grid(seed_out, selected_qualitative_ids, seed)

        for tta, condition, folder in ((False, "without_tta", "3dircadb_without_tta_test"), (True, "with_tta", "3dircadb_with_tta_test")):
            summary = _run_cohort_condition(
                model=model, patients=ircadb_patients, cfg=cfg, device=device, cohort="3DIRCADb-01",
                # Cache each external test volume once after DICOM conversion;
                # the old cache_root=None path repeatedly loaded and resampled
                # the same NIfTI files for each condition and seed.
                mode_name=condition, tta=tta, cache_root=ircadb_eval_cache,
                out_dir=seed_out / folder, dataset_root=ircadb_root, batch_size=args.batch_size,
                volume_image_patient_ids=set(),
            )
            conditions.append(summary)
        seed_summary = _summary_for_seed(seed_out)
        required_conditions = (
            "lits_without_tta_test", "lits_with_tta_test",
            "3dircadb_without_tta_test", "3dircadb_with_tta_test",
        )
        if not all(seed_summary.get(name, {}).get("patients") == 20 for name in required_conditions):
            raise RuntimeError(f"Seed {seed} did not complete all four 20-patient evaluation conditions; ZIP not created")
        del model
        torch.cuda.empty_cache()
        _package_seed_result(seed_out, output_root, seed)
        all_seed_dirs.append(seed_out)
        print(f"Seed {seed} outputs: {seed_out}")

    completed_seeds = _completed_seed_numbers(output_root)
    required_seeds = [44, 45, 46, 47, 48]
    if completed_seeds == required_seeds:
        stale_progress = output_root / "RUN_PROGRESS.json"
        if stale_progress.exists():
            stale_progress.unlink()
        _aggregate_seed_summaries(output_root, completed_seeds)
        _write_json(output_root / "RUN_COMPLETE.json", {
            "status": "complete",
            "seeds": completed_seeds,
            "seeds_run_in_this_call": args.seeds,
            "message": "All five seeds completed LiTS and 3DIRCADb evaluation, with and without TTA.",
            "test_data_used_for_model_selection": False,
        })
        _package_evaluation_results(output_root)
        print(f"All five seed evaluations complete: {output_root}")
        print(f"Combined results ZIP: {output_root / 'acet_paper_evaluation_results.zip'}")
    else:
        progress_path = output_root / "RUN_PROGRESS.json"
        _write_json(progress_path, {
            "status": "partial",
            "completed_seed_zips": completed_seeds,
            "seeds_run_in_this_call": args.seeds,
            "seeds_remaining": [seed for seed in required_seeds if seed not in completed_seeds],
            "message": "Completed seeds are individually zipped. Set SEEDS_TO_RUN to the remaining seeds and rerun in this Kaggle working session.",
        })
        print(f"Completed seed ZIPs: {[f'/kaggle/working/seed{s}_evaluation_full.zip' for s in completed_seeds]}")
        print(f"Seeds remaining: {[s for s in required_seeds if s not in completed_seeds]}")


def _package_evaluation_results(output_root: Path) -> None:
    """Zip paper deliverables while excluding prepared volumes and temp caches."""
    import zipfile
    out_zip = output_root / "acet_paper_evaluation_results.zip"
    tmp_zip = out_zip.with_suffix(".zip.tmp")
    if tmp_zip.exists(): tmp_zip.unlink()
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3, allowZip64=True) as archive:
        for path in sorted(output_root.rglob("*")):
            if not path.is_file() or path in (out_zip, tmp_zip): continue
            rel = path.relative_to(output_root)
            if rel.parts[0].startswith("_"): continue
            if "__pycache__" in rel.parts: continue
            archive.write(path, rel.as_posix())
    tmp_zip.replace(out_zip)


if __name__ == "__main__":
    main()
