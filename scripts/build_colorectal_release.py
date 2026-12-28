"""Validate completed no-TTA evaluations and export patient-anonymous results."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import numpy as np

VARIANTS = ("full", "anatomy_off", "verification_off", "unet")
SEEDS = (44, 45, 46, 47, 48)
LESION_GROUPS = ("small_lt_15mm", "medium_15_to_40mm", "large_gt_40mm")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, required=True,
                        help="evaluation work directory containing no_tta/<variant>/seed_*/")
    parser.add_argument("--models", type=Path, required=True,
                        help="frozen model package containing <variant>/seed_<seed>/best.pt")
    parser.add_argument("--model-index", type=Path, default=None,
                        help="optional release model_index.json with training checkpoint hashes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()

    patients: dict[str, dict[int, dict[str, dict]]] = {}
    run_rows, per_seed_rows = [], []
    reference_ids = None
    for variant in VARIANTS:
        patients[variant] = {}
        for seed in SEEDS:
            matches = list((args.work / "no_tta" / variant).glob(f"seed_{seed}_*/summary.json"))
            if len(matches) != 1:
                raise RuntimeError(f"Expected one completed summary for {variant} seed {seed}, found {len(matches)}")
            summary_path = matches[0]
            out = summary_path.parent
            meta = json.loads(summary_path.read_text(encoding="utf-8"))
            if (meta.get("variant") != variant or meta.get("seed") != seed
                    or meta.get("tta") is not False or meta.get("threshold") != "argmax"
                    or meta.get("stage1_roi_probability_threshold") != 0.30
                    or meta.get("stage1_roi_margin_mm") != 50.0
                    or meta.get("patient_count") != 180):
                raise ValueError(f"Unexpected inference metadata in {summary_path}")
            checkpoint = args.models / variant / f"seed_{seed}" / "best.pt"
            config = args.models / variant / f"seed_{seed}" / "config.json"
            if sha256(checkpoint) != meta.get("checkpoint_sha256"):
                raise ValueError(f"Checkpoint hash mismatch for {variant} seed {seed}")
            if sha256(config) != meta.get("config_sha256"):
                raise ValueError(f"Config hash mismatch for {variant} seed {seed}")
            cfg = json.loads(config.read_text(encoding="utf-8"))
            if int(cfg.get("seed", -1)) != seed:
                raise ValueError(f"Config seed mismatch for {variant} seed {seed}")
            patient_rows = {}
            for path in (out / "patients").glob("*.json"):
                row = json.loads(path.read_text(encoding="utf-8"))
                pid = row["patient_id"]
                if pid in patient_rows:
                    raise ValueError(f"Duplicate patient row in {summary_path}")
                for organ in ("liver", "tumor"):
                    m = row["metrics"][organ]
                    tp, fp, fn = (int(m[k]) for k in ("tp", "fp", "fn"))
                    den = 2 * tp + fp + fn
                    if den and not np.isclose(m["dice"], 2 * tp / den, atol=1e-9):
                        raise ValueError(f"Dice/count mismatch in {path}")
                patient_rows[pid] = row
            ids = set(patient_rows)
            if len(ids) != 180:
                raise ValueError(f"Expected 180 patient records for {variant} seed {seed}, found {len(ids)}")
            if reference_ids is None:
                reference_ids = ids
            elif ids != reference_ids:
                raise ValueError(f"Patient IDs differ for {variant} seed {seed}")
            patients[variant][seed] = patient_rows

            result = {"variant": variant, "seed": seed, "patients": len(patient_rows)}
            macro = meta["summary"]["macro_patient_mean_sd"]
            for organ in ("liver", "tumor"):
                for metric in ("dice", "precision", "recall", "hd95_mm"):
                    result[f"{organ}_{metric}"] = macro[organ][metric]["mean"]
                    result[f"{organ}_{metric}_n_defined"] = macro[organ][metric]["n_defined"]
            for group in LESION_GROUPS:
                item = meta["summary"]["lesion_size"][group]
                result[f"{group}_lesions"] = item["lesions"]
                result[f"{group}_detection_recall"] = item["detection_recall"]
                result[f"{group}_local_dice"] = item["local_dice"]
            per_seed_rows.append(result)
            run_rows.append({"variant": variant, "seed": seed,
                             "checkpoint_sha256": meta["checkpoint_sha256"],
                             "config_sha256": meta["config_sha256"],
                             "stage1_checkpoint_sha256": meta["stage1_checkpoint_sha256"],
                             "stage1_config_sha256": meta["stage1_config_sha256"],
                             "roi_manifest_sha256": meta["roi_manifest_sha256"],
                             "stage1_roi_probability_threshold": meta["stage1_roi_probability_threshold"],
                             "stage1_roi_margin_mm": meta["stage1_roi_margin_mm"],
                             "patient_count": 180, "annotation_policy": meta["annotation_policy"],
                             "tta": False, "threshold": "argmax", "roi_inference": True})

    bootstrap_rows = []
    ids = sorted(reference_ids)
    for variant in VARIANTS[1:]:
        delta = np.asarray([
            statistics.mean(patients["full"][seed][pid]["metrics"]["tumor"]["dice"]
                            - patients[variant][seed][pid]["metrics"]["tumor"]["dice"]
                            for seed in SEEDS)
            for pid in ids
        ], dtype=np.float64)
        rng = np.random.default_rng(args.bootstrap_seed)
        draws = delta[rng.integers(0, len(delta), size=(args.bootstrap_draws, len(delta)))].mean(axis=1)
        lower, upper = np.quantile(draws, (0.025, 0.975))
        bootstrap_rows.append({"comparison": f"full minus {variant}", "patients": len(ids),
                               "mean_patient_paired_difference": float(delta.mean()),
                               "ci95_low": float(lower), "ci95_high": float(upper),
                               "draws": args.bootstrap_draws, "seed": args.bootstrap_seed,
                               "conditions_on_trained_seeds": True})

    means = {}
    for variant in VARIANTS:
        subset = [row for row in per_seed_rows if row["variant"] == variant]
        means[variant] = {}
        for key in per_seed_rows[0]:
            if key not in ("variant", "seed", "patients") and not key.endswith("_n_defined"):
                values = [row[key] for row in subset if row[key] is not None]
                means[variant][key] = statistics.mean(values) if values else None
        for organ in ("liver", "tumor"):
            for metric in ("dice", "precision", "recall", "hd95_mm"):
                means[variant][f"{organ}_{metric}_sd_across_seeds"] = statistics.stdev(
                    row[f"{organ}_{metric}"] for row in subset if row[f"{organ}_{metric}"] is not None)

    args.output.mkdir(parents=True, exist_ok=True)
    stage1_checkpoint = args.models / "stage1" / "best.pt"
    stage1_config = args.models / "stage1" / "config.json"
    roi_manifest = args.work / "predicted_roi.json"
    for row in run_rows:
        if (sha256(stage1_checkpoint) != row["stage1_checkpoint_sha256"]
                or sha256(stage1_config) != row["stage1_config_sha256"]
                or sha256(roi_manifest) != row["roi_manifest_sha256"]):
            raise ValueError(f"Stage 1 or ROI provenance mismatch for {row['variant']} seed {row['seed']}")
        row["checkpoint_file_match"] = True
        row["config_file_match"] = True
        row["stage1_files_match"] = True
        row["roi_manifest_match"] = True
    index_pairs = {}
    model_index_sha256 = None
    if args.model_index is not None:
        index = json.loads(args.model_index.read_text(encoding="utf-8"))
        index_pairs = {(item["variant"], int(item["seed"])): item["training_checkpoint_sha256"]
                       for item in index}
        model_index_sha256 = sha256(args.model_index)
    index_matches = []
    index_missing = []
    for row in run_rows:
        pair = (row["variant"], row["seed"])
        expected = index_pairs.get(pair)
        if expected is None and args.model_index is not None:
            index_missing.append({"variant": row["variant"], "seed": row["seed"]})
        elif expected is not None:
            if expected != row["checkpoint_sha256"]:
                raise ValueError(f"Model-index training hash mismatch for {row['variant']} seed {row['seed']}")
            index_matches.append(pair)
    write_csv(args.output / "per_seed.csv", per_seed_rows)
    write_csv(args.output / "paired_patient_bootstrap.csv", bootstrap_rows)
    write_csv(args.output / "checkpoint_provenance.csv", run_rows)
    provenance_report = {
        "model_seed_pairs": len(run_rows), "all_stage2_checkpoint_files_match": True,
        "all_stage2_configs_match": True, "all_stage1_checkpoint_and_config_files_match": True,
        "all_roi_manifest_hashes_match": True, "evaluated_checkpoints_modified": False,
        "model_index_status": "checked" if args.model_index is not None else "not_provided",
        "model_index_sha256": model_index_sha256,
        "model_index_training_hash_matches": len(index_matches),
        "model_index_hash_pairs_not_listed": index_missing,
        "patient_identifiers_exported": False, "runs": run_rows,
        "limitation": "The U-Net files are bound to hashes in saved evaluation metadata; the model index has training hashes for the 15 ACET-family checkpoints but not the five U-Net checkpoints.",
    }
    (args.output / "checkpoint_provenance.json").write_text(json.dumps(provenance_report, indent=2), encoding="utf-8")
    report = {
        "completed_runs": len(run_rows), "variants": list(VARIANTS), "seeds": list(SEEDS),
        "matched_patients_per_run": len(ids), "patient_ids_exported": False,
        "inference": {"tta": False, "stage2_threshold": "argmax", "roi_inference": True,
                      "stage1_roi_probability_threshold": 0.30, "stage1_roi_margin_mm": 50.0},
        "aggregation": "Patient-macro per seed; mean and sample SD across five seeds.",
        "means": means, "paired_patient_bootstrap": bootstrap_rows,
        "bootstrap_method": "Average each patient's paired difference across seeds, then resample patients with replacement.",
        "bootstrap_limitation": "Intervals condition on the five trained seeds and the fixed prepared cohort; they do not estimate retraining or split uncertainty.",
        "annotation_policy": "Manual DICOM SEG references only; exact duplicate masks deduplicated and multiple distinct manual references averaged within patient.",
        "checkpoint_provenance": "Each evaluated checkpoint, config, Stage 1 checkpoint/config, and ROI manifest SHA-256 is recorded and checked against the local frozen files.",
    }
    (args.output / "aggregate_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    data_audit_path = args.output / "data_integrity_audit.json"
    data_audit = json.loads(data_audit_path.read_text(encoding="utf-8")) if data_audit_path.exists() else None
    manifest = {
        "release_scope": "ACET-Net colorectal external evaluation",
        "training_cohort": "LiTS only",
        "external_dataset": "TCIA Colorectal-Liver-Metastases",
        "external_dataset_doi": "10.7937/QXK2-QG03",
        "external_publication_doi": "10.1038/s41597-024-02981-2",
        "annotation_policy": report["annotation_policy"],
        "patient_identifiers_or_source_images_included": False,
        "inference": report["inference"],
        "results": means,
        "paired_patient_bootstrap": bootstrap_rows,
        "checkpoint_provenance": provenance_report,
        "data_integrity_audit": data_audit,
    }
    (args.output / "release_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"completed_runs": len(run_rows), "matched_patients": len(ids),
                      "tumor_dice_means": {v: means[v]["tumor_dice"] for v in VARIANTS},
                      "paired_patient_bootstrap": bootstrap_rows}, indent=2))


if __name__ == "__main__":
    main()
