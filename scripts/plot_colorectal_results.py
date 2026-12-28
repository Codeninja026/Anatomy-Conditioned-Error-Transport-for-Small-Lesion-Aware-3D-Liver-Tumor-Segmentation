"""Plot aggregate colorectal results from the patient-anonymous per-seed CSV."""
from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

VARIANTS = ("full", "anatomy_off", "verification_off", "unet")
LABELS = ("ACET-Net", "Anatomy off", "Verification off", "U-Net")
COLORS = ("#355C9A", "#D58A27", "#2F8C75", "#8156A6")
GROUPS = ("small_lt_15mm", "medium_15_to_40mm", "large_gt_40mm")
GROUP_LABELS = ("Small (<15 mm)", "Medium (15–40 mm)", "Large (>40 mm)")


def read_rows(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(variant, seed) for variant in VARIANTS for seed in range(44, 49)}
    found = {(row["variant"], int(row["seed"])) for row in rows}
    if found != expected:
        raise ValueError(f"Expected 20 variant/seed rows, found {len(found)}")
    return rows


def mean_sd(rows: list[dict], variant: str, metric: str) -> tuple[float, float]:
    values = [float(row[metric]) for row in rows
              if row["variant"] == variant and row[metric] not in ("", "None")]
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("results/colorectal_evaluation/per_seed.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("assets/figures"))
    args = parser.parse_args()
    rows = read_rows(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(VARIANTS))

    fig, ax = plt.subplots(figsize=(5.7, 3.8), constrained_layout=True)
    means, sds = zip(*(mean_sd(rows, v, "tumor_dice") for v in VARIANTS))
    ax.errorbar(x, means, yerr=sds, fmt="o", color="#355C9A", ecolor="#355C9A",
                capsize=4, linewidth=1.6, markersize=5)
    ax.set_xticks(x, LABELS, rotation=16, ha="right")
    ax.set_ylabel("Patient-macro tumor Dice")
    ax.set_ylim(0, 1)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(args.output_dir / "colorectal_tumor_dice.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.7), constrained_layout=True)
    axes[0].errorbar(x, means, yerr=sds, fmt="o", color="#355C9A", capsize=4)
    axes[0].set_ylabel("Tumor Dice")
    axes[0].set_ylim(0, 1)
    for metric, label, color, offset in (("tumor_precision", "Precision", "#D58A27", -0.09),
                                         ("tumor_recall", "Recall", "#2F8C75", 0.09)):
        vals, errs = zip(*(mean_sd(rows, v, metric) for v in VARIANTS))
        axes[1].errorbar(x + offset, vals, yerr=errs, fmt="o", color=color, label=label, capsize=3)
    axes[1].set_ylabel("Patient-macro score")
    axes[1].set_ylim(0, 1)
    axes[1].legend(frameon=False)
    hd95, hd95_sd = zip(*(mean_sd(rows, v, "tumor_hd95_mm") for v in VARIANTS))
    axes[2].errorbar(x, hd95, yerr=hd95_sd, fmt="o", color="#8156A6", capsize=4)
    axes[2].set_ylabel("Tumor HD95 (mm)")
    for axis in axes:
        axis.set_xticks(x, LABELS, rotation=18, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.savefig(args.output_dir / "colorectal_external_metrics.png", dpi=220)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), constrained_layout=True)
    width = 0.18
    for index, variant in enumerate(VARIANTS):
        recall = [mean_sd(rows, variant, f"{group}_detection_recall")[0] for group in GROUPS]
        local = [mean_sd(rows, variant, f"{group}_local_dice")[0] for group in GROUPS]
        shift = (index - 1.5) * width
        axes[0].bar(np.arange(3) + shift, recall, width, label=LABELS[index], color=COLORS[index])
        axes[1].bar(np.arange(3) + shift, local, width, label=LABELS[index], color=COLORS[index])
    axes[0].set_ylabel("Lesion detection recall")
    axes[1].set_ylabel("Lesion-local Dice")
    for axis in axes:
        axis.set_xticks(np.arange(3), GROUP_LABELS, rotation=12, ha="right")
        axis.set_ylim(0, 1)
        axis.grid(axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)
    fig.savefig(args.output_dir / "colorectal_lesion_size.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
