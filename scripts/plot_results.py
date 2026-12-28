"""Plot the released five-seed metrics without accessing patient data."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("full", "anatomy_off", "verification_off", "unet")
LABELS = ("ACET-full (ours)", "ACET-anatomy-off (ours)",
          "ACET-verification-off (ours)", "3D U-Net (ours)")
AXIS_LABELS = ("ACET-full\n(ours)", "ACET-anatomy-\noff (ours)",
               "ACET-verification-\noff (ours)", "3D U-Net\n(ours)")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_seed_dice(rows, output):
    values = defaultdict(list)
    for row in rows:
        if (row["condition"] == "lits_without_tta" and row["cls"] == "tumor"
                and row["aggregation"] == "pooled" and row["metric"] == "dice"):
            values[row["variant"]].append(float(row["value"]))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for index, variant in enumerate(VARIANTS):
        scores = values[variant]
        if not scores:
            continue
        ax.scatter([index] * len(scores), scores, s=24, zorder=3)
        ax.errorbar(index, mean(scores), yerr=stdev(scores) if len(scores) > 1 else 0,
                    fmt="k_", capsize=5, zorder=4)
    ax.set(title="LiTS held-out test, full-volume inference, no TTA",
           ylabel="Voxel-pooled tumor Dice", xticks=range(len(LABELS)), xticklabels=AXIS_LABELS)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "lits_tumor_dice.png", dpi=180)
    plt.close(fig)


def plot_lesions(rows, output):
    values = defaultdict(list)
    for row in rows:
        if row["condition"] == "lits_without_tta":
            values[row["variant"], row["band"], row["metric"]].append(float(row["value"]))
    bands = ("small_lt_15mm", "medium_15_to_40mm", "large_gt_40mm")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
    for ax, metric, title in zip(axes, ("detection_recall", "local_dice"), ("Lesion detection recall", "Lesion-local Dice")):
        for variant, label in zip(VARIANTS, LABELS):
            scores = [values[variant, band, metric] for band in bands]
            ax.plot(range(len(bands)), [mean(s) if s else float("nan") for s in scores],
                    marker="o", label=label)
        ax.set(title=title, xticks=range(len(bands)), xticklabels=("<15 mm", "15–40 mm", ">40 mm"))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean across seeds")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "lits_lesion_size.png", dpi=180)
    plt.close(fig)


def plot_precision_recall(rows, output):
    values = defaultdict(dict)
    for row in rows:
        if (row["condition"] == "lits_without_tta" and row["cls"] == "tumor"
                and row["aggregation"] == "pooled" and row["metric"] in ("precision", "recall")):
            values[row["variant"]].setdefault(int(row["seed"]), {})[row["metric"]] = float(row["value"])
    fig, ax = plt.subplots(figsize=(5.8, 4.4))
    for variant, label in zip(VARIANTS, LABELS):
        points = [values[variant][seed] for seed in sorted(values[variant])
                  if "precision" in values[variant][seed] and "recall" in values[variant][seed]]
        if not points:
            continue
        precision = [row["precision"] for row in points]
        recall = [row["recall"] for row in points]
        ax.scatter(recall, precision, s=24, label=label, alpha=.8)
        ax.scatter(mean(recall), mean(precision), marker="x", s=75, color="black")
    ax.set(title="LiTS tumor precision and recall, no TTA",
           xlabel="Voxel-pooled tumor recall", ylabel="Voxel-pooled tumor precision")
    ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output / "lits_precision_recall.png", dpi=180); plt.close(fig)


def plot_surface(rows, output):
    metrics = (("asd_mean", "Tumor ASD (mm)"), ("hd95_mean", "Tumor HD95 (mm)"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    for ax, (metric, title) in zip(axes, metrics):
        for index, (variant, label) in enumerate(zip(VARIANTS, LABELS)):
            metric_name = "asd_mm" if metric == "asd_mean" else "hd95_mm"
            vals = [float(row["value"]) for row in rows if row["condition"] == "lits_without_tta" and row["cls"] == "tumor" and row["aggregation"] == "patient_mean" and row["metric"] == metric_name and row["variant"] == variant and row["value"] not in (None, "")]
            if vals:
                ax.scatter([index] * len(vals), vals, s=22)
                ax.errorbar(index, mean(vals), yerr=stdev(vals) if len(vals) > 1 else 0,
                            fmt="k_", capsize=4)
        ax.set(title=title, xticks=range(len(LABELS)), xticklabels=AXIS_LABELS)
        ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(output / "lits_surface.png", dpi=180); plt.close(fig)


def plot_rvd(rows, output):
    values = defaultdict(list)
    for row in rows:
        if (row["condition"] == "lits_without_tta" and row["cls"] == "tumor"
                and row["aggregation"] == "pooled" and row["metric"] == "rvd"):
            values[row["variant"]].append(100.0 * float(row["value"]))
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for index, (variant, label) in enumerate(zip(VARIANTS, LABELS)):
        scores = values[variant]
        if not scores:
            continue
        ax.scatter([index] * len(scores), scores, s=24, zorder=3)
        ax.errorbar(index, mean(scores), yerr=stdev(scores) if len(scores) > 1 else 0,
                    fmt="k_", capsize=5, zorder=4)
    ax.axhline(0, color="black", linewidth=.8, alpha=.7)
    ax.set(title="LiTS tumor relative volume difference, no TTA",
           ylabel="Voxel-pooled RVD (%)", xticks=range(len(LABELS)), xticklabels=AXIS_LABELS)
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout(); fig.savefig(output / "lits_rvd.png", dpi=180); plt.close(fig)


def plot_surface_rvd(rows, output):
    metrics = (("asd_mm", "Tumor ASD (mm)", "patient_mean"),
               ("hd95_mm", "Tumor HD95 (mm)", "patient_mean"),
               ("rvd", "Tumor RVD (%)", "pooled"))
    fig = plt.figure(figsize=(8.0, 6.2))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.15), hspace=.38, wspace=.25)
    axes = (fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]),
            fig.add_subplot(grid[1, :]))
    for ax, (metric, title, aggregation) in zip(axes, metrics):
        for index, (variant, label) in enumerate(zip(VARIANTS, LABELS)):
            vals = [float(row["value"]) * (100 if metric == "rvd" else 1)
                    for row in rows if row["condition"] == "lits_without_tta"
                    and row["cls"] == "tumor" and row["aggregation"] == aggregation
                    and row["metric"] == metric and row["variant"] == variant
                    and row["value"] not in (None, "")]
            if vals:
                ax.scatter([index] * len(vals), vals, s=15, zorder=3)
                ax.errorbar(index, mean(vals), yerr=stdev(vals) if len(vals) > 1 else 0,
                            fmt="k_", capsize=3, zorder=4)
        if metric == "rvd":
            ax.axhline(0, color="black", linewidth=.7, alpha=.7)
        ax.set(title=title, xticks=range(len(LABELS)), xticklabels=AXIS_LABELS)
        ax.tick_params(axis="x", labelsize=8)
        ax.grid(axis="y", alpha=.23)
    fig.subplots_adjust(left=.09, right=.98, top=.94, bottom=.08)
    fig.savefig(output / "lits_surface_rvd.png", dpi=180); plt.close(fig)


def plot_training_history(summary_path, output):
    if not summary_path.exists():
        return
    summary = read_rows(summary_path)
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for variant, label in zip(VARIANTS, LABELS):
        rows = sorted((row for row in summary if row["variant"] == variant),
                      key=lambda row: int(row["epoch"]))
        if not rows:
            continue
        epochs = [int(row["epoch"]) for row in rows]
        means = [float(row["mean_val_tumor_dice"]) for row in rows]
        sds = [float(row["sd_val_tumor_dice"]) for row in rows]
        ax.plot(epochs, means, marker="o", markersize=2.5, linewidth=1.5, label=label)
        ax.fill_between(epochs, [m - s for m, s in zip(means, sds)],
                        [m + s for m, s in zip(means, sds)], alpha=.12)
    ax.set(title="LiTS validation tumor Dice across training epochs",
           xlabel="Epoch", ylabel="Validation tumor Dice", xlim=(1, 20), ylim=(0, 1))
    ax.grid(alpha=.25); ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(output / "lits_training_history.png", dpi=180); plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "plots")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metric_rows = read_rows(args.results / "five_seed_comparison" / "all_metrics_per_seed.csv")
    plot_seed_dice(metric_rows, args.output)
    plot_lesions(read_rows(args.results / "five_seed_comparison" / "all_lesions_per_seed.csv"), args.output)
    plot_precision_recall(metric_rows, args.output)
    plot_surface(metric_rows, args.output)
    plot_rvd(metric_rows, args.output)
    plot_surface_rvd(metric_rows, args.output)
    plot_training_history(args.results / "five_seed_comparison" / "training_history_summary.csv",
                          args.output)


if __name__ == "__main__":
    main()
