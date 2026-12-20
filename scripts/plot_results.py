"""Plot the released five-seed metrics without accessing patient data."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("full", "anatomy_off", "verification_off")
LABELS = ("Full", "Anatomy off", "Verification off")
COHORTS = ("LiTS", "3DIRCADb")


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def plot_seed_dice(rows, output):
    values = defaultdict(list)
    for row in rows:
        if row["inference"] == "No TTA" and row["class"] == "tumor":
            values[row["cohort"], row["variant"]].append(float(row["dice"]))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, cohort in zip(axes, COHORTS):
        for index, variant in enumerate(VARIANTS):
            scores = values[cohort, variant]
            if not scores:
                continue
            ax.scatter([index] * len(scores), scores, s=24, zorder=3)
            ax.errorbar(index, mean(scores), yerr=stdev(scores) if len(scores) > 1 else 0,
                        fmt="k_", capsize=5, zorder=4)
        ax.set(title=cohort, xticks=range(len(LABELS)), xticklabels=LABELS)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Pooled tumor Dice")
    fig.tight_layout()
    fig.savefig(output / "seed_dice.png", dpi=180)
    plt.close(fig)


def plot_lesions(rows, output):
    values = defaultdict(list)
    for row in rows:
        if row["inference"] == "No TTA":
            values[row["cohort"], row["variant"], row["band"]].append(float(row["detection"]))
    bands = ("small_lt_15mm", "medium_15_to_40mm", "large_gt_40mm")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, cohort in zip(axes, COHORTS):
        for variant, label in zip(VARIANTS, LABELS):
            scores = [values[cohort, variant, band] for band in bands]
            ax.plot(range(len(bands)), [mean(s) if s else float("nan") for s in scores],
                    marker="o", label=label)
        ax.set(title=cohort, xticks=range(len(bands)), xticklabels=("<15 mm", "15–40 mm", ">40 mm"))
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Mean lesion detection rate across seeds")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "lesion_detection.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "plots")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_seed_dice(read_rows(args.results / "per_seed_metrics.csv"), args.output)
    plot_lesions(read_rows(args.results / "per_seed_lesions.csv"), args.output)


if __name__ == "__main__":
    main()
