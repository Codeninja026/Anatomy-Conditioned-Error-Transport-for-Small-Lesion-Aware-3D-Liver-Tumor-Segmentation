"""Aggregate audited five-seed LiTS validation histories by epoch."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev


ROOT = Path(__file__).resolve().parents[1]
RUN_LAYOUT = {
    "full": ("MajorProj_5_seeds_10_20_final_trained", "seed{seed}/metrics/history.csv"),
    "anatomy_off": ("ablation_5_seeds_10_20_full_trained_completed/anatomy_off_10_20_epoch",
                    "seed{seed}/metrics/history.csv"),
    "verification_off": (
        "ablation_5_seeds_10_20_full_trained_completed/verification_off_10_20",
        "seed{seed}/metrics/history.csv"),
    "unet": ("baseline_5_seed_training_0_20_full", "seed{seed}/metrics/history.csv"),
}


def read_history(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    epochs = [int(row["epoch"]) for row in rows]
    if epochs != list(range(1, 21)):
        raise ValueError(f"Expected contiguous epochs 1-20 in {path}; got {epochs}")
    if any("val_tumor_dice" not in row for row in rows):
        raise ValueError(f"Missing val_tumor_dice in {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history-root", type=Path, default=ROOT.parent / "new_5_seeds")
    parser.add_argument("--output", type=Path,
                        default=ROOT / "results/five_seed_comparison/training_history_summary.csv")
    args = parser.parse_args()

    records = []
    for variant, (folder, pattern) in RUN_LAYOUT.items():
        histories = {}
        for seed in range(44, 49):
            path = args.history_root / folder / pattern.format(seed=seed)
            if not path.is_file():
                raise FileNotFoundError(path)
            histories[seed] = read_history(path)
        for epoch_idx in range(20):
            values = [float(histories[seed][epoch_idx]["val_tumor_dice"])
                      for seed in sorted(histories)]
            records.append({
                "variant": variant,
                "epoch": epoch_idx + 1,
                "n_seeds": len(values),
                "mean_val_tumor_dice": mean(values),
                "sd_val_tumor_dice": stdev(values),
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(f"Wrote {len(records)} audited model-epoch summaries to {args.output}")


if __name__ == "__main__":
    main()
