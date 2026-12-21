"""Extract validation-selected checkpoints for src.paper_evaluate from the release ZIPs."""
import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVES = {
    "full": ("full_model_10_20_final.zip", "MajorProj_5_seeds_10_20_final_trained/seed{seed}"),
    "anatomy_off": ("trained_ablations_10_20_final.zip", "ablation_5_seeds_10_20_full_trained_completed/anatomy_off_10_20_epoch/seed{seed}"),
    "verification_off": ("trained_ablations_10_20_final.zip", "ablation_5_seeds_10_20_full_trained_completed/verification_off_10_20/seed{seed}"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archives", type=Path, required=True, help="Downloaded training_archives directory")
    parser.add_argument("--index", type=Path, required=True, help="Downloaded model_index.json")
    parser.add_argument("--variant", choices=ARCHIVES, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(44, 49)))
    parser.add_argument("--output", type=Path, required=True, help="New bundle directory")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(s not in range(44, 49) for s in args.seeds):
        parser.error("Seeds must be unique values from 44 through 48")
    index = {(r["variant"], r["seed"]): r for r in json.loads(args.index.read_text(encoding="utf-8"))}
    archive, prefix = ARCHIVES[args.variant]
    args.output.mkdir(parents=True, exist_ok=False)
    stage = args.output / "assets" / "stage1"
    stage.mkdir(parents=True)
    shutil.copy2(ROOT / "assets" / "stage1" / "roi_manifest.json", stage / "roi_manifest.json")
    with zipfile.ZipFile(args.archives / archive) as source:
        for seed in args.seeds:
            run = args.output / "runs" / "acet_stage2_5seed" / f"seed_{seed}"
            (run / "checkpoints").mkdir(parents=True)
            (run / "metrics").mkdir()
            member = prefix.format(seed=seed)
            (run / "config.json").write_bytes(source.read(member + "/config.json"))
            (run / "metrics" / "history.json").write_bytes(source.read(member + "/metrics/history.json"))
            digest = hashlib.sha256()
            with source.open(member + "/checkpoints/best.pt") as src, (run / "checkpoints" / "best.pt").open("wb") as dst:
                for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
                    dst.write(block)
                    digest.update(block)
            expected = index[args.variant, seed]["training_checkpoint_sha256"]
            if digest.hexdigest() != expected:
                raise ValueError(f"Checkpoint hash mismatch for {args.variant} seed {seed}")
            print(f"Verified {args.variant} seed {seed}", flush=True)


if __name__ == "__main__":
    main()
