"""Export inference weights from a verified, extracted training checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

PATH_FIELDS = {"cache_root", "data_root", "drive_folder_id", "drive_path", "output_root", "roi_manifest"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--variant", choices=("full", "anatomy_off", "verification_off"), required=True)
    parser.add_argument("--seed", type=int, choices=range(44, 49), required=True)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    records = json.loads(args.index.read_text(encoding="utf-8"))
    record = next(r for r in records if r["variant"] == args.variant and r["seed"] == args.seed)
    run = args.bundle / "runs" / "acet_stage2_5seed" / f"seed_{args.seed}"
    checkpoint = run / "checkpoints" / "best.pt"
    if sha256(checkpoint) != record["training_checkpoint_sha256"]:
        raise ValueError("Training checkpoint checksum does not match the release index")
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    config = {key: value for key, value in config.items() if key not in PATH_FIELDS}
    if config.get("ablation") != args.variant or config.get("seed") != args.seed:
        raise ValueError("Configuration does not match the requested variant and seed")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    args.output.mkdir(parents=True, exist_ok=False)
    weights = args.output / "best.pt"
    torch.save({"model": state["model"], "inference_only": True, "variant": args.variant, "seed": args.seed}, weights)
    (args.output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (args.output / "SHA256SUMS").write_text(f"{sha256(weights)}  best.pt\n{sha256(args.output / 'config.json')}  config.json\n", encoding="utf-8")
    print(f"Exported {args.variant} seed {args.seed} to {args.output}")


if __name__ == "__main__":
    main()
