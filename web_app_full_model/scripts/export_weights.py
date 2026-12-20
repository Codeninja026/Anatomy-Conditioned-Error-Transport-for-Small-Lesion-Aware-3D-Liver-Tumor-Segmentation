"""Export inference-only weights (model state_dict, no optimizer) into ../weights.

Run from anywhere:
    python export_weights.py [path_to_stage1_bestpt] [path_to_stage2_bestpt]

Defaults assume this script lives in <repo>/web_app_full_model/scripts and the
original checkpoints are found relative to the repo root. If weights already
exist in ../weights they are left untouched unless --force is given.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
APP_ROOT = HERE.parent
WEIGHTS = APP_ROOT / "weights"
REPO_ROOT = APP_ROOT.parent

STAGE1_SRC = REPO_ROOT / "assets" / "stage1" / "best.pt"
STAGE2_SRC = (
    REPO_ROOT
    / "new_5_seeds"
    / "MajorProj_5_seeds_10_20_final_trained"
    / "seed44"
    / "checkpoints"
    / "best.pt"
)


def export(src: Path, dst_name: str, force: bool) -> Path:
    dst = WEIGHTS / dst_name
    if dst.exists() and not force:
        print(f"exists, skipping: {dst}")
        return dst
    if not src.exists():
        raise FileNotFoundError(f"checkpoint not found: {src}")
    print(f"loading {src} ...")
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    torch.save({"model": state, "inference_only": True, "source": str(src)}, dst)
    size_mb = dst.stat().st_size / 1e6
    print(f"wrote {dst} ({size_mb:.1f} MB, {len(state)} tensors)")
    return dst


def main() -> None:
    force = "--force" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    s1 = Path(args[0]) if len(args) > 0 else STAGE1_SRC
    s2 = Path(args[1]) if len(args) > 1 else STAGE2_SRC
    export(s1, "stage1_unet16.pt", force)
    export(s2, "stage2_acet_seed44.pt", force)
    print("done.")


if __name__ == "__main__":
    main()
