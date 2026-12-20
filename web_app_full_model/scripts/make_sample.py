"""Build the bundled demo CT (sample/demo_ct.nii.gz) from the local LiTS cache.

The cache stores window-normalized CT (0..1 after -100..250 HU windowing).
Multiplying back by 350 and subtracting 100 reconstructs equivalent HU values,
so the web pipeline's own window_ct() reproduces the cached normalized volume.
Crop = tumor-bearing slices +/- margin. Local demo only; do not publish the
sample publicly (LiTS is a research dataset).
"""
from __future__ import annotations

import json
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
APP_ROOT = HERE.parent
REPO_ROOT = APP_ROOT.parent
CACHE = REPO_ROOT / "cache" / "lits_cache"
PATIENT = "LiTS-003"
MARGIN = 22


def main() -> None:
    img = np.load(CACHE / f"{PATIENT}_image.npy", mmap_mode="r")
    lab = np.load(CACHE / f"{PATIENT}_label.npy", mmap_mode="r")
    meta = json.loads((CACHE / f"{PATIENT}.json").read_text())
    tumor_z = np.where(np.any(np.asarray(lab) == 2, axis=(0, 1)))[0]
    if len(tumor_z) == 0:
        raise RuntimeError(f"{PATIENT} has no tumor slices in cache")
    z0 = max(0, int(tumor_z.min()) - MARGIN)
    z1 = min(img.shape[2], int(tumor_z.max()) + MARGIN + 1)
    crop = np.asarray(img[:, :, z0:z1], dtype=np.float32)
    hu = np.clip(np.round(crop * 350.0 - 100.0), -100, 250).astype(np.int16)
    sx, sy, sz = [float(v) for v in meta["spacing"]]
    aff = np.diag([sx, sy, sz, 1.0])
    out = APP_ROOT / "sample" / "demo_ct.nii.gz"
    out.parent.mkdir(parents=True, exist_ok=True)
    nii = nib.Nifti1Image(hu, aff)
    nii.header.set_zooms((sx, sy, sz))
    nib.save(nii, str(out))
    print(f"wrote {out} shape={hu.shape} z={z0}:{z1} tumor_slices={len(tumor_z)} "
          f"size={out.stat().st_size/1e6:.1f} MB spacing=({sx:.3f},{sy:.3f},{sz:.3f})")


if __name__ == "__main__":
    main()
