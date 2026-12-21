"""Build the bundled demo patients in sample/ from the local LiTS cache.

Creates 7 real cases spanning lesion-size categories, each as:
  sample/<patient>_<category>.nii.gz       CT (HU, int16) cropped around the lesion
  sample/<patient>_<category>.gt.nii.gz    ground-truth mask (0 bg / 1 liver / 2 tumor)
  sample/manifest.json                     list consumed by the web UI sample picker

The cache stores window-normalized CT (0..1 after -100..250 HU windowing).
Reconstruction (norm*350-100) reproduces equivalent HU values, so the web
pipeline's own window_ct() sees the same data. Crops keep full 256x256 in-plane
and a z window around the lesion (margin 28 slices, min depth 48) for fast demos.
Local demo only — do NOT publish (LiTS is a research dataset).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
APP_ROOT = HERE.parent
REPO_ROOT = APP_ROOT.parent
CACHE = REPO_ROOT / "cache" / "lits_cache"
SAMPLE_DIR = APP_ROOT / "sample"

MARGIN = 28
MIN_DEPTH = 48

# patient, category key, category label, short title line
CASES = [
    ("LiTS-005", "micro_lt_10mm", "Micro < 10 mm", "single lesion near the detection limit"),
    ("LiTS-025", "tiny_volume_lt_200mm3", "Tiny volume < 200 mm³", "single 6.7 mm lesion, 159 mm³"),
    ("LiTS-024", "small_lt_15mm", "Small < 15 mm", "single lesion, 12.3 mm / 964 mm³"),
    ("LiTS-002", "medium_15_40mm", "Medium 15–40 mm", "single 25.3 mm lesion"),
    ("LiTS-036", "large_gt_40mm", "Large > 40 mm", "single 42.3 mm lesion"),
    ("LiTS-020", "multi_lesion", "Multi-lesion (3)", "three lesions, largest 9.8 mm"),
    ("LiTS-032", "no_tumor", "No tumor (control)", "liver-only negative control"),
]


def tumor_stats(lab: np.ndarray, spacing: tuple[float, float, float]) -> dict:
    from scipy import ndimage

    vox = float(np.prod(spacing))
    mask = lab == 2
    n = int(mask.sum())
    if n == 0:
        return {"lesion_count": 0, "max_diameter_mm": 0.0, "total_tumor_volume_mm3": 0.0}
    labels, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(3, 2))
    sizes = ndimage.sum(mask, labels, range(1, count + 1))
    diam = [2.0 * (3.0 * float(s) * vox / (4.0 * np.pi)) ** (1.0 / 3.0) for s in sizes]
    return {
        "lesion_count": int(count),
        "max_diameter_mm": round(float(max(diam)), 1),
        "total_tumor_volume_mm3": round(float(n * vox), 0),
    }


def choose_z(lab: np.ndarray, no_tumor: bool) -> tuple[int, int]:
    depth = lab.shape[2]
    if no_tumor:
        liver = np.where((lab == 1).any(axis=(0, 1)))[0]
        if len(liver) == 0:
            return 0, depth
        return max(0, int(liver.min()) - 2), min(depth, int(liver.max()) + 2)
    tz = np.where((lab == 2).any(axis=(0, 1)))[0]
    lo = max(0, int(tz.min()) - MARGIN)
    hi = min(depth, int(tz.max()) + 1 + MARGIN)
    if hi - lo < MIN_DEPTH:
        need = MIN_DEPTH - (hi - lo)
        lo = max(0, lo - need // 2)
        hi = min(depth, lo + MIN_DEPTH)
    return lo, hi


def main() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description="Generate local LiTS demo samples")
    parser.add_argument("--overwrite", action="store_true", help="Replace files with the generated sample names")
    args = parser.parse_args()
    targets = [SAMPLE_DIR / "manifest.json"]
    for pid, cat, _, _ in CASES:
        targets.extend((SAMPLE_DIR / f"{pid}_{cat}.nii.gz", SAMPLE_DIR / f"{pid}_{cat}.gt.nii.gz"))
    if not args.overwrite and any(path.exists() for path in targets):
        parser.error("Sample outputs already exist. Choose --overwrite to replace the named files.")

    manifest = {"samples": [], "generated_from": "LiTS cache", "note": "local demo only"}
    for pid, cat, cat_label, blurb in CASES:
        img = np.load(CACHE / f"{pid}_image.npy", mmap_mode="r")
        lab = np.asarray(np.load(CACHE / f"{pid}_label.npy", mmap_mode="r"))
        meta = json.loads((CACHE / f"{pid}.json").read_text())
        spacing = tuple(float(v) for v in meta["spacing"])
        z0, z1 = choose_z(lab, cat == "no_tumor")
        ct_crop = np.asarray(img[:, :, z0:z1], dtype=np.float32)
        gt_crop = lab[:, :, z0:z1].astype(np.uint8)
        hu = np.clip(np.round(ct_crop * 350.0 - 100.0), -100, 250).astype(np.int16)

        sx, sy, sz = spacing
        aff = np.diag([sx, sy, sz, 1.0])
        ct_name = f"{pid}_{cat}.nii.gz"
        gt_name = f"{pid}_{cat}.gt.nii.gz"
        nii = nib.Nifti1Image(hu, aff)
        nii.header.set_zooms((sx, sy, sz))
        nib.save(nii, str(SAMPLE_DIR / ct_name))
        gt = nib.Nifti1Image(gt_crop, aff)
        gt.header.set_zooms((sx, sy, sz))
        nib.save(gt, str(SAMPLE_DIR / gt_name))

        stats = tumor_stats(gt_crop, spacing)
        entry = {
            "id": pid,
            "category": cat,
            "category_label": cat_label,
            "title": f"{pid} · {blurb}",
            "ct": ct_name,
            "gt": gt_name,
            "patient_id": pid,
            "lesion_count": stats["lesion_count"],
            "max_diameter_mm": stats["max_diameter_mm"],
            "total_tumor_volume_mm3": stats["total_tumor_volume_mm3"],
            "z_range": [int(z0), int(z1)],
            "depth": int(z1 - z0),
            "spacing_xyz": [round(sx, 4), round(sy, 4), round(sz, 4)],
            "ct_size_mb": round((SAMPLE_DIR / ct_name).stat().st_size / 1e6, 2),
            "gt_size_mb": round((SAMPLE_DIR / gt_name).stat().st_size / 1e6, 2),
        }
        manifest["samples"].append(entry)
        print(f"{pid} {cat}: depth={entry['depth']} lesions={entry['lesion_count']} "
              f"maxD={entry['max_diameter_mm']}mm vol={entry['total_tumor_volume_mm3']}mm3 "
              f"ct={entry['ct_size_mb']}MB gt={entry['gt_size_mb']}MB")

    (SAMPLE_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    total = sum(p.stat().st_size for p in SAMPLE_DIR.glob("*.nii.gz")) / 1e6
    print(f"\nwrote {len(manifest['samples'])} samples, {total:.1f} MB total")


if __name__ == "__main__":
    main()
