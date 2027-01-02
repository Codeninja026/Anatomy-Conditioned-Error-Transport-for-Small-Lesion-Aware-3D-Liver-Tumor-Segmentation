# Colorectal external evaluation (LAS-corrected)

This directory contains the **LAS-corrected** aggregate results, non-identifying
DICOM integrity audit, and `Colorectal_all_5_seed_testing_results_LAS/` (20
per-seed ZIP archives covering 4 variants x seeds 44 to 48, 180 matched
patients per run, and four byte-identical `predicted_roi.json` manifests). No
source CT images or real patient identifiers are included; per-patient JSONs
use anonymized hash IDs (e.g., `Colorectal-00721fde986868bd`).

Only LAS-corrected results in this directory are current. Earlier non-LAS
colorectal metrics are deprecated and removed from the canonical release path.
Frozen model checkpoints are unchanged.

## Orientation and evaluation protocol

- **Dataset**: TCIA Colorectal-Liver-Metastases collection (DOI
  [10.7937/QXK2-QG03](https://doi.org/10.7937/QXK2-QG03)), Simpson et al.,
  *Scientific Data* (2024), DOI
  [10.1038/s41597-024-02981-2](https://doi.org/10.1038/s41597-024-02981-2).
  Used strictly for external evaluation (never training, model selection, or
  threshold tuning).
- **LAS reorientation**: Both CT volumes and reference masks were reoriented
  from their NIfTI affine to the LiTS-compatible `('L','A','S')` convention
  before inference using the identical transform. All 180 Stage-1 ROI boxes
  shifted relative to the earlier non-LAS run; all four variants share the
  exact same `predicted_roi.json` (SHA-256
  `d234c2330aec454e3037ebb9ebc3765e404505b966b80d1ef13c0f358cb61b93`).
- **Inference**: Frozen Stage-1 liver ROI (`p >= 0.30`, `50 mm` axis margin,
  fixed pre-evaluation defaults), frozen Stage-2 LiTS checkpoints (seeds 44 to
  48), `argmax` thresholding, and no TTA (`tta: false`). Reference masks are
  never provided as model inputs.
- **Aggregation**: Patient-macro means within each seed across 180 matched
  cases, summarized as mean and sample SD across five seeds. Paired patient
  bootstrap intervals (5,000 resamples, seed 42) average each patient's
  difference over the five seeds first and condition on those checkpoints and
  fixed cohort.

## Summary (5-seed mean ± sample SD, n = 180)

| Variant | Liver Dice | Tumor Dice | Precision | Recall | HD95 (med), mm |
|---|---:|---:|---:|---:|---:|
| ACET-full | 0.937 ± 0.002 | 0.616 ± 0.004 | 0.664 ± 0.015 | 0.640 ± 0.011 | 44.9 ± 1.8 (21.3) |
| ACET-anatomy-off | 0.936 ± 0.002 | 0.615 ± 0.006 | 0.670 ± 0.010 | 0.636 ± 0.012 | 43.5 ± 2.1 (21.2) |
| ACET-verification-off | 0.937 ± 0.002 | 0.613 ± 0.005 | 0.660 ± 0.013 | 0.640 ± 0.008 | 44.8 ± 2.3 (25.3) |
| 3D U-Net baseline | 0.934 ± 0.001 | 0.614 ± 0.007 | 0.663 ± 0.018 | 0.638 ± 0.005 | 46.6 ± 4.9 (25.3) |

Paired patient bootstrap tumor Dice differences (95% CI, 5,000 resamples):
- ACET-full minus anatomy-off: `+0.0014` (`-0.0020` to `+0.0049`)
- ACET-full minus verification-off: `+0.0029` (`-0.0010` to `+0.0068`)
- ACET-full minus 3D U-Net: `+0.0019` (`-0.0026` to `+0.0063`)

## Documented audit status and limitations

- Prior DICOM inventory audit (`data_integrity_audit.json`): 197 CT series,
  420 SEG objects (197 automatic, 196 manual, 27 semiautomatic), 16 excluded
  for irregular slice spacing, 1 valid-geometry series lacking a manual SEG,
  180 single-manual-SEG cases retained.
- All 20 Stage-2 checkpoints (15 ACET-family and 5 U-Net) and Stage-1
  `best.pt` match local training files and are indexed in
  `checkpoint_provenance_las.json` and `model_index.json`.
- No image-level comparison was performed between LiTS and TCIA Colorectal to
  exclude shared patients.
