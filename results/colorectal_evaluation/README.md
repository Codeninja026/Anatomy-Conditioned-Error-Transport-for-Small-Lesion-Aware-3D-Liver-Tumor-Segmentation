# Colorectal external evaluation

This directory contains aggregate results for four frozen model variants and
seeds 44–48, the non-identifying DICOM integrity audit, and the
`Colorectal_all_5_seed_testing_results/` archive folder (20 per-seed result
ZIPs and four `predicted_roi.json` manifests). No source CT images or real
patient identifiers are included; per-patient metric JSONs inside the seed
archives use anonymized hash IDs (e.g., `Colorectal-00721fde986868bd`).

## Evaluation protocol

The TCIA Colorectal-Liver-Metastases collection was accessed through the
user-provided Kaggle preparation copy. Stage 1 predicted liver ROIs; Stage 2
ran within those ROIs. Stage 1 used a fixed 0.30 probability cutoff and a
50 mm margin (the pre-existing defaults in `src/generate_rois.py`, fixed
prior to any colorectal evaluation to cover the full liver and peripheral
boundary tumors without external tuning); Stage 2 used argmax labels and no
test-time augmentation. Metrics
are computed per patient, averaged within each seed,
then summarized across five seeds. This is distinct from LiTS voxel-pooled
full-volume evaluation.

The paired bootstrap first averages each patient's paired tumor-Dice
difference across the five trained seeds, then resamples the 180 patients.
Intervals are conditional on these checkpoints and the fixed prepared cohort;
they do not include retraining or split uncertainty.

The evaluation metadata records SHA-256 hashes for each Stage 2 checkpoint and
configuration, the shared Stage 1 checkpoint and configuration, and the
predicted-ROI manifest. The release builder checks those hashes against the
local frozen files. Fifteen ACET-family checkpoint hashes also match the
training hashes in `model_index.json`; the five U-Net checkpoints are not
listed there, so their saved evaluation hashes do not independently establish
training-time provenance.

## DICOM integrity audit

The local source inventory found 197 CT series, 197 distinct patient
identifiers and study UIDs, and 420 SEG objects. Every SEG referenced exactly
one CT series; each CT series had at least one SEG, and 196 had multiple SEG
objects. The objects were marked automatic (197), manual (196), or
semiautomatic (27). Metadata contained liver and tumor labels, but that does
not prove semantic annotation completeness.

Among 230 aligned pairwise mask comparisons, 17 pairs were exact matches and
213 differed; the median pairwise tumor Dice was 0.7382. SEG alternatives were
not unioned. The primary reference policy uses manual SEG objects and averages
distinct manual references within a patient after exact-mask deduplication.
All 180 evaluated cases have one manual reference. The audit found no case in
which the first SEG object lacked a liver or tumor label that appeared in a
later object. This label-level check does not establish that an annotation is
semantically complete; the distinct mask content and algorithm types still
make an explicit manual-reference policy necessary.

Sixteen CT series were excluded for irregular slice spacing. One additional
series had valid geometry but no manual SEG. All 181 prepared CT files were
byte-identical to the prior conversion; 180 were retained for the revised
manual-reference evaluation. The correction changes the reference policy
without changing CT inputs. The
audit also found 34 SEG frame positions that did not map to CT planes in the
irregular-spacing series.

## Files

- `Colorectal_all_5_seed_testing_results/`: uploaded folder containing
  `full/`, `anatomy_off/`, `verification_off/`, and `unet/` subdirectories,
  each with five per-seed ZIP archives (seeds 44–48; 180 anonymized
  per-patient metric JSONs + `summary.json`) and its `predicted_roi.json`
  manifest. All four `predicted_roi.json` files are byte-identical (`anatomy_off`
  copied cleanly without the trailing space in the local filename).
- `data_integrity_audit.json`: aggregate DICOM, geometry, and exclusion counts.
- `aggregate_audit.json`: overall means and bootstrap intervals.
- `release_manifest.json`: dataset, inference, aggregate metrics, and provenance summary.
- `per_seed.csv`: patient-macro metrics and lesion-size aggregates per run.
- `paired_patient_bootstrap.csv`: paired patient bootstrap intervals.
- `checkpoint_provenance.csv` and `checkpoint_provenance.json`: checkpoint,
  configuration, Stage 1, and ROI-manifest SHA-256 checks.

Dataset attribution is recorded in the repository's
[`DATASET_ATTRIBUTION.md`](../../DATASET_ATTRIBUTION.md).
