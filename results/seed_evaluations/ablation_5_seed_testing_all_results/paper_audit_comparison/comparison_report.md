# Five-seed evaluation audit and full-model comparison

**Assessment: ready to begin a cautious paper draft; not ready for final submission claims.**

## Coverage and integrity

| Group | Training | Evaluation | Checkpoint provenance |
|---|---:|---:|---|
| Full ACET-Net | Seeds 44–48, 20 epochs each | 5/5 seeds; four conditions per seed; 20 patients per condition | All evaluation checkpoint SHA-256 values match the corresponding saved `best.pt` |
| `anatomy_off` | Seeds 44–48, 20 epochs each | 5/5 seeds; four conditions per seed; 20 patients per condition | All hashes match |
| `verification_off` | Seeds 44–48, 20 epochs each | 5/5 seeds; four conditions per seed; 20 patients per condition | All hashes match |

All 15 evaluation archives pass ZIP CRC checks and include completion markers, metadata, per-patient results, summaries, qualitative output, and efficiency records. Recomputed patient-macro metrics, pooled confusion-count metrics, and lesion-size aggregates match the saved summaries. The LiTS test cohort matches the common saved 83/28/20 split (split seed 42); the same 20 external 3DIRCADb cases are used for every run.

## Primary comparison: no TTA

Raw columns are the mean of each seed's patient-macro metric, reported as mean ± sample SD across five seeds. The Δ columns use matched patients within each seed, then summarize the five seed-level mean differences (ablation − full) as mean ± sample SD. These are descriptive comparisons, not significance tests. Paired patient counts vary by metric because some metrics are undefined for particular cases.

| Cohort | Ablation | Full tumor Dice | Ablation tumor Dice | Paired Δ Dice | Full precision | Ablation precision | Paired Δ precision | Full recall | Ablation recall | Paired Δ recall | Paired patients/seed, range |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| LiTS internal | anatomy_off | 0.508 ± 0.027 | 0.512 ± 0.024 | +0.004 ± 0.028 | 0.512 ± 0.026 | 0.532 ± 0.027 | +0.014 ± 0.040 | 0.663 ± 0.025 | 0.649 ± 0.029 | −0.014 ± 0.047 | 18–19 |
| LiTS internal | verification_off | 0.508 ± 0.027 | 0.512 ± 0.020 | +0.003 ± 0.021 | 0.512 ± 0.026 | 0.507 ± 0.012 | −0.000 ± 0.015 | 0.663 ± 0.025 | 0.655 ± 0.031 | −0.008 ± 0.018 | 18–19 |
| 3DIRCADb external | anatomy_off | 0.453 ± 0.022 | 0.451 ± 0.016 | −0.002 ± 0.015 | 0.543 ± 0.027 | 0.543 ± 0.037 | +0.000 ± 0.014 | 0.538 ± 0.025 | 0.534 ± 0.011 | −0.004 ± 0.032 | 15–19 |
| 3DIRCADb external | verification_off | 0.453 ± 0.022 | 0.445 ± 0.013 | −0.014 ± 0.007 | 0.543 ± 0.027 | 0.539 ± 0.013 | −0.010 ± 0.013 | 0.538 ± 0.025 | 0.528 ± 0.019 | −0.010 ± 0.016 | 15–18 |

## TTA and lesion-size results

TTA is a separate inference condition and must not be combined with the primary no-TTA result. Tumor Dice for full ACET-Net is 0.531 ± 0.022 on LiTS with TTA and 0.487 ± 0.025 on 3DIRCADb with TTA. The ablations have slightly lower TTA tumor Dice: anatomy_off 0.527 (LiTS) / 0.475 (3DIRCADb), verification_off 0.528 / 0.481. Full per-metric tables are in `across_seed_comparison_summary.csv`; matched case results are in `paired_across_seed_summary.csv`.

The saved lesion-size recall aggregates were recomputed and match. The large-lesion band has only six lesions per cohort, so those subgroup values are fragile. Use cohort-level `lesion_size_metrics` for lesion-size writing.

## Findings and readiness

- Neither ablation consistently outperforms full ACET-Net. The internal no-TTA Dice differences are small relative to the five-seed variation. Anatomy-off increases mean internal precision but lowers recall; verification-off is similar in Dice and lower in precision/recall. External no-TTA Dice leans toward the full model.
- The earlier internal precision target of 0.60 is not met without TTA: full is about 0.512, anatomy-off 0.532, and verification-off 0.507. Do not present the external TTA precision result as if it were the primary internal result.
- There are 10 row-level `lesion_details.hit` mismatches among 6,600 saved lesion-detail rows. The cohort lesion-size aggregates recompute correctly. Do not cite individual `lesion_details.hit` rows unless corrected and re-exported.
- Full-model configs store `val_batch_size` as null. The current parser default is 2, but the saved config alone cannot prove whether the original run overrode it. Resume checkpoints also omit RNG state, so resumed runs are not bit-for-bit equivalent to uninterrupted runs.
- The verification_off seed44 history folder typo was handled by copying its contents into canonical `metrics/`; the original `metriics/` folder was preserved.
- The reviewer gate has been updated for these verified runs. This audit does not cover F0, F2, or A2, so the broader planned ablation matrix is not complete.
- Five seeds and these fixed small cohorts support descriptive reporting only. Do not make significance or generalization claims without a planned patient/seed-aware statistical analysis and independent cohort evidence.

**Recommendation:** proceed with a cautious draft of these results and clearly state the limitations above. Do not claim either ablation is better overall or that the full planned matrix is complete. Resolve the lesion-detail export issue before using per-lesion examples, and record the exact training commands/code revision before submission.

## Audit files

- `seed_archive_audit.csv` — ZIP and per-seed evaluation checks.
- `training_run_audit.csv` — run configs, histories, splits, and checkpoint selection.
- `per_patient_paired_comparison.csv`, `paired_seed_metrics.csv`, `paired_across_seed_summary.csv` — matched patient comparisons.
- `per_seed_full_vs_ablation.csv`, `across_seed_comparison_summary.csv` — raw summary metric comparisons.
- `audit_manifest.json` — coverage and integrity metadata.
- `visual_spotchecks/` — representative qualitative grids.
