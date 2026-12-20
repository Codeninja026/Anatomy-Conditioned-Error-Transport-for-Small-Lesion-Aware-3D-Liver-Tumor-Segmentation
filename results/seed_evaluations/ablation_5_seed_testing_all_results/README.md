# Five-seed ablation evaluation results

This folder keeps the two prioritized ablations separated. Each archive remains in its own folder and is paired with the full-model comparison/audit outputs.

## Layout

- `anatomy_off/` — evaluation ZIPs for seeds 44–48.
- `verification_off/` — evaluation ZIPs for seeds 44–48.
- `paper_audit_comparison/` — integrity audit, training provenance checks, paired and unpaired metric tables, comparison report, and representative qualitative grids.

The full-model evaluation archives and training runs are sourced from `new_5_seeds/5_seed_all_results_full` and the corresponding full training folder; they were not moved into either ablation folder. Original evaluation ZIPs were left unchanged.

## Start here

Read [`paper_audit_comparison/comparison_report.md`](paper_audit_comparison/comparison_report.md) for the assessment and comparison with full ACET-Net. Use `seed_archive_audit.csv` and `training_run_audit.csv` for seed-by-seed status. `audit_manifest.json` records the audit coverage and known caveats.

**Current status:** all 15 evaluation archives and 15 training runs (full, anatomy_off, verification_off; seeds 44–48) passed the documented integrity/provenance checks. This covers only these two ablations and the full model, not the full planned ablation matrix. Results are descriptive; see the report before drafting claims.
