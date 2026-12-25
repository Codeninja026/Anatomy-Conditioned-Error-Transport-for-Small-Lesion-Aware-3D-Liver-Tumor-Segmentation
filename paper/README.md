# Five-seed comparison manuscript

Open main.tex in Overleaf using pdfLaTeX and BibTeX. The manuscript compares
plain U-Net, full ACET-Net, anatomy off and verification off for seeds 44–48.
Primary evaluation uses full-volume Stage 2 inference without TTA. The external
primary analysis excludes a documented duplicate and uses 19 cases.

The numeric tables are in comparison_tables.tex. Figures are in figures/
and architecture_styles/. Aggregate per-seed metrics and training checks
are in ../results/five_seed_comparison/.

The PDF was built from the updated source. Complete author information,
declarations and venue formatting before submission. Confirm ROI manifest
equivalence, reconcile lesion-hit export discrepancies and re-profile FLOPs
before making those claims. The manuscript reports the observed tradeoffs.

Older scripts and tables in this directory describe the earlier three-model
study. They should not be used to regenerate this four-model manuscript.
