# ACET-Net manuscript

Open main.tex in Overleaf with pdfLaTeX and BibTeX. The source uses a single-column A4 layout with Times-style text and numeric citations. Author information and declarations still need completion before submission. Apply the selected journal's instructions.

To rebuild numerical tables and figures from the released evaluation archives and training histories, run from the repository root:

    python paper/scripts/build_results.py --output paper

The script reads the 15 evaluation ZIPs under results/seed_evaluations and the histories in paper/training_records. The original architecture diagrams are supplied in paper/figures. Rebuilding scans uses the archived, de-identified slice arrays and follows DATASET_ATTRIBUTION.md. Rebuilding the manuscript PDF requires a LaTeX distribution with BibTeX. The generated CSV files and figures can vary slightly with plotting library versions.

To package the current manuscript for Overleaf, run from the repository root.

    python paper/scripts/package_overleaf.py --output ACET_Net_Journal_One_Column_Overleaf.zip
