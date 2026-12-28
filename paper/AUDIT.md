# Colorectal release audit

## DICOM inventory and conversion

The authorized Kaggle copy of the TCIA Colorectal-Liver-Metastases collection
was available locally for this audit. It contained 197 CT series, 197 unique
patient identifiers and study UIDs, and 420 SEG objects. Every SEG referenced
exactly one CT series; all CT series had at least one SEG, and 196 had multiple
SEG objects. The objects were marked automatic (197), manual (196), or
semiautomatic (27). The metadata contained liver and tumor labels, but this
does not establish semantic annotation completeness.

Among 230 aligned pairwise mask comparisons, 17 pairs were exact matches and
213 differed; median tumor Dice was 0.7382. No alternatives were unioned. The
revised converter uses manual SEG objects only and keeps distinct references
separate. The 180 evaluated cases each have one manual reference. The audit
found no case where the first SEG lacked a liver or tumor label present in a
later object, but this label-level check does not establish mask completeness.

Sixteen CT series were excluded for irregular slice spacing; one additional
series had valid geometry but no manual SEG. Thirty-four SEG frame positions
in the irregular-spacing series did not map to CT planes. The previous 180-case
evaluation set matches the revised manual-reference cohort. All 181 prepared
CT NIfTI files were byte-identical across the prior and corrected conversions;
180 were retained for evaluation.

## Model and evaluation provenance

The original 20 ZIPs contain matched 180-case records for four variants and
seeds 44–48. Their archived primary results specify argmax and no TTA. SHA-256
checks verified all 15 ACET-family checkpoints against the training hashes in
the model index. The five U-Net checkpoints have no training hashes in that
index. The corrected evaluation is being rerun from frozen checkpoints with
the manual references; its outputs record Stage 2 checkpoint/config hashes,
Stage 1 checkpoint/config hashes, and the ROI-manifest hash.

The colorectal inference policy uses a fixed Stage 1 ROI probability cutoff
of 0.30 and a 50 mm margin, Stage 2 argmax labels, and no TTA. Colorectal data
was not used for training, checkpoint selection, or threshold tuning. Paired
bootstrap intervals average each patient's difference across the five seeds
before resampling patients; they are conditional on these trained seeds and
the fixed cohort.

The image-level LiTS-to-colorectal overlap screen is still in progress. No
cross-cohort independence claim is made. Exact slice matching cannot rule out
resampling, cropping, interpolation, or intensity changes.

## Sources

Source: [TCIA Colorectal-Liver-Metastases](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/), DOI 10.7937/QXK2-QG03. Cite Simpson et al., *Scientific Data* (2024), DOI [10.1038/s41597-024-02981-2](https://doi.org/10.1038/s41597-024-02981-2). TCIA lists CC BY 4.0. The [Kaggle colorectal copy](https://www.kaggle.com/datasets/codeninjalucky/colorectal-liver-tumor-dataset) is used as a preparation source with attribution to TCIA. The combined [Kaggle LiTS copy](https://www.kaggle.com/datasets/codeninjalucky/livetumor-dataset-lits-3dircadb1-combined/data) contains legacy material; use only LiTS for training.
