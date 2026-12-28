# ACET-Net for 3D liver tumor segmentation

ACET-Net is a residual 3D U-Net with anatomy-conditioned signed error transport in its skip connections. This repository contains the training code, evaluation code, LiTS results, audited colorectal external results, reproducibility records, and a research web demonstration.

## Data and study design

Training and internal testing use LiTS only. The combined [Kaggle dataset](https://www.kaggle.com/datasets/codeninjalucky/livetumor-dataset-lits-3dircadb1-combined/data) contains legacy non-LiTS material; select only the 131 LiTS CT and label pairs. The fixed split uses 83 training, 28 validation, and 20 test cases. The test set is not used for model selection or threshold tuning.

The external evaluation uses the TCIA [Colorectal-Liver-Metastases collection](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/), DOI [10.7937/QXK2-QG03](https://doi.org/10.7937/QXK2-QG03). Cite Simpson et al., *Scientific Data* (2024), DOI [10.1038/s41597-024-02981-2](https://doi.org/10.1038/s41597-024-02981-2). Colorectal data was not used for training, checkpoint selection, or threshold tuning. We do not claim the cohorts are independent; see the documented overlap limitation in the colorectal audit.

## Results

LiTS values are voxel-pooled tumor Dice from full-volume inference without TTA, mean and sample SD across five seeds.

| Model | LiTS tumor Dice |
|---|---:|
| ACET-Net | 0.737 ± 0.030 |
| Anatomy off | 0.746 ± 0.008 |
| Verification off | 0.741 ± 0.017 |
| U-Net | 0.746 ± 0.005 |

The [LiTS comparison tables](results/five_seed_comparison/) preserve per-seed metrics, lesion-size summaries, training checks, and paired comparisons. The [colorectal audit and aggregate results](results/colorectal_evaluation/) report patient-macro metrics from predicted-ROI inference (Stage 1 cutoff 0.30, 50 mm margin; Stage 2 argmax; no TTA). Those metrics are not directly comparable to LiTS voxel-pooled full-volume scores.

![LiTS tumor Dice across seeds](assets/figures/lits_tumor_dice.png)

![LiTS lesion-size analysis](assets/figures/lits_lesion_size.png)

## Models

Download the [Hugging Face release](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET). It contains inference weights and configurations for full ACET-Net, anatomy-off and verification-off variants, the plain U-Net baselines, and the Stage 1 localizer. The model index lists checkpoint hashes. Training archives contain optimizer state; inference exports do not.

## Run the web demo

The web application uses the Stage 1 localizer and full ACET-Net seed 44. Follow [web_app_full_model/README.md](web_app_full_model/README.md) for setup, requirements, and input files. The [weight downloader](web_app_full_model/scripts/download_weights.py) verifies the two demo weights.

![CT-to-volume workflow](assets/figures/08_workflow_ct_to_volume_flow.png)

The demo is a research illustration and has not been clinically validated.

## Reproduce

Start with [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for data setup, training, LiTS evaluation, colorectal conversion and evaluation, and model loading. Install the CUDA PyTorch build from `requirements.txt`. Use DataLoader workers at zero on Windows. Exact bitwise retraining is not guaranteed because resumed checkpoints do not preserve every random-number-generator state.

## Attribution

See [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md) for dataset terms and citations. Source patient images and patient-level colorectal outputs are not included in this repository.
