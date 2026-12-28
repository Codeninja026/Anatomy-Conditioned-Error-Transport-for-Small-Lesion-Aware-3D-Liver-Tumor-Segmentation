# ACET-Net for 3D liver tumor segmentation

ACET-Net is a residual 3D U-Net with anatomy-conditioned signed error transport in its skip connections. This release contains the LiTS-only training/evaluation code, the audited 180-case colorectal external evaluation, frozen checkpoint references, the manuscript source/PDF, and a two-stage web demonstration.

## Data and study design

Training and internal testing use LiTS only. The combined Kaggle copy contains legacy non-LiTS material; select only the 131 LiTS CT and label pairs. The fixed split uses 83 training, 28 validation, and 20 test cases. The test set is not used for model selection or threshold tuning.

The external evaluation uses the TCIA [Colorectal-Liver-Metastases collection](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/), DOI [10.7937/QXK2-QG03](https://doi.org/10.7937/QXK2-QG03). Cite Simpson et al., *Scientific Data* (2024), DOI [10.1038/s41597-024-02981-2](https://doi.org/10.1038/s41597-024-02981-2). Colorectal data was not used for training, checkpoint selection, or threshold tuning. We do not claim cross-cohort independence; see the documented limitation in the colorectal audit.

## Results

LiTS values are voxel-pooled tumor Dice from full-volume inference without TTA. Colorectal values are patient-macro tumor Dice from predicted-ROI inference (180 matched prepared cases), also summarized across seeds. These aggregation protocols are different and the columns are not directly comparable.

| Model | LiTS test tumor Dice | Colorectal external tumor Dice |
|---|---:|---:|
| ACET-Net | **0.737 ± 0.030** | **0.5812 ± 0.0113** |
| Anatomy off | 0.746 ± 0.008 | 0.5799 ± 0.0071 |
| Verification off | 0.741 ± 0.017 | 0.5789 ± 0.0048 |
| U-Net | 0.746 ± 0.005 | 0.5716 ± 0.0074 |

The [LiTS comparison tables](results/five_seed_comparison/) preserve per-seed metrics, lesion-size summaries, training checks, and paired comparisons. The [colorectal audit and aggregate results](results/colorectal_evaluation/) report patient-macro metrics from predicted-ROI inference (Stage 1 cutoff 0.30, 50 mm margin; Stage 2 argmax; no TTA). Those metrics are not directly comparable to LiTS voxel-pooled full-volume scores.

![LiTS tumor Dice across seeds](assets/figures/lits_tumor_dice.png)

![LiTS lesion-size analysis](assets/figures/lits_lesion_size.png)

The colorectal audit, per-seed values, precision/recall, HD95, lesion-size summaries, checkpoint provenance, and conditional paired bootstrap intervals are in [`results/colorectal_evaluation/`](results/colorectal_evaluation/). The LiTS per-seed exports are in [`results/five_seed_comparison/`](results/five_seed_comparison/).

## Models

Download the [Hugging Face release](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET). It contains inference weights and configurations for full ACET-Net, anatomy-off and verification-off variants, the plain U-Net baselines, and the Stage 1 localizer. The model index lists checkpoint hashes. Training archives contain optimizer state; inference exports do not.

## Architecture and live two-stage flow

The model architecture and ACET skip cell are shown below. The released web demo is a cascade: Stage 1 is a plain 3D U-Net liver/foreground localizer; its predicted, padded ROI is transferred to Stage 2; Stage 2 is ACET-Net seed 44, which predicts background/liver/tumor labels inside that ROI.

![ACET-Net architecture and ACET cell](assets/figures/09_combined_architecture_plus_acet_cell.png)

![Stage-1 to Stage-2 volume workflow](assets/figures/08_workflow_ct_to_volume_flow.png)

![Live Stage-1 to Stage-2 demo on a 12.3 mm LiTS lesion](assets/demo/acet_12mm_two_stage_live.gif)

The GIF is a recorded run of the bundled LiTS-024 small-lesion example (12.3 mm reference lesion). It shows live Stage 1 patches, predicted-ROI transfer, Stage 2 patches, and the final reconstructed argmax output. It is an illustrative single-case recording, not an aggregate result.

## Run the web demo

The web application uses the Stage 1 localizer and full ACET-Net seed 44. Follow [web_app_full_model/README.md](web_app_full_model/README.md) for setup, requirements, and input files. The [weight downloader](web_app_full_model/scripts/download_weights.py) verifies the two demo weights.

The demo is a research illustration and has not been clinically validated.

## Reproduce

Start with [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for data setup, training, LiTS evaluation, colorectal conversion and evaluation, and model loading. Install the CUDA PyTorch build from `requirements.txt`. Use DataLoader workers at zero on Windows. Exact bitwise retraining is not guaranteed because resumed checkpoints do not preserve every random-number-generator state.

## Attribution

See [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md) for dataset terms and citations. Source patient images and patient-level colorectal outputs are not included in this repository.

## Release links

- Model weights and SHA-256 manifest: [Hugging Face model repository](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET)
- Code, figures, manuscript and audited aggregates: [GitHub repository](https://github.com/Codeninja026/Anatomy-Conditioned-Error-Transport-for-Small-Lesion-Aware-3D-Liver-Tumor-Segmentation)
- Internal dataset: [LiTS benchmark](https://competitions.codalab.org/competitions/17094) (use only the LiTS portion of any local combined copy)
- External dataset: [TCIA Colorectal-Liver-Metastases](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/)
- Manuscript: [`paper/main.pdf`](paper/main.pdf), with source in [`paper/main.tex`](paper/main.tex)
