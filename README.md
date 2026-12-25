# ACET-Net for 3D liver tumor segmentation

## Updated five-seed comparison

The [aggregate results](results/five_seed_comparison/) compare plain U-Net,
full ACET-Net, anatomy off and verification off. The [five original U-Net
evaluation ZIPs](results/seed_evaluations/unet/) are available alongside the
[full and ablation evaluation archives](results/seed_evaluations/).
The full model showed higher pooled tumor recall and lower precision than U-Net
on both cohorts. The anatomy-off variant had the highest external pooled tumor
overlap. These results do not establish overall superiority of full ACET-Net.
The primary external analysis excludes one documented duplicate.

ACET-Net is a residual 3D encoder and decoder with anatomy-conditioned signed error transport in its skip connections. This repository contains the training and evaluation code, the five-seed results, and a two-stage web demonstration.

## Models

Download the [Hugging Face release](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET). The [full model](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET/tree/main/full), [anatomy-off](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET/tree/main/anatomy_off), and [verification-off](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET/tree/main/verification_off) directories contain inference weights and configurations for seeds 44–48. The [Stage 1 localizer](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET/blob/main/stage1/stage1_unet16.pt) is also available.

The [plain U-Net baseline checkpoints](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET/tree/main/unet)
are in `unet/seed44/best.pt` through `unet/seed48/best.pt`. Their published
SHA-256 hashes match the checkpoint hashes recorded in the evaluation exports.

The [training_archives directory](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET/tree/main/training_archives) contains four ZIP64 archives of the complete original training folders for epochs 0–10 and 10–20. These include training checkpoints and histories. The inference exports omit optimizer state. The model index and checksums are in the Hugging Face repository.

## Run the web demo

The web application uses the Stage 1 localizer and full ACET-Net seed 44. Follow [web_app_full_model/README.md](web_app_full_model/README.md) for prerequisites, setup, CPU or GPU operation, and input files. The [weight downloader](web_app_full_model/scripts/download_weights.py) restores and verifies the two demo weights.

![CT-to-volume workflow](assets/figures/08_workflow_ct_to_volume_flow.png)

![Recorded ACET-Net workflow for a 9.1 mm example](assets/demo/acet_9mm_workflow.gif)

The approximately 8-second animation shows an accelerated GPU run on de-identified LiTS-005. Its case-level tumor Dice is 0.731. The demo uses a localized cascade, while the paper reports full-volume Stage 2 evaluation. See [dataset attribution](DATASET_ATTRIBUTION.md) for data terms.

## Architecture and results

![ACET-Net architecture](assets/figures/09_combined_architecture_plus_acet_cell.png)

The primary no-TTA evaluation uses 20 held-out LiTS cases and 19 3DIRCADb cases after excluding one identified overlap. The five seeds share the same patient split. Pooled tumor Dice is mean ± sample SD across seeds.

| Variant | LiTS | 3DIRCADb |
|---|---:|---:|
| Plain U-Net | 0.746 ± 0.005 | 0.652 ± 0.022 |
| Full ACET-Net | 0.737 ± 0.030 | 0.639 ± 0.035 |
| Anatomy off | 0.746 ± 0.008 | 0.667 ± 0.025 |
| Verification off | 0.741 ± 0.017 | 0.639 ± 0.040 |

The full model is the reference for the component study. These pooled scores do not establish superiority over either ablation. The complete evaluation folders and analysis are in [results](results/). The historical audit includes all 20 external cases.

![Five-seed pooled tumor Dice](assets/figures/seed_dice.png)

![Lesion-size results](assets/figures/lesion_size.png)

## Reproduce and use the code

Start with [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for dataset preparation,
training, loading weights, evaluation bundles and limitations. The released
[evaluation archives](results/seed_evaluations/) and
[aggregate tables](results/five_seed_comparison/) contain the study results.

Install the pinned CUDA build of PyTorch using `requirements.txt`. The model factory is available as `src.model.get_model`. Recorded training used two data-loader workers. The documented Windows commands use zero workers, and exact bitwise retraining is not guaranteed.

## Data and citation

The original datasets are [LiTS](https://pmc.ncbi.nlm.nih.gov/articles/PMC10631490/) and [3DIRCADb](https://www.ircad.fr/research-and-development/data-sets/liver-segmentation-3d-ircadb-01/). The [combined Kaggle copy](https://www.kaggle.com/datasets/codeninjalucky/livetumor-dataset-lits-3dircadb1-combined) was assembled from the original sources. Follow the source terms and [attribution notice](DATASET_ATTRIBUTION.md). Cite the source publications and the ACET-Net manuscript when available. The web demo is a research demonstration and requires independent clinical validation.
