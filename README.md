# ACET-Net for 3D liver tumor segmentation

ACET-Net is a residual 3D U-Net with anatomy-conditioned signed error transport for skip refinement. This release contains the LiTS-only training/evaluation code, the LAS-corrected 180-case colorectal external evaluation, release figures, frozen checkpoint references, and a two-stage web demonstration.

## Data and study design

Training and internal testing use LiTS only. The combined Kaggle copy contains legacy non-LiTS material; select only the 131 LiTS CT and label pairs. The fixed split uses 83 training, 28 validation, and 20 test cases. The test set is not used for model selection or threshold tuning.

The external evaluation uses the TCIA [Colorectal-Liver-Metastases collection](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/), DOI [10.7937/QXK2-QG03](https://doi.org/10.7937/QXK2-QG03). Cite Simpson et al., *Scientific Data* (2024), DOI [10.1038/s41597-024-02981-2](https://doi.org/10.1038/s41597-024-02981-2). Colorectal data are strictly for external evaluation and were not used for training, checkpoint selection, or threshold tuning. Both CT volumes and reference masks are reoriented from their NIfTI affine to the LiTS-compatible LAS convention (`('L','A','S')`) before inference using the identical transform. Only LAS-corrected results are current; earlier non-LAS colorectal metrics are deprecated and removed from the canonical release path. Per-seed LAS archives (180 matched cases, five seeds, frozen checkpoints, no TTA, argmax thresholding, anonymized hash IDs only) are available under [`results/colorectal_evaluation/Colorectal_all_5_seed_testing_results_LAS/`](results/colorectal_evaluation/Colorectal_all_5_seed_testing_results_LAS/). No raw patient images or real patient identifiers are included.

## Results

LiTS values are voxel-pooled tumor Dice from full-volume inference without TTA. Colorectal values are patient-macro tumor Dice from LAS-corrected predicted-ROI inference (180 matched prepared cases, frozen Stage-1 ROI cutoff 0.30, 50 mm margin, argmax, no TTA), also summarized across five seeds. These aggregation protocols are different and the columns are not directly comparable.

| Model | LiTS test tumor Dice | Colorectal LAS tumor Dice | Colorectal LAS liver Dice |
|---|---:|---:|---:|
| ACET-full (ours) | 0.737 ± 0.030 | 0.616 ± 0.004 | 0.937 ± 0.002 |
| ACET-anatomy-off (ours) | 0.746 ± 0.008 | 0.615 ± 0.006 | 0.936 ± 0.002 |
| ACET-verification-off (ours) | 0.741 ± 0.017 | 0.613 ± 0.005 | 0.937 ± 0.002 |
| 3D U-Net (ours) | 0.746 ± 0.005 | 0.614 ± 0.007 | 0.934 ± 0.001 |

Paired patient bootstrap 95% CIs on LAS colorectal tumor Dice (5,000 resamples, conditional on the five trained seeds and fixed cohort): ACET-full minus anatomy-off `+0.0014` (`-0.0020` to `+0.0049`), minus verification-off `+0.0029` (`-0.0010` to `+0.0068`), minus 3D U-Net `+0.0019` (`-0.0026` to `+0.0063`). All tumor Dice intervals span zero.

The [LiTS comparison tables](results/five_seed_comparison/) preserve per-seed metrics, lesion-size summaries, training checks, and paired comparisons. ASD is the mean physical distance between the predicted and reference 3D tumor surfaces, averaged over patients with two nonempty surfaces. Its patient-mean is 25--28 mm across variants because a few severe misses or oversized false-positive regions create very long distances; the mean of within-seed patient medians is about 5.8--6.5 mm. The ASD mean is tail-sensitive and does not describe a uniform boundary shift. The base-paper ASD is not directly comparable because the split, preprocessing, inference region, and aggregation are not aligned, so ASD is omitted from the cross-study comparison. RVD is pooled from tumor voxel counts within each seed. The [colorectal audit and aggregate results](results/colorectal_evaluation/) report patient-macro metrics from predicted-ROI inference (Stage 1 cutoff 0.30, 50 mm margin; Stage 2 argmax; no TTA). Those metrics are not directly comparable to LiTS voxel-pooled full-volume scores.

![LiTS tumor Dice across seeds](assets/figures/lits_tumor_dice.png)

![LiTS lesion-size analysis](assets/figures/lits_lesion_size.png)

![LiTS tumor surface and relative volume difference](assets/figures/lits_surface_rvd.png)

![LiTS validation tumor Dice training history](assets/figures/lits_training_history.png)

The validation-history plot summarizes 20 contiguous epochs from five audited seeds per model (mean and sample SD); it shows validation data, not held-out test performance. Python plotting code and the aggregate epoch CSV are in [`scripts/plot_results.py`](scripts/plot_results.py), [`scripts/build_training_history_summary.py`](scripts/build_training_history_summary.py), and [`results/five_seed_comparison/training_history_summary.csv`](results/five_seed_comparison/training_history_summary.csv).

The colorectal audit, per-seed values, precision/recall, HD95, lesion-size summaries, checkpoint provenance, conditional paired bootstrap intervals, and full per-seed LAS ZIP archives (`Colorectal_all_5_seed_testing_results_LAS/`, anonymized hash IDs) are in [`results/colorectal_evaluation/`](results/colorectal_evaluation/). The LiTS per-seed exports are in [`results/five_seed_comparison/`](results/five_seed_comparison/).

### Published LiTS comparison

For context, Song et al. ([Sensors 2025, 25, 1814](https://doi.org/10.3390/s25061814), Tables 7–8) report LiTS liver Dice 0.972 and tumor Dice 0.729 for ELANRes-MSCA-UNet, with tumor precision 0.564 and recall 0.508. Their Table 4 reports a U-Net tumor Dice of 0.583. ACET-full (ours) is numerically higher than those published rows in tumor Dice, precision and recall; within our own runs, the anatomy-off and 3D U-Net variants have higher pooled Dice and precision, and verification-off has marginally higher recall. The comparison is descriptive because the split, preprocessing, inference region and aggregation differ. Song et al. also report R2U-Net tumor Dice 0.683 in Table 8; it is not the same as a plain U-Net.

| LiTS method | Source | Liver Dice | Tumor Dice | Tumor precision | Tumor recall |
|---|---|---:|---:|---:|---:|
| ACET-full (ours) | This release | 0.952 ± 0.002 | **0.737 ± 0.030** | **0.741 ± 0.058** | **0.735 ± 0.005** |
| ACET-anatomy-off (ours) | This release | 0.953 ± 0.001 | 0.746 ± 0.008 | 0.761 ± 0.019 | 0.733 ± 0.005 |
| ACET-verification-off (ours) | This release | 0.952 ± 0.002 | 0.741 ± 0.017 | 0.746 ± 0.035 | 0.738 ± 0.001 |
| 3D U-Net (ours) | This release | 0.951 ± 0.002 | 0.746 ± 0.005 | 0.774 ± 0.014 | 0.721 ± 0.005 |
| ELANRes-MSCA-UNet | Song et al., Table 8 | 0.972 | 0.729 | 0.564 | 0.508 |
| U-Net | Song et al., Table 4 | — | 0.583 | 0.552 | 0.383 |

## Models

Download the [Hugging Face release](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET). It contains inference weights and configurations for full ACET-Net, anatomy-off and verification-off variants, the plain U-Net baselines, and the Stage 1 localizer. The model index lists checkpoint hashes. Training archives contain optimizer state; inference exports do not.

## Architecture and live two-stage flow

The model architecture and ACET skip cell are shown below. The released web demo is a cascade: Stage 1 is a plain 3D U-Net liver/foreground localizer; its predicted, padded ROI is transferred to Stage 2; Stage 2 is ACET-Net seed 44, which predicts background/liver/tumor labels inside that ROI.

![ACET-Net architecture and ACET cell](assets/figures/09_combined_architecture_plus_acet_cell.png)

![Stage-1 to Stage-2 volume workflow](assets/figures/08_workflow_ct_to_volume_flow.png)

![Full-screen live Stage-1 to Stage-2 demo](assets/demo/acet_9mm_workflow.gif)

The GIF is the full-screen browser recording of the bundled LiTS live demo. The ribbons make each phase explicit: preprocessing, Stage 1 localizer, predicted-ROI transfer, Stage 2 ACET-Net specialist, report, and slice review. It is an illustrative single-case recording, not an aggregate result.

## Run the web demo

The web application uses the Stage 1 localizer and full ACET-Net seed 44. Follow [web_app_full_model/README.md](web_app_full_model/README.md) for setup, requirements, and input files. The [weight downloader](web_app_full_model/scripts/download_weights.py) verifies the two demo weights.

The demo is a research illustration and has not been clinically validated.

## Reproduce

Start with [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for data setup, training, LiTS evaluation, colorectal conversion and evaluation, and model loading. Install the CUDA PyTorch build from `requirements.txt`. Use DataLoader workers at zero on Windows. Exact bitwise retraining is not guaranteed because resumed checkpoints do not preserve every random-number-generator state.

## Attribution

See [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md) for dataset terms and citations. Source patient images and real patient identifiers are not included in this repository (the colorectal archive folder uses anonymized hash IDs only).

## Release links

- Model weights and SHA-256 manifest: [Hugging Face model repository](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET)
- Code, release figures and audited aggregates: [GitHub repository](https://github.com/Codeninja026/Anatomy-Conditioned-Error-Transport-for-Small-Lesion-Aware-3D-Liver-Tumor-Segmentation)
- Internal dataset: [LiTS benchmark](https://competitions.codalab.org/competitions/17094) (use only the LiTS portion of any local combined copy)
- External dataset: [TCIA Colorectal-Liver-Metastases](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/)

## Checkpoint folders and configuration names

The release has exactly four model families: `full` is ACET-full (ours), `anatomy_off` is ACET-anatomy-off (ours), `verification_off` is ACET-verification-off (ours), and `unet` is 3D U-Net (ours). `anatomy_off` is therefore expected; it is one of the two controlled ACET ablations, not a fifth model.

The configuration keys `cerc_mode`, `cerc_dropout` and `cerc_warmup_epochs` are backward-compatible names for the signed error-transport correction cell used inside ACET. `cerc_dropout=0.2` is transport-path dropout during training, and `cerc_warmup_epochs=5` linearly ramps the correction scale during the first five epochs. They do not denote an extra released CERC model, and the frozen checkpoint weights are unchanged.
