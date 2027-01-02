# Reproducing ACET-Net

## Environment and LiTS data

Use Python 3.14 and the CUDA PyTorch build from `requirements.txt`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Place the 131 labelled LiTS pairs as `volume-N.nii` and `segmentation-N.nii` beneath `dataset/Lits`. The combined Kaggle dataset has legacy non-LiTS material; use only the LiTS subdirectory for training. The fixed split uses seed 42 with 83 training, 28 validation, and 20 test cases. Preprocessing clips CT values to [-100, 250] HU, resamples in-plane to 256 × 256, and targets 1.5 mm z spacing. Clear the cache if preprocessing changes.

## Training

Stage 1 is a binary foreground localizer. Train it as a plain 3D U-Net with the foreground union loss. Stage 2 trains ACET-Net on LiTS using ROI-guided patch sampling. See [how_to_train.md](how_to_train.md) and [NewArchitecture.md](NewArchitecture.md) for canonical commands and architecture details.

The five-seed experiments used seeds 44–48, the same patient split, and 20 epochs. Checkpoint selection used validation data. The held-out LiTS test set and colorectal cohort do not tune thresholds or select checkpoints. Resumed training may not reproduce bitwise weights because every RNG state was not stored.

## Checkpoints

The [Hugging Face repository](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET) contains inference exports and configurations for full, anatomy-off, verification-off, and U-Net models, plus the Stage 1 localizer. `model_index.json` records training checkpoint hashes. Use `hf download` to retrieve a selected checkpoint and its matching configuration.

## LiTS evaluation

Evaluate a validation-selected `best.pt` checkpoint on the fixed LiTS test split without TTA:

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --run <run-name> --split test --checkpoint best.pt
```

Inference reconstructs full volumes from overlapping patches. The reported overlap metrics pool voxel counts within each seed, then summarize the five seed-level values as mean and sample SD. Surface metrics are computed per patient and averaged over defined surfaces.

## Colorectal external evaluation

Download the TCIA Colorectal-Liver-Metastases collection or its [Kaggle preparation copy](https://www.kaggle.com/datasets/codeninjalucky/colorectal-liver-tumor-dataset). Keep the DICOM data outside the repository. Convert the CT and linked SEG objects with the geometry-aware LAS converter (`src/prepare_colorectal.py`), which reorients both CT and mask identically from their NIfTI affine to `('L','A','S')` and records `"orientation": "LAS"` in each `ready.json`. `src/evaluate_colorectal.py` rejects non-LAS prepared cases so stale non-LAS files cannot be silently reused. The primary reference policy uses `SegmentAlgorithmType=MANUAL`; automatic and semiautomatic segmentations are not combined with the manual masks.

```powershell
.\.venv\Scripts\python.exe -m src.prepare_colorectal --data <dicom-directory> --out <prepared-directory>
.\.venv\Scripts\python.exe -m src.evaluate_colorectal --data <prepared-directory> --models <frozen-models> --work <evaluation-output> --variants full,anatomy_off,verification_off,unet --seeds 44,45,46,47,48 --batch-size 2
.\.venv\Scripts\python.exe scripts/build_colorectal_release.py --work <evaluation-output> --models <frozen-models> --model-index <model_index.json> --output results/colorectal_evaluation
```

The primary evaluation uses a fixed Stage 1 ROI probability cutoff of 0.30 with a 50 mm margin, argmax Stage 2 labels, and no TTA. No threshold is tuned on colorectal data. Metrics are patient-macro within each seed, then summarized across seeds. This differs from LiTS voxel-pooled full-volume inference. The paired bootstrap averages each patient's paired differences over the five trained seeds before resampling patients. Its intervals condition on those seeds and this cohort; they do not measure new training-split uncertainty. The data audit and known limitations are documented in `results/colorectal_evaluation/README.md`.

## Result files

`results/five_seed_comparison/` contains LiTS-only seed summaries, lesion-size aggregates, efficiency records, and training checks. `results/colorectal_evaluation/` contains aggregate external metrics, paired intervals, checkpoint hashes, and the non-identifying audit summary. Patient-level files, raw images, and patient identifiers are not included.

## Plotting the released results

The publication figures are generated with Python/Matplotlib from the aggregate CSV exports. From the repository root:

```powershell
.\.venv\Scripts\python.exe scripts/plot_results.py --results results --output assets/figures
```

This regenerates the LiTS Dice, precision/recall, lesion-size, ASD/HD95, and RVD figures. The five-seed validation-history plot uses `results/five_seed_comparison/training_history_summary.csv`, a non-patient-level summary of the audited 20-epoch histories. In the original project workspace, regenerate that summary with `scripts/build_training_history_summary.py --history-root ..\new_5_seeds` before plotting. The release source history audit records contiguous 20-epoch logs for seeds 44--48 for all four variants.
