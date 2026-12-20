# Training ACET-Net (Anatomy-Conditioned Error Transport Network)

This guide documents the full training commands, checkpoint resumption, and evaluation protocol for **ACET-Net** (and comparison models).

---

## 1. Primary Model: ACET-Net (Recommended)

**ACET-Net** features:
- **Base Width**: 32 channels (~26.4M parameters).
- **Residual Blocks**: Residual double-convs with InstanceNorm & SiLU across all encoder/decoder levels.
- **Bottleneck Attention**: Squeeze-and-Excitation (SE-3D) + Multi-Head Self-Attention (Transformer).
- **Skip Mechanism**: Anatomy-Conditioned Error Transport (`ACET`), modulating signed error disagreement with dynamically predicted soft liver probabilities (`P_liver`), filtering false positives outside the liver.
- **Final Readout**: A bounded finest-scale liver-prior logit adjustment reuses `P_liver` to suppress implausible out-of-liver tumor predictions.
- **Deep Supervision**: Aux liver segmentation loss on intermediate scales + intermediate tumor logits.
- **Optimization**: Tumor-focused focal Tversky regularization, cosine learning-rate warm-up/decay, and AMP.
- **Validation selection**: best checkpoints use a three-epoch-smoothed, stage-aware validation-only composite. Stage 1 uses binary union (liver ∪ tumor) Dice, precision, recall, and IoU; Stage 2 uses tumor Dice, precision, recall, IoU, and liver Dice. Training metrics never select checkpoints.
- **Volume reconstruction**: Gaussian importance blending is used for overlapping patches. Four-view in-plane flip TTA is available only for final evaluation.
- **Small-lesion robustness**: Stage 2 applies small spatial training jitter (±4 voxels) to break fixed patch-start memorization. Tumor probability thresholding is optional evaluation tooling and must be selected on validation before a locked test run.
- **Patch curriculum**: Stage 2 uses an explicit lesion-size prior for tumor-centered patches: approximately 65% small, 25% medium, and 10% large connected components, renormalized when a patient lacks a group. It also retains liver-capsule and uniform safety patches. Sampling uses only selected training-patient labels; validation and test labels never influence training.
- **Patch curriculum**: training samples emphasize tumor centers and liver-capsule hard negatives (approximately 60/30/10); this uses no validation or test labels.

### Canonical Training Command (Run on RTX 5060 or Kaggle T4):

```powershell
.\.venv\Scripts\python.exe -m src.train `
    --run acet_final `
    --architecture acet `
    --loss standard `
    --epochs 100 `
    --batch-size 1 `
    --val-batch-size 1 `
    --max-val-patients 0 `
    --patch-depth 16 `
    --patch-height 128 `
    --patch-width 128 `
    --base-channels 32 `
    --max-train-patches 64 `
    --cerc-dropout 0.20 `
    --cerc-warmup-epochs 5 `
    --patience 10 `
    --workers 0
```

*(On Linux / Kaggle, replace `.\.venv\Scripts\python.exe` with `python3`)*.

---

## 2. Stage 1: Liver ROI Localizer (Binary Union Target)

Stage 1 trains a lightweight binary liver-plus-tumor localizer. It uses `--architecture unet`, `--base-channels 16` (~5.65M params), and `--stage1` to collapse all foreground labels into a single binary union target.

> **Do NOT use ACET for Stage 1.** ACET's anatomy gating predicts P_liver to gate error transport — in Stage 1 the target IS the liver mask, creating a circular dependency. A lightweight U-Net converges much faster for binary organ segmentation.

### Stage 1 Training Command (RTX 5060 / Kaggle T4):

```powershell
.\.venv\Scripts\python.exe -m src.train `
    --run acet_final/stage1 `
    --output-root runs `
    --architecture unet `
    --base-channels 16 `
    --stage1 `
    --loss standard `
    --epochs 40 `
    --batch-size 1 `
    --val-batch-size 2 `
    --max-val-patients 0 `
    --patch-depth 16 `
    --patch-height 128 `
    --patch-width 128 `
    --max-train-patches 64 `
    --patience 10 `
    --workers 0
```

Expected convergence: val_liver_dice > 0.90 within 15–20 epochs (~3–4 hours on RTX 5060).

After Stage 1, generate ROI boxes with:
```powershell
.\.venv\Scripts\python.exe -m src.generate_rois --stage1-run runs\stage1 --out runs\acet_final\roi_manifest.json --data-root dataset --threshold 0.05 --pad-mm 50
```

When an ROI manifest is supplied, Stage 2 combines lesion-focused ROI patches with a uniform full-volume safety stream. Both streams use the same audited preprocessing resolution; this is sampling-level safety fusion, not a separate low-resolution image encoder. Validation and final inference use complete-volume reconstruction, so the ROI is a focus mechanism rather than a hard tumor mask.

---

## 3. Resuming Training (Pause & Resume Anytime)

The training loop saves `best.pt` and its identical descriptive alias `best_model.pt` whenever the validation selection score improves. The score combines validation tumor Dice, precision, recall, IoU, and liver Dice. It also saves `epoch_005.pt`, `epoch_010.pt`, etc. every five epochs. It intentionally does not create a rolling `latest.pt`. The total epoch schedule is part of checkpoint compatibility: resuming with a different `--epochs` value is rejected unless `--allow-schedule-change` is explicitly supplied, preventing silent learning-rate jumps.
- **To pause**: Simply interrupt the process (`Ctrl + C`).
- **To resume**: Re-run the exact same command. It automatically selects the newest five-epoch checkpoint and restores the optimizer, scheduler, scaler, epoch count, and history. If interrupted before epoch 5, it falls back to `best.pt`:

The resume loader restores the architecture and model-shape settings from `config.json`, preventing an omitted CLI flag from loading ACET weights into a CERS or U-Net model.

```powershell
# Re-running with the same run name resumes automatically:
.\.venv\Scripts\python.exe -m src.train --run acet_final --architecture acet --loss standard --epochs 100 --base-channels 32 --workers 0
```

---

## 3. Matched Comparison Experiments (For Paper Matrix)

For a solid research paper submission, run these matched baselines using the same patch size & split:

### Baseline A: Plain 3D U-Net (F0 Control)
```powershell
.\.venv\Scripts\python.exe -m src.train `
    --run unet_baseline `
    --architecture unet `
    --loss standard `
    --epochs 100 `
    --batch-size 1 `
    --val-batch-size 1 `
    --max-val-patients 0 `
    --patch-depth 16 `
    --patch-height 128 `
    --patch-width 128 `
    --base-channels 32 `
    --max-train-patches 64 `
    --patience 10 `
    --workers 0
```

### Baseline B: CERS-U-Net (Unconditioned Error Transport Control)
```powershell
.\.venv\Scripts\python.exe -m src.train `
    --run cers_baseline `
    --architecture cers `
    --loss standard `
    --epochs 100 `
    --batch-size 1 `
    --val-batch-size 1 `
    --max-val-patients 0 `
    --patch-depth 16 `
    --patch-height 128 `
    --patch-width 128 `
    --base-channels 32 `
    --max-train-patches 64 `
    --patience 10 `
    --workers 0
```

---

## 4. Evaluation on Held-Out Test Set (20 LiTS Patients)

Once training finishes (or reaches best validation score):

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --run acet_final --split test --checkpoint best.pt
```

Optional four-view in-plane flip TTA (report this as a separate evaluation condition):

```powershell
.\.venv\Scripts\python.exe -m src.evaluate --run acet_final --split test --checkpoint best.pt --tta
```

For external dataset evaluation on 3DIRCADb:
```powershell
.\.venv\Scripts\python.exe -m src.evaluate_ircadb --run acet_final --checkpoint best.pt
```

---

## 5. Hardware & Memory Footprint

- **VRAM**: measure peak allocation from the live monitor on the target GPU; do not use a guessed value in the paper.
- **RTX 5060 (8GB)**: use batch size 1 first; reduce patch size if an out-of-memory error occurs.
- **Kaggle T4 (16GB)**: the same command is supported, but speed and memory must still be recorded empirically.
- **Context note**: `16x128x128` is the safe default for the 8 GB card. Test `--patch-depth 32` only as a separately recorded higher-memory experiment; never mix its result into the default comparison without documenting the change.
## Kaggle execution and recovery

The training command writes `best.pt` whenever validation improves, cumulative `history.json`/`history.csv` every epoch, and `epoch_005.pt`, `epoch_010.pt`, etc. every five epochs. It does not write `latest.pt`. To survive a stopped Kaggle session, `--drive-folder-id` must be enabled (or `--output-root` must point to a persistent mounted location); `/kaggle/working` alone is not a Google Drive mount.

Kaggle provides the dataset under `/kaggle/input/.../dataset`, so use `--data-root /kaggle/input/datasets/codeninjalucky/livetumor-dataset-lits-3dircadb1-combined/dataset`. The cache is included in the project archive and can be copied to `/kaggle/working/cache/lits_cache`; set `cache_root` through the run configuration only if the archive is placed elsewhere.

If the cache is published separately as the Kaggle Dataset `lits-cache`, pass `--cache-root /kaggle/input/datasets/codeninjalucky/lits-cache/cache/lits_cache`. The loader reuses those arrays read-only and does not rebuild them. Training samples are balanced across available small, medium, and large lesion instances; patients are never split by lesion size.

Before a final run, audit the cache with `python -m src.verify_cache --data-root <LiTS dataset> --cache-root <cache> --out cache_check`. The training cache must contain exactly 111 patient triplets (83 train + 28 validation); the 20 held-out test patients belong only in the temporary evaluation cache. The audit also checks `(256,256,D)` shapes, finite normalized intensities, and writes CT/label overlays for spot inspection.

For the T4, use the lightweight Stage-1 localizer command with `--architecture unet`, `--base-channels 16`, and `--patch-depth 16`. Stage 1 samples the complete patch grid uniformly so liver boundaries are represented and uses a true binary union Dice+BCE objective; Stage 2 retains lesion-instance-balanced sampling. Reserve the 32-channel ACET model and 32-slice patches for Stage 2, where high-resolution tumor context is important.

For authenticated Google Drive synchronization, install `google-api-python-client` and `google-auth`, read `GOOGLE_REFRESH_TOKEN`, `GOOGLE_CLIENT_ID`, and `GOOGLE_CLIENT_SECRET` from Kaggle Secrets, and export them as environment variables before launching training. The refresh token must already have Drive access and must belong to an OAuth account that can access the folder; sharing the link alone is not sufficient. The client reuses the token's originally granted scopes and does not request a different scope during refresh. Pass the folder ID `15kWzjoYGDWHEqhNJM9HHZQgwaIMDFCXl` using `--drive-folder-id`. The trainer pulls the selected run before epoch 1 and pushes the complete run after every epoch; the Drive subfolder is the value of `--run`.
