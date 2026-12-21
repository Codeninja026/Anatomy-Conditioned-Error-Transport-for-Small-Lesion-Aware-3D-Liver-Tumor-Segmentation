# Reproducing and using ACET-Net

## Environment and data

Use Python 3.14 in a virtual environment and install `requirements.txt`. The requirements pin the CUDA build of PyTorch. Windows examples below use PowerShell from the repository root.

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Acquire LiTS and 3DIRCADb from their original sources under the terms in [DATASET_ATTRIBUTION.md](DATASET_ATTRIBUTION.md). The [combined Kaggle copy](https://www.kaggle.com/datasets/codeninjalucky/livetumor-dataset-lits-3dircadb1-combined) is also documented. Place all 131 labelled LiTS pairs under dataset/Lits or another data root. The loader expects volume-N.nii and segmentation-N.nii. The 3DIRCADb DICOM folders are for external evaluation only.

The split uses seed 42 for 83 training, 28 validation and 20 held-out LiTS cases. Preprocessing uses a [-100, 250] HU window, 256 × 256 in-plane size and 1.5 mm slice spacing. Cache files are reused by existence. Choose a fresh cache directory if preprocessing changes.

## Install the Python package

After installing requirements, install the repository into the same environment so imports work outside the repository directory.

    .\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .

The package exposes the flat src namespace, including src.model.get_model. Use the CUDA PyTorch installation from requirements.txt. The project also supports running modules directly from the repository root.

## Load an inference model

Download the matching configuration and weights for the desired seed and variant. For example,

    hf download Codeninja026/Liver_Tumor_Segmentation_Models_ACET full/seed_44/best.pt full/seed_44/config.json --local-dir acet_models

The following example constructs the model and runs a synthetic patch. For a real CT, apply the same preprocessing and use the volume reconstruction code.

    import json
    import torch
    from src.model import get_model

    config = json.load(open("acet_models/full/seed_44/config.json", encoding="utf-8"))
    model = get_model(1, config["base_channels"], config["architecture"],
                      config.get("cerc_mode", "signed"), config.get("dropout", 0.0),
                      config.get("cerc_dropout", 0.0), config["ablation"])
    weights = torch.load("acet_models/full/seed_44/best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights["model"], strict=True)
    model.eval()
    with torch.no_grad():
        logits = model(torch.zeros(1, 1, 16, 64, 64))["logits"]

Inference exports contain model weights without optimizer state. Use the training archives for resuming a run. The Stage 1 localizer and the web cascade have separate inputs and patch handling. See the web app guide.

## Training

Stage 1 is a binary union localizer. Train it with a plain 3D U-Net. Stage 2 uses the ROI boxes in assets/stage1/roi_manifest.json, recovered from the archived project bundle. These boxes match the local Stage 1 manifest. If regenerating them, use the selected Stage 1 checkpoint and record the threshold and padding.

    .\.venv\Scripts\python.exe -m src.train --run stage1 --architecture unet --base-channels 16 --stage1 --epochs 40 --batch-size 1 --val-batch-size 2 --patch-depth 16 --patch-height 128 --patch-width 128 --workers 0
    .\.venv\Scripts\python.exe -m src.generate_rois --stage1-run runs/stage1 --out runs/roi_manifest.json --data-root dataset --threshold 0.05 --pad-mm 50

For each seed 44–48, run the following with the desired ablation set to full, anatomy_off or verification_off. Use a new run name for each experiment.

    .\.venv\Scripts\python.exe -m src.train --run acet_stage2_5seed/seed_44 --architecture acet --ablation full --seed 44 --epochs 20 --batch-size 2 --val-batch-size 2 --base-channels 32 --patch-depth 32 --patch-height 128 --patch-width 128 --max-train-patches 64 --patience 20 --roi-manifest assets/stage1/roi_manifest.json --workers 0

The recorded runs used two workers in the archived configurations. The Windows command uses zero workers. Training is stochastic and the archived resume state does not capture all random-number-generator state. Exact bitwise retraining is therefore not established. The original configurations and histories are in paper/training_records and in the training ZIPs.

## Evaluate the archived checkpoints

Download the two final training archives and model index. They require substantial disk space.

    hf download Codeninja026/Liver_Tumor_Segmentation_Models_ACET training_archives/full_model_10_20_final.zip training_archives/trained_ablations_10_20_final.zip model_index.json --local-dir acet_models

Prepare a separate bundle per variant. The script extracts only the selected best checkpoints, configurations and histories, and verifies each checkpoint against the model index. The output directory must be new.

    .\.venv\Scripts\python.exe scripts/prepare_evaluation_bundle.py --archives acet_models/training_archives --index acet_models/model_index.json --variant full --output bundles/full
    .\.venv\Scripts\python.exe -m src.paper_evaluate --bundle-root bundles/full --data-root dataset --cache-root cache/lits_cache --ircadb-root dataset/3Dircadb1 --output-root evaluation/full

To recreate an inference export from a prepared bundle, run

    .\.venv\Scripts\python.exe scripts/export_inference.py --bundle bundles/full --index acet_models/model_index.json --variant full --seed 44 --output exports/full_seed_44

This verifies the original training checkpoint and exports its model tensors and portable configuration. The serialized file checksum can differ from the published inference export. Compare tensors for equivalence.

Repeat with the anatomy_off and verification_off variants and distinct output directories. The evaluator converts the 3DIRCADb patient folders automatically. The full evaluation requires CUDA and both source datasets. The archived protocol evaluates 20 external cases. The paper aggregation excludes the identified overlap and reports 19 in the primary external summary.

## Rebuild the paper results

The following rebuilds tables and plots from the released 15 evaluation ZIPs and recorded histories. It does not retrain models or rerun inference.

    .\.venv\Scripts\python.exe paper/scripts/build_results.py --output paper

Use --output with a separate directory to preserve the supplied figures and tables. The architecture diagrams are supplied in paper/figures. Open paper/main.tex in Overleaf with BibTeX, or compile with a local LaTeX installation. The author and declaration placeholders require completion before journal submission.
