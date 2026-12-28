# ACET-Net web demo

The application runs a two-stage cascade: a plain 3D U-Net liver/foreground localizer, followed by full ACET-Net seed 44 inside the predicted padded ROI. It accepts a NIfTI CT and an optional aligned NIfTI label map with 0 for background, 1 for liver, and 2 for tumor. Labels enable reference metrics. The paper's full-volume LiTS evaluation and predicted-ROI colorectal evaluation are reported separately from this interactive demonstration.

The live sequence is: CT preprocessing → Stage 1 overlapping patches → predicted ROI transfer → Stage 2 ACET-Net overlapping patches → Gaussian reconstruction → argmax labels. A recorded 12.3 mm LiTS example is available at [`../assets/demo/acet_12mm_two_stage_live.gif`](../assets/demo/acet_12mm_two_stage_live.gif).

## Requirements

- Python 3.14 with venv and pip, internet access for packages and missing weights, and enough disk space for PyTorch and about 135 MB of model weights.
- The supplied requirements install PyTorch 2.11 with CUDA 12.8 wheels. A compatible NVIDIA GPU and driver provide faster inference. The app falls back to CPU when CUDA is unavailable.
- Git LFS is recommended when cloning the repository. The setup script can restore missing demo weights from Hugging Face when the local LFS parts are unavailable.

## Windows

From the repository root run

    .\web_app_full_model\setup_windows.bat
    .\web_app_full_model\run_windows.bat

Open http://localhost:8080 in a browser. Leave the terminal running while using the app. Stop it with Ctrl+C.

## Linux

From the repository root run

    bash web_app_full_model/setup_linux.sh
    bash web_app_full_model/run_linux.sh

Open http://localhost:8080. Set TORCH_THREADS before launch if CPU thread count needs adjustment.

## Weights and Docker

Setup calls scripts/download_weights.py. It verifies existing weights, assembles the Git LFS parts when available, or downloads the missing files from the [Hugging Face release](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET). To repeat the download check on Windows, run

    .\web_app_full_model\.venv\Scripts\python.exe .\web_app_full_model\scripts\download_weights.py

For Docker, run `docker compose -f web_app_full_model/docker-compose.yml up --build` from the repository root. The image build downloads missing weights. CPU is the default unless the container is granted a compatible GPU through your Docker setup.

## Input and local examples

Upload a NIfTI CT and optionally an aligned label map. No patient files are included for automatic selection. The scripts/make_samples.py utility expects the project's local LiTS cache and writes derived examples under sample. Existing generated names are protected unless you pass --overwrite. Check the dataset terms before sharing any derived files. The interface shows intermediate patches, a report, and slice overlays. Outputs require independent clinical validation.
