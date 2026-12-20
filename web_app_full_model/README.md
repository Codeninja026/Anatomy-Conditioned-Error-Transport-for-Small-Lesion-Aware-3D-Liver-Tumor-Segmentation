# ACET-Net web demo

The demo uses a Stage 1 liver localizer and a Stage 2 ACET-Net specialist.
Setup downloads the Stage 1 localizer. Both weights are hosted at the [Hugging Face model repository](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET).
The main seed-44 model is stored as Git LFS parts. Run `git lfs pull` after
cloning. Setup assembles and verifies the model. Run
`python scripts/download_weights.py` to retrieve and verify missing weights from Hugging Face.

Run the setup script for your operating system, then the matching run script.
Open [localhost:8080](http://localhost:8080). Upload a NIfTI CT and optionally
an aligned label map. The app displays the cascade progress, predictions,
reference comparisons and metrics when a label map is supplied.

Sample patient files are kept local and are excluded from this repository.
The `scripts/make_samples.py` utility can build local demos from an authorized
LiTS cache. Check the dataset terms before creating or sharing derived files.

Research demonstration only. Outputs require independent clinical validation.
