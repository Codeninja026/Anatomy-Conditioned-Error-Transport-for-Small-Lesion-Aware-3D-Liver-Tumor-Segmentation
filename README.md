# ACET-Net for 3D liver tumor segmentation

ACET-Net is a residual 3D encoder–decoder with anatomy-conditioned signed error
transport in its skip connections. This repository contains the research code,
five-seed evaluation summaries, architecture diagrams and a two-stage web demo.
The demo is for research use and requires independent clinical validation.

## Models

The [Hugging Face model repository](https://huggingface.co/Codeninja026/Liver_Tumor_Segmentation_Models_ACET)
contains inference weights for seeds 44–48 of the full model, anatomy-off and
verification-off variants, plus the Stage 1 localizer. Each variant has its
configuration and a checksum. The original training checkpoints remain separate
from these inference exports.

The web demo uses the Stage 1 3D U-Net localizer and one main ACET-Net model,
full seed 44. The main model is tracked as verified Git LFS parts. The Stage 1 localizer is fetched from Hugging Face during setup. The main model can also be reconstructed from the verified
parts on Hugging Face.
The [weight downloader](web_app_full_model/scripts/download_weights.py) verifies
the published file checksums.

## Architecture and workflow

![ACET-Net architecture](assets/figures/09_combined_architecture_plus_acet_cell.png)

![CT-to-volume workflow](assets/figures/08_workflow_ct_to_volume_flow.png)

The Stage 1 localizer supplies training regions of interest for the research
Stage 2 model. The paper's primary evaluation reconstructs full volumes with
Stage 2. The web demo runs a separate two-stage cascade with a localized ROI.
Its outputs should be evaluated separately from the paper's primary results.

## Results

The primary no-TTA evaluation uses 20 held-out LiTS cases and 19 3DIRCADb cases
after excluding one identified overlap. The five seeds share the same patient
split. Pooled tumor Dice is reported below as mean ± sample SD across seeds.

| Variant | LiTS | 3DIRCADb |
|---|---:|---:|
| Full ACET-Net | 0.737 ± 0.030 | 0.639 ± 0.035 |
| Anatomy off | 0.746 ± 0.008 | 0.667 ± 0.025 |
| Verification off | 0.741 ± 0.017 | 0.639 ± 0.040 |

The full model is the reference configuration for the component study. The
pooled Dice results do not establish an advantage over the ablations. See
[`results/`](results/) for patient-macro, surface, lesion-size and paired analyses.
The source audit in `results/comparison/` includes all 20 external cases and
therefore differs from the primary 19-case summary above.

![Five-seed pooled tumor Dice](assets/figures/seed_dice.png)

![Lesion-size results](assets/figures/lesion_size.png)

Recreate the seed Dice and lesion detection plots from the released CSV files with
`python scripts/plot_results.py`. Use `--output <directory>` to choose a destination.

## Run the web demo

![Recorded ACET-Net workflow for a local 9.1 mm example](assets/demo/acet_9mm_workflow.gif)

The ~5-second GIF records the GPU workflow from the de-identified public LiTS-005
case (reference lesion diameter 9.1 mm), through Stage 1 and Stage 2 to the
result report and slice overlays. It shows the actual CT and model outputs.
The case-level tumor Dice is 0.731; the paper-level five-seed means are reported
separately above. LiTS reuse attribution and terms are in
[`DATASET_ATTRIBUTION.md`](DATASET_ATTRIBUTION.md).

Install Git LFS and Python with a compatible CUDA PyTorch environment. After
cloning, run `git lfs pull` to retrieve the included main model parts. The web
setup script assembles and verifies the original weight file. The
downloader can also restore either demo weight from Hugging Face.

On Windows, run `web_app_full_model\setup_windows.bat`, then
`web_app_full_model\run_windows.bat`. Open [localhost:8080](http://localhost:8080).
On Linux, use the setup and run scripts in `web_app_full_model/`.
The interface accepts a NIfTI CT and an optional aligned label map. Labels are
0 for background, 1 for liver and 2 for tumor. Without labels, reference metrics
are unavailable. Local sample scans are not included in this release. Obtain
them under the original dataset terms and use the sample-building script if needed.

## Research code

The `src/` package contains training, evaluation, preprocessing and model code.
Install `requirements.txt` in the repository virtual environment. It pins the
CUDA build of PyTorch. See [training instructions](how_to_train.md) and
[architecture notes](NewArchitecture.md) for the recorded settings.

## Data and citation

The source datasets are [LiTS](https://pmc.ncbi.nlm.nih.gov/articles/PMC10631490/)
and [3DIRCADb](https://www.ircad.fr/research-and-development/data-sets/liver-segmentation-3d-ircadb-01/).
The [combined Kaggle copy](https://www.kaggle.com/datasets/codeninjalucky/livetumor-dataset-lits-3dircadb1-combined)
was assembled from the original sources. Review their access and reuse terms
before redistributing scans or masks. Cite the original dataset publications
and the ACET-Net paper when available.
