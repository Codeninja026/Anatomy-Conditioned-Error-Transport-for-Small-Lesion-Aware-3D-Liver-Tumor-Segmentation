# Dataset attribution and reuse

## LiTS

LiTS is available from its [challenge page](https://competitions.codalab.org/competitions/17094) and described by Bilic et al. (2023), [“The Liver Tumor Segmentation Benchmark (LiTS)”](https://pmc.ncbi.nlm.nih.gov/articles/PMC10631490/). The benchmark paper states that the dataset is licensed CC BY-NC-SA; follow the original source terms. The combined [Kaggle copy](https://www.kaggle.com/datasets/codeninjalucky/livetumor-dataset-lits-3dircadb1-combined/data) contains legacy non-LiTS material and does not replace the original attribution or license. Use only the LiTS subdirectory for training and internal evaluation.

## Colorectal external evaluation

The [TCIA Colorectal-Liver-Metastases collection](https://www.cancerimagingarchive.net/collection/colorectal-liver-metastases/) is distributed under CC BY 4.0. TCIA requests this data citation: Simpson, A. L., Peoples, J., Creasy, J. M., Fichtinger, G., Gangai, N., Lasso, A., Keshava Murthy, K. N., Shia, J., D’Angelica, M. I., and Do, R. K. G. (2023). *Preoperative CT and Survival Data for Patients Undergoing Resection of Colorectal Liver Metastases (Colorectal-Liver-Metastases), Version 2* [Dataset]. The Cancer Imaging Archive. [DOI 10.7937/QXK2-QG03](https://doi.org/10.7937/QXK2-QG03). Also cite Simpson et al. (2024), *Scientific Data*, [DOI 10.1038/s41597-024-02981-2](https://doi.org/10.1038/s41597-024-02981-2). The [Kaggle preparation copy](https://www.kaggle.com/datasets/codeninjalucky/colorectal-liver-tumor-dataset) is a convenience source. Preserve TCIA attribution and source terms when using it.

Colorectal scans are for external evaluation only. They were not used for training, checkpoint selection, or threshold tuning. The release includes aggregate metrics and audit counts, not source images or patient-level identifiers. The audit does not establish cross-cohort independence.

## Code and demonstrations

Project code has separate terms from source datasets. The web demonstration uses a public LiTS example and is a research illustration, not a clinical assessment.
