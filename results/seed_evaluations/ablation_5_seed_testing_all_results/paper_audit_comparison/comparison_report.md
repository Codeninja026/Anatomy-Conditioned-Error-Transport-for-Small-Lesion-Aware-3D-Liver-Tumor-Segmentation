# LiTS five-seed evaluation audit

The results compare full ACET-Net, anatomy-off, verification-off, and a plain 3D U-Net on the fixed 20-case LiTS test split. Evaluation uses full-volume inference without TTA. Each seed pools voxel counts before computing Dice, precision, recall, and IoU; the table reports mean and sample SD across five seed-level values.

| Model | Tumor Dice | Precision | Recall |
|---|---:|---:|---:|
| ACET-Net | 0.737 ± 0.030 | 0.741 ± 0.058 | 0.735 ± 0.005 |
| Anatomy off | 0.746 ± 0.008 | 0.761 ± 0.019 | 0.733 ± 0.005 |
| Verification off | 0.741 ± 0.017 | 0.746 ± 0.035 | 0.738 ± 0.001 |
| U-Net | 0.746 ± 0.005 | 0.774 ± 0.014 | 0.721 ± 0.005 |

The anatomy-off and U-Net variants have higher mean pooled tumor Dice than full ACET-Net on this test split. Full ACET-Net has higher pooled recall than U-Net and lower pooled precision. These results do not show a consistent advantage for the full model.

Tumor HD95 is computed per patient and averaged over cases with defined surfaces. Its five-seed mean ± SD is 58.57 ± 6.91 mm for ACET-Net, 52.43 ± 4.70 mm for anatomy-off, 56.61 ± 5.03 mm for verification-off, and 50.49 ± 2.19 mm for U-Net. Undefined surface distances are omitted; overlap and lesion detection should be considered alongside surface scores.

The archived evaluation records cover seeds 44–48 and the fixed split. Saved checkpoint hashes match evaluation metadata for all 20 model/seed pairs; the 15 ACET-family hashes also match the model index. Training configurations have machine-specific data paths redacted for portability. Resumed checkpoints do not retain every RNG state, so exact bitwise retraining is not established.

Lesion-size aggregates are in `results/five_seed_comparison/all_lesions_per_seed.csv`. They are cohort summaries; individual lesion-hit flags from older exports are not used as independent evidence. The test cohort is small, and the five seeds share one split. Report these results descriptively and do not claim clinical or state-of-the-art superiority.
