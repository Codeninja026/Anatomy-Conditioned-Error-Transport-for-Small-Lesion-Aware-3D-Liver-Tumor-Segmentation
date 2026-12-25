# Training and evaluation

The current commands, dataset layout, recorded settings, model loading examples and evaluation bundle preparation are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). Saved ACET configurations are in [results/training_records](results/training_records/). Use the Stage 1 3D U-Net to generate liver regions and train Stage 2 with the recorded ROI boxes. The trained ACET component variants are full, anatomy_off and verification_off. Plain U-Net results are in [results/seed_evaluations/unet](results/seed_evaluations/unet/).

The released histories and evaluation ZIPs can regenerate the paper's figures and tables with the command in the reproducibility guide. Retraining depends on access to the original datasets and the software and hardware environment.
