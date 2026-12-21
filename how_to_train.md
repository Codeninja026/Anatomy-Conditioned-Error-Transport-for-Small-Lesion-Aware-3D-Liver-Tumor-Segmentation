# Training and evaluation

The current commands, dataset layout, recorded settings, model loading examples and evaluation bundle preparation are in [REPRODUCIBILITY.md](REPRODUCIBILITY.md). The saved configurations for all 15 runs are in [paper/training_records](paper/training_records). Use the Stage 1 3D U-Net to generate liver regions and train the Stage 2 ACET-Net with the recorded ROI boxes. The trained component variants are full, anatomy_off and verification_off.

The released histories and evaluation ZIPs can regenerate the paper's figures and tables with the command in the reproducibility guide. Retraining depends on access to the original datasets and the software and hardware environment.
