# ACET-Net: Anatomy-Conditioned Error Transport Network for Liver Tumor Segmentation

## 1. Research Motivation & Core Contribution

Previous experiments with unconditioned Signed Error Transport (CERS-U-Net) showed high lesion recall (0.598) but poor tumor precision (0.246) and low tumor Dice (0.349), because error transport was triggered indiscriminately across organs (lungs, spine, surrounding bowel) producing excessive false positives.

**ACET-Net (Anatomy-Conditioned Error Transport Network)** addresses this exact failure mode through one coherent, mathematically grounded architectural mechanism:

> **Anatomy-Conditioned Error Transport (ACET):** The skip connection's directional disagreement vector between encoder evidence and decoder hypothesis is dynamically gated by the model's self-predicted anatomical plausibility field ($P_{\text{liver}} \in [0, 1]$). Error transport and skip updates are fully enabled inside the liver parenchyma and suppressed outside it.

---

## 2. Mathematical Formulation

### 2.1 Encoder Evidence & Decoder Hypothesis
At decoder level $l$, the encoder feature tensor is $E_l$ and the upsampled decoder tensor is $D_l$:
$$A_l = \sigma(f_l^E(E_l)), \quad H_l = \sigma(f_l^D(D_l))$$

### 2.2 Signed Disagreement
$$\Delta_l = A_l - H_l$$
- $\Delta_l > 0$: Local high-resolution evidence indicates tumor where decoder hypothesis missed it (false negative risk).
- $\Delta_l < 0$: Decoder hypothesis over-predicts tumor against local evidence (false positive risk).
- $\Delta_l \approx 0$: Consensus between scales.

### 2.3 Anatomical Plausibility Field (APF)
An internal lightweight projection head at each decoder scale predicts the soft anatomical liver mask from the decoder features:
$$P_{\text{liver}, l} = \sigma(g_l^{\text{anat}}(D_l))$$

### 2.4 Anatomy-Gated Error Modulation (The Core Novelty)
The raw signed disagreement $\Delta_l$ is element-wise gated by the soft liver probability $P_{\text{liver}, l}$:
$$\tilde{\Delta}_l = \Delta_l \odot P_{\text{liver}, l}$$

If a prior coarse scale exists, both the unresolved error memory and the anatomical prior are hierarchically integrated:
$$\tilde{\Delta}_l \leftarrow \tilde{\Delta}_l + \sigma(\alpha) \cdot \text{Interp}(\tilde{\Delta}_{l+1})$$
$$P_{\text{liver}, l} \leftarrow \text{clamp}(P_{\text{liver}, l} + \sigma(\beta) \cdot \text{Interp}(P_{\text{liver}, l+1}), 0, 1)$$

### 2.5 Directional Transport & Self-Verification
$$\mathcal{R}_l = \tanh\left(T_l^+(\max(\tilde{\Delta}_l, 0)) - T_l^-(\max(-\tilde{\Delta}_l, 0))\right)$$
$$\text{Candidate Skip: } E_l' = E_l + \mathcal{R}_l$$
$$\text{Improvement: } \mathcal{I}_l = |\tilde{\Delta}_l| - |\sigma(f_l^E(E_l')) - H_l|$$
$$\text{Acceptance: } \gamma_l = \sigma(\mathcal{I}_l / \tau)$$
$$\text{Final Transported Skip: } \widetilde{E}_l = E_l + \gamma_l \cdot \mathcal{R}_l$$

---

## 3. Network Architecture Specifications

- **Encoder**: 4 levels of 3D Residual Convolutions (`ResConvBlock3D`), base channels = 32 (channel widths: 32 → 64 → 128 → 256).
- **Bottleneck**: 512 channels with 3D Squeeze-and-Excitation (`SE3D`) + Multi-Head Self-Attention (`BottleneckTransformer3D`, 8 heads).
- **Decoder**: 4 levels of 3D Residual Convolutions + `ACET` skip cells.
- **Deep Supervision**: Auxiliary loss on intermediate segmentation heads + multi-scale supervision on APF heads with binary liver ground truth ($y \ge 1$).
- **Anatomical readout prior**: the finest APF is reused as a soft tumor-logit prior, suppressing predictions outside plausible liver tissue without adding a second prediction branch.
- **Tumor objective and schedule**: tumor-focused focal Tversky regularization uses FP=0.40 and FN=0.60 for a mild small-lesion recall bias; ACET anatomy gating controls false positives. Cosine learning-rate decay follows a five-epoch warm-up from $1\times10^{-5}$ to $2\times10^{-4}$ and decays to $1\times10^{-6}$.
- **Volume inference**: 50%-overlapping patches are combined with a cached 3D Gaussian importance map, reducing edge-biased predictions. Optional four-view in-plane flip TTA is evaluation-only and must be reported separately from the primary result.
- **Checkpoint selection**: the best checkpoint is selected using a three-epoch-smoothed validation-only composite. Stage 1 combines liver Dice, precision, recall, and IoU; Stage 2 combines tumor Dice, precision, recall, IoU, and liver Dice, rather than relying on one noisy metric.
- **Patch curriculum**: Stage 2 uses approximately 65% small-lesion, 25% medium-lesion, and 10% large-lesion instance-centered choices within its lesion stream, plus liver-capsule and uniform full-volume safety patches. Connected components are computed only from training patients after the fixed patient split, so the small-lesion prior cannot leak validation or test information.
- **Fine-detail readout**: the concatenated multi-scale ACET error pyramid passes through one residual high-resolution refinement block before the final logits. This targets small-lesion boundaries without adding a second network or an unrelated attention module.
- **Context note**: the research configuration is `32x128x128`; use batch size 1 and AMP on an 8 GB GPU, reducing depth only after a measured out-of-memory error.
- **Label-only patch curriculum**: training patches use an approximately 60% tumor-centered, 30% liver-capsule, and 10% uniform allocation. The capsule locations are computed independently within each training patient after splitting; validation and test sampling remain deterministic and unmodified.
- **Total Parameters**: **27.72M** parameters at base width 32 (measured after the current architecture changes).
- **Peak GPU VRAM**: measured per run; it must not be stated as a fixed architecture property.

---

## 4. Controlled Experimental Matrix (For Publication)

| ID | Architecture | Description | Research Endpoint |
|---|---|---|---|
| **F0** | Plain 3D U-Net | Plain convolution baseline | Standard benchmark control |
| **F2** | CERS-U-Net | Unconditioned Error Transport | Measures effect of unconditioned error skips |
| **F4** | **ACET-Net** | **Anatomy-Conditioned Error Transport** | **Proposed Method** |
| **A1** | ACET-Net ($P_{\text{liver}} = 1$) | Unconditioned ablation | Proves necessity of anatomical gating |
| **A2** | ACET-Net w/o Transformer | Conv-only ACET ablation | Isolates bottleneck self-attention contribution |
| **A3** | ACET-Net w/o Self-Verification | No-verification ablation | Proves self-verification error reduction |

---

## 5. Summary of Publication Position

## 6. Cascaded Final Experiment

The final cascade uses two isolated training phases under one experiment directory. Stage 1 predicts the union target `label >= 1` and is used only to localize a high-recall ROI. ROI boxes are thresholded at a predeclared probability of 0.05 and padded by 50 mm in physical coordinates on every axis. Stage 2 combines lesion-focused patches from those predicted ROIs with a uniform full-volume safety stream; validation and final inference reconstruct the complete volume, so a Stage-1 miss cannot irreversibly remove a tumor. Ground-truth masks are used for Stage-1 supervision and post-hoc coverage auditing only; they are never used to create Stage-2 crops. A soft ACET anatomy prior is retained inside the padded ROI, so exophytic/subcapsular lesions are not hard-masked away. The original single-stage ACET remains an ablation and must not be replaced by the cascade in its reported result.

ACET-Net provides a scientifically grounded solution to medical skip-connection design:
1. **Not a generic feature gate**: It specifically transports an *error reduction signal*.
2. **Biologically & anatomically constrained**: Error transport is conditioned on the network's own emergent anatomical representation, directly eliminating out-of-organ false positives without needing multi-stage pipelines or external prompts.

## 6. Data Boundary and Leakage Protection

- `discover_lits` accepts exactly 131 LiTS image/label pairs and rejects any other count.
- A fixed seed of 42 creates disjoint patient-level partitions of 83 training, 28 validation, and 20 test patients.
- Training prepares cache arrays only for the training and validation patients; test patients are not used for optimization or model selection.
- `assert_training_cohort` rejects every cohort other than LiTS. Colorectal external data is handled only by the separate evaluation converter and never enters training or validation.
- Patches are generated after the patient split, so no slice or patch can cross a partition boundary.
- The default training context is $16\times128\times128$ for the 8 GB RTX 5060. A $32\times128\times128$ context is an explicitly documented higher-memory experiment, not silently enabled by default.
