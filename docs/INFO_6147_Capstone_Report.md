# Satellite Image Classification Using Convolutional Neural Networks with PyTorch

**INFO-6147 – Deep Learning with PyTorch**  
**Fanshawe College – Capstone Project Report**  
**Student:** Erwin Padilla  
**Dataset:** EuroSAT RGB (Torchvision)  
**Date:** November 2026  

**Companion notebook:** `INFO_6147_Capstone_EuroSAT.ipynb`  
**Proposal:** `INFO_6147_Project_Proposal.pdf`

---

## Abstract

This project trains convolutional neural networks (CNNs) in PyTorch to classify RGB satellite images from the EuroSAT dataset. A balanced subset of 10,000 images (1,000 per class) was created with a fixed random seed, then split into stratified training (70%), validation (20%), and test (10%) sets. A baseline CNN was trained with CrossEntropyLoss and Adam. Controlled hyperparameter experiments showed that adding weight decay (`1e-4`) produced the strongest fair from-scratch validation result (Experiment E4: validation accuracy 0.9085, macro F1 0.9079). An ImprovedCNN with BatchNorm, global average pooling, and Dropout underperformed E4. An optional ResNet18 transfer model reached higher validation scores but used ImageNet pretrained weights and 224×224 preprocessing, so it was treated only as a reference. After freezing E4, a single held-out test evaluation yielded accuracy 0.9080 and macro F1 0.9077, closely matching validation and supporting reasonable generalization under this single-seed protocol.

---

## 1. Introduction

Satellite image classification supports environmental monitoring, agriculture, urban planning, and forest assessment. Manual labeling of overhead imagery is slow and expensive, which motivates automated methods.

Convolutional neural networks are well suited to this task because they learn spatial patterns directly from pixels. This capstone builds a reproducible PyTorch research workflow on EuroSAT RGB: exploratory analysis, preprocessing, augmentation, stratified splits, baseline training, hyperparameter tuning, architecture comparison, validation-based model selection, and one final test evaluation.

---

## 2. Problem Statement

Given a 64×64 RGB overhead patch, predict one of ten EuroSAT land-use / land-cover classes (AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake).

The technical challenge is to design and train a CNN that generalizes to unseen patches while controlling leakage, comparing models fairly, and reporting honest limitations.

---

## 3. Project Objectives

1. Load and document EuroSAT RGB and create a balanced, reproducible experimental subset.
2. Apply preprocessing, training-only augmentation, and stratified train/validation/test splits.
3. Implement and train a baseline CNN with CrossEntropyLoss and Adam.
4. Run controlled hyperparameter experiments and compare validation performance.
5. Evaluate an improved CNN and an optional pretrained ResNet18 reference without replacing the required tuning study.
6. Freeze a final model using predefined validation criteria and evaluate it once on the held-out test set.
7. Package the model for inference and report metrics, confusions, and limitations.

---

## 4. Research Question

**How do CNN architecture improvements and hyperparameter adjustments affect the classification performance of RGB satellite images from the EuroSAT dataset?**

Primary comparison metric: validation **macro F1**. Supporting metrics: validation loss, accuracy, confusion analysis, training time, and parameter count. The held-out test set is used only after selection is frozen.

---

## 5. Background and Related Research

EuroSAT provides a labeled Sentinel-2 based benchmark for land-use and land-cover classification and is widely used for CNN evaluation in remote sensing (Helber et al., 2018; Helber et al., 2019). Residual networks such as ResNet demonstrated that deeper models can be trained effectively with skip connections (He et al., 2016). This project uses ResNet18 only as an optional transfer-learning reference.

Optimization uses Adam (Kingma & Ba, 2015) and the PyTorch ecosystem (Paszke et al., 2019). The experimental focus remains fair comparison among compact from-scratch CNNs on a fixed EuroSAT RGB subset.

---

## 6. Dataset Description

| Item | Details |
|---|---|
| Dataset | EuroSAT RGB via `torchvision.datasets.EuroSAT` |
| Source imagery | Sentinel-2 based patches (Helber et al.) |
| Full dataset size | 27,000 labeled RGB images |
| Native size | 64×64×3 |
| Classes | 10 land-use / land-cover categories |
| Full-data class counts | 2,000–3,000 images per class (not perfectly balanced) |
| Project subset | 10,000 images; 1,000 per class; `RANDOM_SEED=42` |
| Exact duplicate check | 0 duplicate groups in the selected subset |

**Figure 1.** Class distribution in the full EuroSAT RGB dataset.

![EuroSAT class distribution](../results/figures/eurosat_class_distribution.png)

**Figure 2.** One sample image per class.

![EuroSAT samples per class](../results/figures/eurosat_samples_per_class.png)

---

## 7. Data Preprocessing and Augmentation

### 7.1 Preprocessing

Professor-required preprocessing was applied consistently:

1. Resize to 64×64 (explicit, even though EuroSAT is already 64×64).
2. Convert to tensors with `ToTensor()` (pixel range `[0, 1]`).
3. Normalize using **train-split only** RGB mean/std:

| Channel | Mean | Std |
|---|---:|---:|
| R | 0.3444 | 0.2018 |
| G | 0.3819 | 0.1361 |
| B | 0.4093 | 0.1157 |

Normalization statistics are stored in `results/normalization_stats.json`.

### 7.2 Augmentation

Augmentation was applied **only to training** images:

- random horizontal flip
- random vertical flip
- moderate random rotation

Validation and test used deterministic preprocessing only.

**Figure 3.** Original vs augmented training examples.

![Train augmentation examples](../results/figures/train_augmentation_examples.png)

---

## 8. Experimental Methodology

### 8.1 Reproducibility

- Seed: `RANDOM_SEED = 42`
- Deterministic CuDNN settings enabled
- Environment snapshot saved to `results/environment.json`
- Software used in the reported run: Python 3.12.14, PyTorch 2.14.0+cu130, Torchvision 0.29.1+cu130, NVIDIA GeForce RTX 4070 Ti

### 8.2 Data splits

Stratified splits of the 10,000-image subset:

| Split | Ratio | Images | Role |
|---|---:|---:|---|
| Train | 70% | 7,000 | Fitting |
| Validation | 20% | 2,000 | Tuning and selection |
| Test | 10% | 1,000 | Final evaluation only |

Each split preserves 10 classes with equal per-class counts. Split identifiers are stored in `results/split_indices.csv`. Overlaps between splits were verified to be zero.

### 8.3 Fair-comparison rules

- Same subset, splits, preprocessing, and seed protocol
- New model and optimizer for each experiment
- Max epochs 30 with early stopping patience 5 (custom CNNs)
- Validation metrics only for selection
- Test set untouched until the final model was frozen

---

## 9. Model Architectures

### 9.1 BaselineCNN (Model 1)

A compact three-block CNN:

- Conv(3→32) + ReLU + MaxPool
- Conv(32→64) + ReLU + MaxPool
- Conv(64→128) + ReLU + MaxPool
- Flatten to 8,192 features
- Linear(8192→128) + ReLU
- Linear(128→10) logits (**no Softmax** before CrossEntropyLoss)

Parameters: **1,143,242** total / trainable.

### 9.2 ImprovedCNN (Model 2)

Motivated by validation confusions and regularization needs:

- Conv blocks with BatchNorm and ReLU
- Global average pooling to a 128-D vector
- Dropout + Linear(128→128) + Dropout + Linear(128→10)

Parameters: **111,498** total / trainable.

### 9.3 ResNet18 transfer (optional Model 3)

- ImageNet-pretrained ResNet18
- Final fully connected layer replaced for 10 classes
- ImageNet 224×224 preprocessing and normalization
- Phase A: train classifier head with frozen backbone
- Phase B: fine-tune full network at a lower learning rate

Parameters: **11,181,642** (all trainable after fine-tuning).

---

## 10. Training Configuration

Shared baseline training settings:

| Setting | Value |
|---|---|
| Loss | `nn.CrossEntropyLoss` on logits |
| Optimizer | Adam |
| Default learning rate | 0.001 |
| Default batch size | 64 |
| Default weight decay | 0 |
| Max epochs | 30 |
| Early stopping | patience 5 on validation loss |
| Checkpointing | best validation-loss weights restored |

**Figure 4.** Baseline CNN training curves (Experiment E1).

![Baseline training curves](../results/figures/baseline_training_curves.png)

---

## 11. Hyperparameter Experiments

One factor was changed at a time relative to E1:

| Experiment | Learning rate | Batch size | Weight decay |
|---|---:|---:|---:|
| E1 | 0.001 | 64 | 0 |
| E2 | 0.0003 | 64 | 0 |
| E3 | 0.001 | 32 | 0 |
| E4 | 0.001 | 64 | 0.0001 |

### Validation results

| Experiment | Best Val Loss | Val Accuracy | Macro F1 | Training seconds |
|---|---:|---:|---:|---:|
| E1 | 0.3215 | 0.8925 | 0.8923 | 149.9 |
| E2 | 0.4374 | 0.8490 | 0.8462 | 152.8 |
| E3 | 0.2979 | 0.9040 | 0.9037 | 139.5 |
| **E4** | **0.2933** | **0.9085** | **0.9079** | 157.7 |

**Interpretation**

- Lowering the learning rate (E2) hurt performance.
- Smaller batches (E3) helped relative to E1.
- Weight decay `1e-4` (E4) produced the best validation macro F1 and validation loss among E1–E4.
- These are single-seed comparisons; small gaps are not statistical proof.

**Figure 5.** Hyperparameter experiment comparison.

![Hyperparameter comparison](../results/figures/hyperparameter_experiment_comparison.png)

---

## 12. Validation Evaluation of the Leading Model (E4)

Detailed validation metrics for E4:

- Accuracy: **0.9085**
- Macro precision / recall / F1: **0.9092 / 0.9085 / 0.9079**

**Figure 6.** Validation confusion matrix (E4).

![E4 validation confusion matrix](../results/figures/e4_validation_confusion_matrix.png)

**Figure 7.** Correct validation predictions (E4).

![E4 correct validation predictions](../results/figures/e4_correct_predictions.png)

**Figure 8.** Incorrect validation predictions (E4).

![E4 incorrect validation predictions](../results/figures/e4_incorrect_predictions.png)

Frequent difficult pairs included vegetation-related classes (HerbaceousVegetation ↔ PermanentCrop) and some Highway confusions.

---

## 13. Model Comparison

| ID | Architecture | Group | Params | Val Acc | Macro F1 | Best Val Loss |
|---|---|---|---:|---:|---:|---:|
| E1 | BaselineCNN | Fair | 1,143,242 | 0.8925 | 0.8923 | 0.3215 |
| E2 | BaselineCNN | Fair | 1,143,242 | 0.8490 | 0.8462 | 0.4374 |
| E3 | BaselineCNN | Fair | 1,143,242 | 0.9040 | 0.9037 | 0.2979 |
| **E4** | **BaselineCNN** | **Fair** | **1,143,242** | **0.9085** | **0.9079** | **0.2933** |
| M2 | ImprovedCNN | Fair | 111,498 | 0.8670 | 0.8658 | 0.3601 |
| M3 | ResNet18_transfer | Reference | 11,181,642 | 0.9650 | 0.9649 | 0.1010 |

**Figure 9.** ImprovedCNN vs baseline macro F1.

![Model 2 comparison](../results/figures/model2_vs_baseline_macro_f1.png)

**Figure 10.** Comparison including optional ResNet18.

![Model 3 comparison](../results/figures/model3_resnet_comparison_macro_f1.png)

**Answers to the research question (validation evidence)**

1. **Hyperparameters matter:** E4 improved macro F1 by about +0.0156 over E1.
2. **Architecture change is not automatically better:** ImprovedCNN (M2) was weaker than E4 under the same splits and E4 hyperparameters.
3. **Transfer learning can be stronger but is not a fair ablation:** ResNet18 (M3) used pretrained ImageNet features and different preprocessing.

---

## 14. Final Model Selection

Frozen selection rule (defined before test access):

1. Candidate pool: E1–E4 and M2 only (fair from-scratch models).
2. Primary metric: highest validation macro F1.
3. Tie-breakers: lower validation loss, then lower training time, then fewer parameters.
4. M3 excluded from the final pick; retained as transfer reference.

**Selected final model:** E4 / BaselineCNN  
`lr=0.001`, `batch_size=64`, `weight_decay=0.0001`  
Checkpoint: `models/e4_best.pt`  
Selection record: `results/selected_model.json`

---

## 15. Final Test Results

The selected E4 checkpoint was evaluated **once** on the 1,000-image held-out test set.

| Metric | Validation | Test | Test − Val |
|---|---:|---:|---:|
| Loss | 0.2933 | 0.2780 | −0.0153 |
| Accuracy | 0.9085 | 0.9080 | −0.0005 |
| Macro precision | 0.9092 | 0.9085 | −0.0007 |
| Macro recall | 0.9085 | 0.9080 | −0.0005 |
| Macro F1 | 0.9079 | 0.9077 | −0.0002 |

### Per-class test report (support = 100 per class)

| Class | Precision | Recall | F1 |
|---|---:|---:|---:|
| AnnualCrop | 0.890 | 0.890 | 0.890 |
| Forest | 0.925 | 0.980 | 0.951 |
| HerbaceousVegetation | 0.882 | 0.820 | 0.850 |
| Highway | 0.922 | 0.830 | 0.874 |
| Industrial | 0.941 | 0.950 | 0.945 |
| Pasture | 0.919 | 0.910 | 0.915 |
| PermanentCrop | 0.811 | 0.860 | 0.835 |
| Residential | 0.970 | 0.970 | 0.970 |
| River | 0.865 | 0.900 | 0.882 |
| SeaLake | 0.960 | 0.970 | 0.965 |
| **Macro avg** | **0.909** | **0.908** | **0.908** |

**Figure 11.** Test confusion matrix (E4).

![E4 test confusion matrix](../results/figures/e4_test_confusion_matrix.png)

**Figure 12.** Correct test predictions.

![E4 test correct predictions](../results/figures/e4_test_correct_predictions.png)

**Figure 13.** Incorrect test predictions (highest confidence first).

![E4 test incorrect predictions](../results/figures/e4_test_incorrect_predictions.png)

Top test confusions:

1. HerbaceousVegetation → PermanentCrop (13)
2. Highway → River (7)
3. PermanentCrop → HerbaceousVegetation (6)

No post-test tuning was performed.

---

## 16. Prediction Demonstration

The final model was packaged for reproducible inference:

- `models/final_eurosat_cnn.pt` (weights + metadata)
- `models/final_model_state_dict.pt`
- `results/final_model_metadata.json`

Reload verification matched the in-memory final model (maximum absolute logit difference = 0). A single-image demo predicted **Industrial** with probability ≈ 1.00 on a held-out Industrial patch.

**Figure 14.** Single-image inference demo.

![Final model inference demo](../results/figures/final_model_inference_demo.png)

**Scope note:** the model is designed only for the ten EuroSAT RGB classes. It is not a universal satellite-image recognition system.

---

## 17. Discussion

The results support three practical conclusions:

1. Careful hyperparameter control improved the baseline more than a more modern compact architecture under this budget.
2. Validation and test scores for E4 are nearly identical, which indicates the selection rule did not overfit the test set and that generalization on this subset is reasonable for a single seed.
3. Remaining errors concentrate in visually similar classes, especially vegetation categories and Highway scenes.

ResNet18’s stronger scores are useful context for what pretrained features can achieve, but they should not be presented as a pure architecture win over the from-scratch EuroSAT-normalized 64×64 CNNs.

---

## 18. Challenges and Lessons Learned

1. **Fair comparison requires discipline.** Changing preprocessing or using pretrained weights can dominate architecture effects.
2. **More layers or components are not automatically better.** ImprovedCNN reduced parameters but also reduced validation macro F1 relative to E4.
3. **Test-set hygiene matters.** Freezing selection before test access keeps the final number interpretable.
4. **Class confusions are informative.** Metrics alone hide that HerbaceousVegetation and PermanentCrop remain difficult.
5. **Reproducibility artifacts help.** Saving indices, normalization stats, histories, and a packaged checkpoint makes the study reviewable.

---

## 19. Research Limitations

Applicable limitations for this completed project:

1. **Subset usage:** experiments used 10,000 of ~27,000 EuroSAT RGB images.
2. **RGB only:** full Sentinel-2 spectral bands were not used.
3. **Possible geographic similarity:** Torchvision EuroSAT does not expose coordinates for spatially blocked splits.
4. **Single-seed protocol:** all reported runs use seed 42; variability across seeds was not measured.
5. **Compute / model scale:** compact CNNs were prioritized; large remote-sensing backbones were out of scope except optional ResNet18.
6. **Domain generalization:** performance outside EuroSAT was not evaluated.
7. **Persistent hard classes:** Highway recall and vegetation confusions remain after the one-time test evaluation.

---

## 20. Conclusion

This capstone produced a complete, reproducible EuroSAT RGB classification pipeline in PyTorch. Among fair from-scratch models, **E4 BaselineCNN with weight decay `1e-4`** was the strongest validation configuration and was therefore selected as the final model. On unseen test data it achieved **accuracy 0.9080** and **macro F1 0.9077**, closely matching validation. Architecture elaboration (ImprovedCNN) did not beat this result, while pretrained ResNet18 provided a stronger but unfair transfer-learning reference.

---

## 21. Future Work

1. Repeat experiments across multiple seeds or use cross-validation.
2. Adopt spatially blocked splits with geo-referenced metadata (for example via TorchGeo).
3. Explore multispectral inputs when available.
4. Target remaining confusions with class-focused augmentation or loss weighting.
5. Compare additional lightweight modern CNNs under the same fair 64×64 protocol.

---

## 22. References

1. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification. *IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 12*(7), 2217–2226. https://doi.org/10.1109/JSTARS.2019.2918242
2. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2018). Introducing EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification. *IGARSS 2018 – 2018 IEEE International Geoscience and Remote Sensing Symposium*, 204–207.
3. EuroSAT repository: https://github.com/phelber/EuroSAT
4. Torchvision EuroSAT documentation: https://docs.pytorch.org/vision/main/generated/torchvision.datasets.EuroSAT.html
5. He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 770–778. https://doi.org/10.1109/CVPR.2016.90
6. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1412.6980
7. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library. *Advances in Neural Information Processing Systems, 32*. https://pytorch.org/

---

## 23. GitHub Project Link

- Repository: [https://github.com/ruizerwin/eurosat-satellite-image-classification-pytorch](https://github.com/ruizerwin/eurosat-satellite-image-classification-pytorch)
- Google Colab: [https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb](https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb)


## Appendix A – Export Status

- Markdown source: `docs/INFO_6147_Capstone_Report.md`
- HTML intermediate: `docs/INFO_6147_Capstone_Report.html`
- **PDF export:** `docs/INFO_6147_Capstone_Report.pdf`
- Presentation: `docs/INFO_6147_Capstone_Presentation.pptx`

GitHub: https://github.com/ruizerwin/eurosat-satellite-image-classification-pytorch
Colab: https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb
