# Satellite Image Classification Using Convolutional Neural Networks with PyTorch

**Course:** INFO-6147 – Deep Learning with PyTorch  
**Institution:** Fanshawe College  
**Author:** Erwin Padilla  
**Proposed GitHub repository name:** `eurosat-satellite-image-classification-pytorch`

> **GitHub:** [https://github.com/ruizerwin/eurosat-satellite-image-classification-pytorch](https://github.com/ruizerwin/eurosat-satellite-image-classification-pytorch)  
> [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb)

---

## Project overview

This capstone trains a PyTorch CNN to classify **EuroSAT RGB** satellite images into **10 land-cover classes**.

The notebook covers data prep, a baseline CNN, hyperparameter tests, an improved model, optional ResNet18 transfer learning, validation-based selection, and one final test evaluation.

---

## Problem statement

Manual labeling of satellite imagery is slow and expensive. This project predicts one of ten EuroSAT classes from a 64×64 RGB overhead image using convolutional neural networks.

---

## Objectives

1. Build a reproducible EuroSAT RGB classification pipeline in PyTorch.
2. Train a baseline CNN with CrossEntropyLoss and Adam.
3. Run fair one-factor hyperparameter experiments.
4. Compare an improved CNN and an optional pretrained ResNet18 reference.
5. Freeze the final model on validation metrics, then evaluate once on the test set.
6. Package the model and document results, limitations, and future work.

---

## Research question

**How do CNN architecture improvements and hyperparameter adjustments affect the classification performance of RGB satellite images from the EuroSAT dataset?**

---

## Dataset information

| Item | Details |
|---|---|
| Dataset | EuroSAT RGB via `torchvision.datasets.EuroSAT` |
| Full size | ~27,000 labeled 64×64 RGB images |
| Classes | 10 land-use / land-cover categories |
| Project subset | 10,000 images (1,000 per class), `RANDOM_SEED=42` |
| Split | Stratified 70% train / 20% validation / 10% test |
| Sources | [EuroSAT GitHub](https://github.com/phelber/EuroSAT) · [Torchvision docs](https://docs.pytorch.org/vision/main/generated/torchvision.datasets.EuroSAT.html) |

### Sample satellite images

![One EuroSAT sample per class](results/figures/eurosat_samples_per_class.png)

---

## Methodology

1. Load EuroSAT RGB and document class counts.
2. Create a balanced 10k-image subset and check for exact duplicates.
3. Stratified train/validation/test split (no overlap).
4. Train-only normalization stats; training-only augmentation.
5. Train BaselineCNN; tune learning rate, batch size, and weight decay.
6. Train ImprovedCNN; optionally evaluate ResNet18 transfer learning.
7. Select the final model with frozen validation criteria.
8. Evaluate once on the held-out test set and package the model.

---

## CNN architecture (final selected model)

**Selected model:** Experiment **E4** / `BaselineCNN`

- Conv blocks: 3 → 32 → 64 → 128 with max pooling
- Fully connected: 8192 → 128 → 10 logits (**no Softmax** before `CrossEntropyLoss`)
- Parameters: 1,143,242
- Hyperparameters: `lr=0.001`, `batch_size=64`, `weight_decay=0.0001`

Also evaluated:

- **ImprovedCNN** (BatchNorm + GAP + Dropout)
- **ResNet18 transfer** (ImageNet pretrained; reported as optional reference only)

---

## Technologies used

- Python 3.12
- PyTorch / Torchvision
- NumPy, pandas, scikit-learn, matplotlib, Pillow
- Jupyter Notebook
- Optional local GPU (CUDA) or CPU / Google Colab GPU

Reported local run environment (for reference only): PyTorch `2.14.0+cu130`, NVIDIA GeForce RTX 4070 Ti. The notebook also runs on CPU/Colab without that hardware.

---

## Model comparison (validation)

| ID | Architecture | Group | Val Acc | Macro F1 |
|---|---|---|---:|---:|
| E1 | BaselineCNN | Fair | 0.8925 | 0.8923 |
| E2 | BaselineCNN | Fair | 0.8490 | 0.8462 |
| E3 | BaselineCNN | Fair | 0.9040 | 0.9037 |
| **E4** | **BaselineCNN** | **Fair / selected** | **0.9085** | **0.9079** |
| M2 | ImprovedCNN | Fair | 0.8670 | 0.8658 |
| M3 | ResNet18_transfer | Reference only | 0.9650 | 0.9649 |

![Validation comparison including ResNet18 reference](results/figures/model3_resnet_comparison_macro_f1.png)

---

## Actual final test results (E4, once)

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 0.9085 | **0.9080** |
| Macro F1 | 0.9079 | **0.9077** |
| Loss | 0.2933 | **0.2780** |

![E4 test confusion matrix](results/figures/e4_test_confusion_matrix.png)

Main remaining confusions: HerbaceousVegetation ↔ PermanentCrop; weaker Highway recall.

---

## Installation and execution

### Local (course virtual environment)

From the course directory:

```bash
# create/sync the course environment if needed
uv sync

# launch Jupyter with the course interpreter
uv run jupyter notebook final-project/INFO_6147_Capstone_EuroSAT.ipynb
```

Or open `final-project/INFO_6147_Capstone_EuroSAT.ipynb` in your IDE and select the course `.venv` kernel.

The first EuroSAT download is saved under `final-project/data/` (gitignored).

### Google Colab

1. Publish this folder as a GitHub repository (see [`PUBLISH_GITHUB.md`](PUBLISH_GITHUB.md)).
2. Open the notebook with Colab’s GitHub loader, or use a badge/link in the form:

```text
https://colab.research.google.com/github/<YOUR_GITHUB_USERNAME>/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb
```

3. Use Colab’s provided PyTorch runtime (enable GPU if available).
4. Run all cells top-to-bottom. EuroSAT downloads automatically; paths are portable.

**Colab notebook link:** [https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb](https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb)  
**Expected runtime (approximate, from local GPU measurements):** custom CNN experiments on the order of a few minutes each on a modern GPU; ResNet18 transfer ~4 minutes locally. CPU/Colab times will be longer.

> Open the notebook in Colab with the badge/link above, then use **Runtime → Run all**. Confirm success before final ZIP packaging.

---

## Project structure

```text
final-project/
├── INFO_6147_Capstone_EuroSAT.ipynb   # main research notebook
├── INFO_6147_Project_Proposal.pdf
├── README.md
├── PUBLISH_GITHUB.md
├── requirements.txt
├── .gitignore
├── data/                              # EuroSAT download (gitignored)
├── models/                            # checkpoints gitignored; .gitkeep kept
├── results/
│   ├── figures/                       # charts and prediction grids
│   ├── experiments.csv
│   ├── final_test_metrics.json
│   └── ...
└── docs/
    ├── INFO_6147_Capstone_Report.md
    ├── INFO_6147_Capstone_Report.pdf
    └── INFO_6147_Capstone_Presentation.pptx
```

---

## Documentation deliverables

- Report: [`docs/INFO_6147_Capstone_Report.pdf`](docs/INFO_6147_Capstone_Report.pdf)
- Presentation: [`docs/INFO_6147_Capstone_Presentation.pptx`](docs/INFO_6147_Capstone_Presentation.pptx)
- Proposal: [`INFO_6147_Project_Proposal.pdf`](INFO_6147_Project_Proposal.pdf)

---

## Limitations

1. Uses a 10,000-image subset, not the full EuroSAT corpus.
2. RGB only (not all Sentinel-2 bands).
3. Image-level splits may allow geographic similarity leakage.
4. Single-seed protocol (`42`); no multi-run confidence intervals.
5. Final model is scoped to the ten EuroSAT classes only.
6. ImprovedCNN underperformed E4 under this budget; ResNet18 is not a fair from-scratch comparison.

---

## Future improvements

- Multi-seed or cross-validated evaluation
- Spatially blocked splits with geo-referenced metadata
- Multispectral inputs when available
- Targeted handling of vegetation and Highway confusions
- Additional lightweight modern CNNs under the same fair protocol

---

## References

1. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification. *IEEE JSTARS, 12*(7), 2217–2226. https://doi.org/10.1109/JSTARS.2019.2918242
2. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2018). Introducing EuroSAT. *IGARSS 2018*, 204–207.
3. EuroSAT repository: https://github.com/phelber/EuroSAT
4. Torchvision EuroSAT docs: https://docs.pytorch.org/vision/main/generated/torchvision.datasets.EuroSAT.html
5. He, K., et al. (2016). Deep residual learning for image recognition. *CVPR*.
6. Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR*.
7. Paszke, A., et al. (2019). PyTorch: An imperative style, high-performance deep learning library.

---

## Author

**Erwin Padilla**  
Fanshawe College — INFO-6147 Deep Learning with PyTorch Capstone
