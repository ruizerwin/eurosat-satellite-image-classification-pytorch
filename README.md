# Satellite Image Classification Using Deep Learning and PyTorch

**Course:** INFO-6147 – Deep Learning with PyTorch  
**Institution:** Fanshawe College  
**Student:** Erwin Padilla  

**GitHub:** [https://github.com/ruizerwin/eurosat-satellite-image-classification-pytorch](https://github.com/ruizerwin/eurosat-satellite-image-classification-pytorch)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb)

## Project overview

This capstone project trains convolutional neural networks in PyTorch to classify **EuroSAT RGB** satellite images into **10 land-cover classes**.

The notebook includes:

- EuroSAT dataset download and exploration
- Balanced subset creation and leakage checks
- Stratified train / validation / test splitting
- Preprocessing and training-only augmentation
- BaselineCNN and ImprovedCNN architectures
- Hyperparameter experiments E1, E2 and E3
- Architectural iteration with ImprovedCNN (M2)
- Validation-based model selection
- Final held-out test evaluation
- Model saving and a single-image prediction demo

## Dataset

| Item | Details |
|---|---|
| Dataset | EuroSAT RGB via `torchvision.datasets.EuroSAT` |
| Full size | 27,000 labeled 64×64 RGB images |
| Classes | 10 land-cover categories |
| Project subset | 10,000 images (1,000 per class), random seed 42 |
| Split | Stratified 70% train / 20% validation / 10% test |

**Classes:** AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake

EuroSAT downloads automatically when the notebook is run. The downloaded dataset is not stored in this repository.

## Model architectures

1. **BaselineCNN**
   - Conv 32 → ReLU → MaxPool
   - Conv 64 → ReLU → MaxPool
   - Conv 128 → ReLU → MaxPool
   - Flatten → FC 128 → ReLU → 10 logits
   - About 1.14M parameters

2. **ImprovedCNN**
   - BatchNorm after convolutions
   - Global average pooling
   - Dropout
   - About 111k parameters

Loss: `CrossEntropyLoss`  
Optimizer: Adam  
Selection metric: validation **macro F1**

## Experiments

| Experiment | Architecture | Learning rate | Batch size |
|---|---|---:|---:|
| E1 | BaselineCNN | 0.001 | 64 |
| E2 | BaselineCNN | 0.0001 | 64 |
| E3 | BaselineCNN | 0.001 | 32 |
| M2 | ImprovedCNN | best baseline setup | best baseline setup |

## Final results

**Selected model:** E1 BaselineCNN  

Selected by the highest validation macro F1-score.

| Metric | Value |
|---|---:|
| Test accuracy | **89.40%** |
| Test macro F1 | **89.32%** |

Validation performance was slightly higher than test performance. The small gap indicates reasonable generalization to unseen EuroSAT images.

## Installation

```bash
pip install -r requirements.txt
```

Required libraries:

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Matplotlib
- scikit-learn
- Pillow

## How to run

### Local

1. Install the requirements above.
2. Open `INFO_6147_Capstone_EuroSAT.ipynb`.
3. Run all cells top to bottom.
4. EuroSAT downloads automatically into `./data`.
5. The selected model is saved to `./models/final_eurosat_cnn.pth`.

### Google Colab

1. Open the notebook with the Colab badge above.
2. Select a GPU runtime if available.
3. Use **Runtime → Run all**.

Colab link:

https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb

## Project structure

```text
eurosat-satellite-image-classification-pytorch/
├── INFO_6147_Capstone_EuroSAT.ipynb
├── README.md
├── requirements.txt
├── .gitignore
└── documents/
    ├── INFO_6147_Capstone_Report.pdf
    ├── INFO_6147_Capstone_Presentation.pptx
    └── INFO_6147_Capstone_Presentation.pdf
```

`data/` and `models/` are created automatically when the notebook runs and are excluded from Git.

## Documents

- Report: [`documents/INFO_6147_Capstone_Report.pdf`](documents/INFO_6147_Capstone_Report.pdf)
- Presentation (PowerPoint): [`documents/INFO_6147_Capstone_Presentation.pptx`](documents/INFO_6147_Capstone_Presentation.pptx)
- Presentation (PDF): [`documents/INFO_6147_Capstone_Presentation.pdf`](documents/INFO_6147_Capstone_Presentation.pdf)

## Scope and limitations

- The model classifies images into the ten EuroSAT classes only.
- It is not a universal satellite image recognition system.
- This project uses a balanced 10,000-image subset, RGB images only, and one random seed.

## References

1. Helber, P., Bischke, B., Dengel, A., & Borth, D. (2019). EuroSAT: A novel dataset and deep learning benchmark for land use and land cover classification. *IEEE JSTARS*.
2. Helber et al. (2018). Introducing EuroSAT. *IGARSS*.
3. EuroSAT repository: https://github.com/phelber/EuroSAT
4. Torchvision EuroSAT documentation
5. Paszke et al. (2019). PyTorch
6. Kingma & Ba (2015). Adam
