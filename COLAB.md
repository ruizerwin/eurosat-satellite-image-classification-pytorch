# Google Colab

**Notebook link:** [https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb](https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ruizerwin/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb)

**Repository:** [https://github.com/ruizerwin/eurosat-satellite-image-classification-pytorch](https://github.com/ruizerwin/eurosat-satellite-image-classification-pytorch)

# Google Colab compatibility (Step 26)

## Status

| Check | Status |
|---|---|
| Portable paths | Prepared |
| Automatic EuroSAT download | Prepared |
| CPU/GPU detection | Prepared |
| No Windows/RTX/credentials dependency | Prepared |
| Compatible checkpoint loading helper | Prepared |
| Colab detection + inline matplotlib | Prepared |
| Full pipeline defined in-notebook | Prepared |
| **Fresh Google Colab Run All** | **Not executed from this environment — you must verify** |

Do **not** claim full Colab certification until a fresh Colab **Runtime → Run all** succeeds on your account.

---

## How to verify (your Colab account)

1. Upload/open `INFO_6147_Capstone_EuroSAT.ipynb` in Google Colab  
   (best: from the published GitHub repo after Step 25 publish).
2. Runtime → Change runtime type → **GPU** if available.
3. Do **not** pip-install Windows CUDA wheels.
4. Runtime → **Run all**.
5. Confirm:
   - first cells print `Running in Google Colab: True`
   - EuroSAT downloads into `data/`
   - training/eval cells finish
   - files appear under `results/` and `models/`

---

## Expected runtime

From local GPU measurements (RTX-class):

- each custom CNN experiment: roughly 2–3 minutes
- optional ResNet18 transfer: ~4 minutes
- full notebook on Colab GPU: often **20–45+ minutes** (download + all experiments)
- CPU-only Colab: much longer

Exact Colab timing depends on quota, GPU type, and network speed.

---

## Notes already handled in code

- `PROJECT_ROOT` works if the notebook is the working directory
- `NUM_WORKERS = 0` (safer on Colab/Windows)
- `torch_load_checkpoint()` / `torch_load_object()` avoid hard dependence on newer `weights_only` behavior
- test-evaluation cell can re-run if `selected_model.json` already marks the test set as accessed
