# INFO-6147 Capstone – Requirement Traceability Audit (Step 27)

**Student:** Erwin Padilla  
**Project:** Satellite Image Classification Using CNNs with PyTorch (EuroSAT RGB)  
**Audit date:** 2026-11-26  

Status legend:

- **Complete** – evidence exists in the project artifacts
- **Complete** – local materials ready; remote publish not done
- **Prepared / unverified** – code ready; live external verification not done
- **Incomplete** – still required before final submission

---

## A. Official professor requirements (11)

| # | Professor requirement | Notebook section | Report section | Presentation slide | Supporting evidence | Status |
|---|---|---|---|---|---|---|
| 1 | Dataset selection | §6 Dataset description; §7 EDA; §8 Balanced subset | §6 Dataset description | Slide 4 EuroSAT dataset | `INFO_6147_Capstone_EuroSAT.ipynb`; `results/selected_subset_indices.csv`; `results/figures/eurosat_class_distribution.png`; `results/figures/eurosat_samples_per_class.png`; Torchvision EuroSAT RGB | **Complete** |
| 2 | Data preprocessing and augmentation | §10 Splits; §11 Preprocessing; §12 Augmentation; §13 DataLoaders | §7 Data preprocessing and augmentation; §8 Experimental methodology | Slide 5 Preprocessing and augmentation | `results/normalization_stats.json`; `results/split_indices.csv`; `results/figures/train_augmentation_examples.png`; train-only augmentation confirmed in notebook | **Complete** |
| 3 | Model selection and architecture | §14 BaselineCNN; §21 ImprovedCNN; §22 ResNet18 optional; §23–24 selection | §9 Model architectures; §14 Final model selection | Slides 6–7 architectures; Slide 9 comparison/selection | `BaselineCNN` / `ImprovedCNN` / ResNet18 cells; `results/selected_model.json`; `models/e4_best.pt` (local) | **Complete** |
| 4 | Model training | §15–17 training config/helpers/baseline train | §10 Training configuration | Slide 8 training/hparams | `results/baseline_training_history.csv`; `results/figures/baseline_training_curves.png`; early stopping + Adam + CrossEntropyLoss | **Complete** |
| 5 | Hyperparameter tuning | §18 Hyperparameter tuning (E1–E4) | §11 Hyperparameter experiments | Slide 8 | `results/experiments.csv`; `results/e2_history.csv`; `results/e3_history.csv`; `results/e4_history.csv`; `results/figures/hyperparameter_experiment_comparison.png` | **Complete** |
| 6 | Validation and evaluation | §19 Validation evaluation; §20 prediction visuals | §12 Validation evaluation of E4 | Slides 9–11 | `results/e4_validation_classification_report.csv`; `results/figures/e4_validation_confusion_matrix.png`; correct/incorrect prediction figures | **Complete** |
| 7 | Fine-tuning and iteration | §21 ImprovedCNN; §22 ResNet18 two-phase fine-tune; selection after comparison | §13 Model comparison; discussion of M2/M3 | Slides 7, 9, 12 | `results/improved_cnn_history.csv`; `results/resnet18_history.csv`; `results/model_comparison_table.csv`; iteration led to frozen E4 | **Complete** |
| 8 | Final model testing | §25 Held-out test evaluation | §15 Final test results | Slide 10 Final test results | `results/final_test_metrics.json`; `results/e4_test_classification_report.csv`; `results/figures/e4_test_confusion_matrix.png`; `results/e4_val_vs_test_comparison.csv` | **Complete** |
| 9 | Documentation and reporting | Title map; §§1–4 narrative; §30 report note | Full `docs/INFO_6147_Capstone_Report.md` + PDF | N/A (report deliverable) | `docs/INFO_6147_Capstone_Report.pdf`; proposal PDF; notebook markdown documentation | **Complete** |
| 10 | Presentation | §31 Presentation note | Appendix references presentation | Slides 1–14 + speaker notes | `docs/INFO_6147_Capstone_Presentation.pptx` | **Complete** |
| 11 | Conclusion and future work | §28 Conclusion and future work; §27 Discussion | §§20–21 Conclusion / Future work | Slide 13 | Notebook + report + presentation conclusion/future-work content | **Complete** |

---

## B. Additional submission / grading checks

| Item | Evidence | Status | Remaining work |
|---|---|---|---|
| Project proposal | `INFO_6147_Project_Proposal.pdf` | **Complete** | None |
| Running project (local) | Notebook executed through Steps 1–21 with saved metrics/checkpoints/figures | **Complete** | Optional: one clean full re-run before ZIP if desired |
| GitHub project page | `README.md`, `PUBLISH_GITHUB.md`, `.gitignore` prepared | **Complete** | Create/publish public repo; verify professor access; insert real URL into README/report/presentation/notebook |
| Google Colab compatibility | Portable paths, auto-download, device detect, checkpoint helpers; `COLAB.md` | **Prepared / unverified** | Fresh Colab **Run all** on your account; then mark verified |
| Final ZIP submission | Not packaged yet | **Incomplete** | Step 29 / final submission packaging |
| Present project including code | Presentation + notebook ready | **Complete (materials)** | Still need in-class/live presentation to professor |
| Confirmed GitHub URL recorded | https://github.com/ruizerwin/eurosat-satellite-image-classification-pytorch | **Complete** | Recorded in README/report/presentation/notebook |
| Colab notebook badge/link | Template only in README/PUBLISH docs | **Incomplete** | Add after publish + Colab verify |

---

## C. Key numerical consistency snapshot

These values are the frozen experimental outcomes used across notebook/report/presentation:

| Metric | Value | Source |
|---|---:|---|
| Selected model | E4 BaselineCNN | `results/selected_model.json` |
| Val accuracy | 0.9085 | `results/experiments.csv` |
| Val macro F1 | 0.9079 | `results/experiments.csv` |
| Test accuracy | 0.9080 | `results/final_test_metrics.json` |
| Test macro F1 | 0.9077 | `results/final_test_metrics.json` |
| Test loss | 0.2780 | `results/final_test_metrics.json` |

---

## D. Audit conclusion

- All **11 official content requirements** are evidenced as **Complete**.
- Submission blockers that remain:
  1. Publish/verify GitHub page (and insert real URL)
  2. Verify Colab Run All (optional but required before claiming Colab certification)
  3. Build final ZIP for submission
  4. Deliver the live presentation to the professor

No requirement was marked complete without an artifact path.
