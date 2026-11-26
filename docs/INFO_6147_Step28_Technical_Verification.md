# Step 28 – Technical Verification Report

**Date:** 2026-11-26  
**Project:** INFO-6147 EuroSAT CNN Capstone  
**Result:** **PASS** (0 failures)  
**Machine-readable log:** `results/step28_technical_verification.json`

---

## Checks performed

| Area | Result | Evidence |
|---|---|---|
| Softmax usage | PASS | Logits from `forward()`; Softmax only for probabilities/metrics |
| Loss function | PASS | `CrossEntropyLoss` present |
| Device placement | PASS | `cuda` if available else `cpu` |
| EuroSAT download | PASS | `download=True` |
| Absolute local path hardcoding in code | PASS | None found |
| Train/val/test transform isolation | PASS | Notebook isolation checks present |
| Split leakage (index overlap) | PASS | train/val/test disjoint in `split_indices.csv` |
| Split sizes | PASS | 7000 / 2000 / 1000 |
| Subset size | PASS | 10,000 |
| Required figures | PASS | 14/14 present |
| Required metrics/model/docs files | PASS | Present |
| Selected model protocol | PASS | E4 frozen; M3 excluded; test accessed after selection |
| Final package vs E4 weights | PASS | Exact match |
| Output shape | PASS | `[B, 10]` logits |
| Package normalization | PASS | Matches `normalization_stats.json` |
| Single-image inference smoke | PASS | Local EuroSAT JPG |
| Notebook code syntax | PASS | 49 code cells compile |
| Report image links | PASS | 14/14 resolve |
| Report ↔ experiments metrics | PASS | 0.9085 / 0.9079 / 0.9080 / 0.9077 |
| Presentation ↔ metrics | PASS | Contains E4 and matching values |
| GitHub URL fabrication | PASS | No concrete published project URL claimed |

---

## Notes (not failures)

1. Report/README still say GitHub is **pending publish** — expected until you approve a real push.
2. Live Google Colab **Run all** remains user-verified (Step 26).
3. Full end-to-end notebook re-execution was not re-run in this step; verification used saved artifacts + targeted smoke tests. A clean full Run All is optional before ZIP.

---

## Consistency snapshot

| Metric | Value |
|---|---:|
| Selected model | E4 BaselineCNN |
| Val accuracy | 0.9085 |
| Val macro F1 | 0.9079 |
| Test accuracy | 0.9080 |
| Test macro F1 | 0.9077 |

Notebook results, report, and presentation agree on these figures.

---

## Conclusion

No blocking technical errors were found. Remaining submission items are packaging/publishing related (ZIP, GitHub publish, optional Colab certify), not model/code correctness.
