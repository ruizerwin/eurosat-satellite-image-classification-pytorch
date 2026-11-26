# Publishing this project to GitHub

**Do not publish until you explicitly approve a publish/push step.**  
This file only prepares instructions. No remote repository has been created or modified by the project workflow.

Proposed repository name:

```text
eurosat-satellite-image-classification-pytorch
```

---

## What should be public

Include:

- `INFO_6147_Capstone_EuroSAT.ipynb`
- `INFO_6147_Project_Proposal.pdf`
- `README.md`
- `PUBLISH_GITHUB.md`
- `requirements.txt`
- `.gitignore`
- `docs/` report + presentation
- `results/` metrics CSV/JSON and `results/figures/`
- empty `data/`, `models/` placeholders (`.gitkeep`)

Exclude (already covered by `.gitignore`):

- `.venv/`
- downloaded EuroSAT files under `data/`
- model checkpoints (`models/*.pt`)
- credentials/tokens
- IDE folders
- `_tmp_*` scripts
- large intermediate HTML export if regenerated

---

## Option A — New standalone repository (recommended for the professor link)

1. Create a new empty GitHub repository named `eurosat-satellite-image-classification-pytorch` (public, so the professor can access it).
2. Do **not** initialize it with a README on GitHub if you will push this folder’s README.
3. In a terminal:

```powershell
cd C:\laragon\www\fanshawe-ai-ml\courses\INFO-6147-Deep-Learning-PyTorch\final-project

git init
git add README.md PUBLISH_GITHUB.md requirements.txt .gitignore `
  INFO_6147_Capstone_EuroSAT.ipynb INFO_6147_Project_Proposal.pdf `
  docs results data models
git status
git commit -m "Initial EuroSAT CNN capstone project for INFO-6147"
git branch -M main
git remote add origin https://github.com/<YOUR_GITHUB_USERNAME>/eurosat-satellite-image-classification-pytorch.git
git push -u origin main
```

4. Confirm the repository is **public** (or explicitly shared with the professor).
5. Open the repo in a private browser window / logged-out session to verify access.
6. Send/approve the final URL so it can be inserted into:
   - `README.md`
   - `INFO_6147_Capstone_EuroSAT.ipynb`
   - `docs/INFO_6147_Capstone_Report.md` / PDF
   - `docs/INFO_6147_Capstone_Presentation.pptx`

---

## Option B — Keep inside the existing `fanshawe-ai-ml` monorepo

If you prefer one course monorepo:

1. Commit `courses/INFO-6147-Deep-Learning-PyTorch/final-project/` to that repository.
2. Give the professor a direct folder URL on GitHub.
3. Still verify the link opens without private credentials.

This is acceptable academically, but a dedicated public repo (Option A) is usually clearer for capstone submission.

---

## Google Colab link template

After the repository is public:

```text
https://colab.research.google.com/github/<YOUR_GITHUB_USERNAME>/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb
```

Optional README badge:

```markdown
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<YOUR_GITHUB_USERNAME>/eurosat-satellite-image-classification-pytorch/blob/main/INFO_6147_Capstone_EuroSAT.ipynb)
```

---

## Professor access checklist

- [ ] Repository exists
- [ ] Visibility allows professor access (public recommended)
- [ ] README renders images from `results/figures/`
- [ ] Notebook opens on GitHub
- [ ] Colab link opens the notebook
- [ ] No secrets committed
- [ ] Confirmed URL recorded in report/presentation/notebook
