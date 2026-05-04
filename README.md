# CSP 571 Final Project — Predicting Diabetes Risk

A comparative study of statistical learning methods applied to the **CDC Diabetes Health Indicators** dataset (UCI ML Repository #891) — a binary classification task to predict whether a U.S. adult has diabetes / pre-diabetes from 21 self-reported health and lifestyle indicators (~253K respondents, 2015 BRFSS survey).

This repository contains the full reproducible pipeline: data download, preprocessing, EDA, model training (six learners), evaluation, and visualization.

---

## Repository structure

```
csp571_project/
├── R/                          # PRIMARY pipeline (run end-to-end via 00_main.R)
│   ├── 00_main.R               # Orchestrator: source this to run everything
│   ├── 01_setup.R              # Installs + loads packages
│   ├── 02_preprocess.R         # Load, dedupe, scale, stratified 70/30 split
│   ├── 03_eda.R                # Five EDA plots
│   ├── 04_models.R             # Trains 6 models
│   └── 05_evaluate.R           # Test-set metrics + ROC overlay
├── python/                     # SECONDARY helpers
│   ├── download_dataset.py     # Pulls CSV from UCI via ucimlrepo
│   └── pca_visualization.py    # PCA scree + 2-D scatter (ISLR2 Ch. 12)
├── data/                       # Place CSV here
├── plots/                      # All PNGs land here
├── results/                    # model_comparison.csv
└── README.md
```

---

## Quick start (≈10–15 minutes wall time)

### 1. Get the data
**Option A — Python helper:**
```bash
pip install ucimlrepo pandas scikit-learn matplotlib
python python/download_dataset.py
```

**Option B — Manual:**
Download from <https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators>, place `diabetes_binary_health_indicators_BRFSS2015.csv` into `data/`.

### 2. Run the R pipeline
Open R or RStudio, set the working directory to the project root, then:
```r
source("R/00_main.R")
```
This installs missing packages, runs all five stages, and writes:
- `plots/01_class_balance.png` … `plots/07_rf_importance.png`
- `results/model_comparison.csv`

### 3. (Optional) Add PCA visualization
```bash
python python/pca_visualization.py
```
Adds `plots/08_pca_variance.png` and `plots/09_pca_scatter.png`.

---

## Methodology summary

| Stage          | Technique                                            | ISLR2 Ch. |
|----------------|------------------------------------------------------|-----------|
| Preprocessing  | Dedupe, factor coercion, z-scoring continuous vars   | 2         |
| EDA            | Density / bar / correlation / loess overlay plots    | 2         |
| Baseline       | Logistic regression                                  | 4         |
| Regularization | Lasso logistic (5-fold CV, `glmnet`)                 | 6         |
| Trees          | Random forest (500 trees), Gradient boosting (1000)  | 8         |
| Margin         | Linear-kernel SVM (sub-sample for tractability)      | 9         |
| Neural         | Single-hidden-layer NN (`nnet`, 8 units, decay 0.01) | 10        |
| Unsupervised   | PCA (Python helper)                                  | 12        |

All supervised models are evaluated on the same held-out 30 % stratified test set with **Accuracy, Sensitivity, Specificity, Precision, F1, AUC**.

---

## Dependencies

**R (auto-installed by `01_setup.R`):**
data.table, dplyr, ggplot2, tidyr, caret, glmnet, randomForest, gbm, e1071, nnet, pROC, corrplot

**Python (optional helpers):**
ucimlrepo, pandas, numpy, scikit-learn, matplotlib

---

## Reproducibility

- All randomness is controlled by `set.seed(571)` in R and `np.random.RandomState(571)` in Python.
- The 70/30 train/test split is stratified by the target.
- Lasso uses 5-fold CV; the final model uses `lambda.min`.

---

## Authors & License

CSP 571 Spring 2026 — Illinois Institute of Technology.
Code released under MIT for academic use; see UCI dataset license for data terms.
