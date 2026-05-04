"""
pca_visualization.py  --  Secondary unsupervised analysis (ISLR2 Ch. 12)

Loads the preprocessed CSV, runs PCA, and saves:
    plots/08_pca_variance.png   -- variance explained by component
    plots/09_pca_scatter.png    -- first 2 PCs colored by diabetes class

Usage (from project root):
    python python/pca_visualization.py
"""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
CSV  = ROOT / "data" / "diabetes_binary_health_indicators_BRFSS2015.csv"
PLOT_DIR = ROOT / "plots"
PLOT_DIR.mkdir(exist_ok=True)

if not CSV.exists():
    print(f"CSV missing: {CSV}\nRun python/download_dataset.py first.")
    sys.exit(1)

df = pd.read_csv(CSV).drop_duplicates()
y  = df["Diabetes_binary"].astype(int)
X  = df.drop(columns=["Diabetes_binary"])

X_std = StandardScaler().fit_transform(X)

pca = PCA(n_components=10).fit(X_std)
explained = pca.explained_variance_ratio_

# ---- variance plot ----
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(range(1, 11), explained, color="#2E86AB")
ax.plot(range(1, 11), np.cumsum(explained), color="#E63946",
        marker="o", label="Cumulative")
ax.set_xlabel("Principal Component")
ax.set_ylabel("Proportion of Variance Explained")
ax.set_title("Scree Plot - PCA on CDC Diabetes Features")
ax.legend()
fig.tight_layout()
fig.savefig(PLOT_DIR / "08_pca_variance.png", dpi=150)
print(f"[pca] Saved variance plot.  Cumulative @ 10 PCs: {np.cumsum(explained)[-1]:.3f}")

# ---- 2-D scatter ----
sample = np.random.RandomState(571).choice(len(X_std),
                                            size=min(8000, len(X_std)),
                                            replace=False)
proj = pca.transform(X_std[sample])[:, :2]
ys   = y.iloc[sample].values

fig, ax = plt.subplots(figsize=(7, 6))
ax.scatter(proj[ys == 0, 0], proj[ys == 0, 1], s=4, alpha=0.4,
           c="#2E86AB", label="No diabetes")
ax.scatter(proj[ys == 1, 0], proj[ys == 1, 1], s=4, alpha=0.5,
           c="#E63946", label="Diabetes")
ax.set_xlabel(f"PC1 ({explained[0]*100:.1f}%)")
ax.set_ylabel(f"PC2 ({explained[1]*100:.1f}%)")
ax.set_title("PCA Projection - First Two Components")
ax.legend()
fig.tight_layout()
fig.savefig(PLOT_DIR / "09_pca_scatter.png", dpi=150)
print("[pca] Saved scatter plot.")
