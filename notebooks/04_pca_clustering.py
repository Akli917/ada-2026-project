"""
04_pca_clustering.py
====================
Stage 4 — PCA (week 11) and K-Means clustering (week 12).

Input:  data/meps_clean.parquet
Output: figures/04_pca_variance.png
        figures/04_pca_biplot.png
        figures/04_cluster_expenditure.png
        figures/04_cluster_profiles.png
"""

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from helpers import CHRONIC_VARS, CONT_FEATURES

df = pd.read_parquet(ROOT / "data" / "meps_clean.parquet")
print(f"Loaded {len(df):,} rows")

# Ex-ante features only (same as the supervised models)
pca_features = CONT_FEATURES + CHRONIC_VARS

X_pca = df[pca_features].fillna(0).values
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_pca)

# PCA — full
pca_full = PCA()
pca_full.fit(X_scaled)
cumvar = np.cumsum(pca_full.explained_variance_ratio_)
n_90 = int(np.searchsorted(cumvar, 0.90)) + 1
n_95 = int(np.searchsorted(cumvar, 0.95)) + 1
print(f"\n  Components for 90% variance: {n_90}")
print(f"  Components for 95% variance: {n_95}")

# PCA 2D for biplot
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_scaled)
loadings = pca_2d.components_.T

# K-Means
print("\n  K-MEANS CLUSTERING")
pca_clust = PCA(n_components=n_90)
X_reduced = pca_clust.fit_transform(X_scaled)

sil_scores = {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = km.fit_predict(X_reduced)
    sil = silhouette_score(X_reduced, labels, sample_size=5000, random_state=42)
    sil_scores[k] = sil
    print(f"    k={k}: silhouette={sil:.4f}")

best_k = max(sil_scores, key=sil_scores.get)
pd.Series(sil_scores, name="silhouette").to_csv(ROOT / "data" / "silhouette_scores.csv")
pd.DataFrame({"n_components_90": [n_90], "n_components_95": [n_95],
              "pc1_var": [pca_full.explained_variance_ratio_[0]],
              "pc2_var": [pca_full.explained_variance_ratio_[1]]}).to_csv(ROOT / "data" / "pca_summary.csv", index=False)
print(f"\n  Best k = {best_k} (silhouette = {sil_scores[best_k]:.4f})")

km_final = KMeans(n_clusters=best_k, n_init=20, random_state=42)
df["cluster"] = km_final.fit_predict(X_reduced).astype(int)

profile_cols = ["age", "female", "n_chronic", "RTHLTH53", "MNHLTH53", "totexp", "has_expense",
                "n_office_visits", "n_inpatient", "n_prescriptions"]
for c in range(best_k):
    sub = df[df["cluster"] == c]
    print(f"\n  Cluster {c} (n={len(sub):,}, {len(sub)/len(df):.1%}):")
    for col in profile_cols:
        print(f"    {col:20s}: {sub[col].mean():.2f}")
prof = df.groupby("cluster")[profile_cols].mean().astype(float)
prof["n"] = df.groupby("cluster").size()
prof["share"] = prof["n"] / len(df)
prof["median_totexp"] = df.groupby("cluster")["totexp"].median()
prof.to_csv(ROOT / "data" / "cluster_profiles.csv")

# --- Figures ---
FIG = ROOT / "figures"
sns.set_style("whitegrid")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].bar(range(1, len(pca_full.explained_variance_ratio_) + 1),
            pca_full.explained_variance_ratio_, color="#2196F3", alpha=0.8)
axes[0].set_xlabel("Principal Component"); axes[0].set_ylabel("Explained Variance Ratio")
axes[0].set_title("Scree Plot"); axes[0].set_xlim(0.5, 15.5)

axes[1].plot(range(1, len(cumvar) + 1), cumvar, "o-", color="#E91E63")
axes[1].axhline(0.90, ls="--", color="gray", label="90%")
axes[1].axhline(0.95, ls="--", color="gray", alpha=0.5, label="95%")
axes[1].axvline(n_90, ls=":", color="#2196F3", label=f"{n_90} PCs for 90%")
axes[1].set_xlabel("Number of Components"); axes[1].set_ylabel("Cumulative Variance")
axes[1].set_title("Cumulative Explained Variance"); axes[1].legend(fontsize=9); axes[1].set_xlim(0.5, 21.5)
plt.tight_layout()
plt.savefig(FIG / "04_pca_variance.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved 04_pca_variance.png")

# Biplot
fig, ax = plt.subplots(figsize=(10, 8))
colors_arr = sns.color_palette("Set2", best_k)
c_colors = [colors_arr[int(c)] for c in df["cluster"].values]
ax.scatter(X_2d[:, 0], X_2d[:, 1], c=c_colors, alpha=0.3, s=5, edgecolors="none")
for c in range(best_k):
    ax.scatter([], [], c=[colors_arr[c]], label=f"Cluster {c}", s=30)
ax.legend(title="Cluster", loc="upper right")

scale = 7
lengths = np.sqrt(loadings[:, 0]**2 + loadings[:, 1]**2)
top_idx = set(np.argsort(lengths)[-7:])
name_map = {"DIABDX_M18": "Diabetes", "HIBPDX": "HBP", "CANCERDX": "Cancer", "ARTHDX": "Arthritis",
            "RTHLTH53": "Health status",
            "MNHLTH53": "Mental health", "n_chronic": "# Chronic", "educ_years": "Education", "age": "Age",
            "CHDDX": "CHD", "ANGIDX": "Angina", "MIDX": "Heart attack", "OHRTDX": "Other heart",
            "STRKDX": "Stroke", "EMPHDX": "Emphysema", "ASTHDX": "Asthma"}
for i, fname in enumerate(pca_features):
    if i in top_idx:
        label = name_map.get(fname, fname)
        ax.annotate(label, xy=(loadings[i, 0] * scale, loadings[i, 1] * scale), fontsize=8, color="black", ha="center",
                    arrowprops=dict(arrowstyle="->", color="red", lw=1.2),
                    xytext=(loadings[i, 0] * scale * 1.3, loadings[i, 1] * scale * 1.3))

ax.set_xlabel(f"PC1 ({pca_2d.explained_variance_ratio_[0]:.1%} variance)")
ax.set_ylabel(f"PC2 ({pca_2d.explained_variance_ratio_[1]:.1%} variance)")
ax.set_title("PCA Biplot — MEPS Health Data")
plt.tight_layout()
plt.savefig(FIG / "04_pca_biplot.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 04_pca_biplot.png")

# Cluster expenditure
fig, ax = plt.subplots(figsize=(10, 6))
box_data = [df.loc[df["cluster"] == c, "totexp"].clip(upper=80_000).values for c in range(best_k)]
bp = ax.boxplot(box_data, tick_labels=[f"Cluster {c}" for c in range(best_k)], patch_artist=True, showfliers=False)
for patch, col in zip(bp["boxes"], colors_arr):
    patch.set_facecolor(col)
ax.set_ylabel("Total Health Expenditure ($)")
ax.set_title("Expenditure by Cluster (capped $80k)")
means = [df.loc[df["cluster"] == c, "totexp"].mean() for c in range(best_k)]
ax.scatter(range(1, best_k + 1), means, color="red", marker="D", s=60, zorder=5, label="Mean")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "04_cluster_expenditure.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 04_cluster_expenditure.png")

# Cluster profiles heatmap
PROFILE_LABELS = {"age": "Age", "female": "Female", "n_chronic": "# chronic", "RTHLTH53": "Phys. health\n(1=exc., 5=poor)",
                  "MNHLTH53": "Mental health\n(1=exc., 5=poor)", "totexp": "Spending ($)", "has_expense": "Any spending",
                  "n_office_visits": "Office visits*", "n_inpatient": "Inpatient stays*", "n_prescriptions": "Prescriptions*"}
profile_data = df.groupby("cluster")[profile_cols].mean().astype(float)
overall_mean = df[profile_cols].astype(float).mean()
overall_std = df[profile_cols].astype(float).std().replace(0, 1)
profile_norm = (profile_data - overall_mean) / overall_std
fig, ax = plt.subplots(figsize=(13, 3.5))
sns.heatmap(profile_norm, annot=profile_data.round(2), fmt="", cmap="RdYlBu_r",
            xticklabels=[PROFILE_LABELS[c] for c in profile_cols],
            yticklabels=[f"Cluster {c}" for c in range(best_k)],
            ax=ax, center=0, linewidths=0.5, cbar_kws={"label": "SD from sample mean"})
ax.set_title("Cluster profiles: cell = cluster mean, colour = distance from sample mean (SD)\n"
             "* realised outcomes, shown for description only (not used for clustering)")
plt.tight_layout()
plt.savefig(FIG / "04_cluster_profiles.png", dpi=150, bbox_inches="tight")
plt.close()
print("Saved 04_cluster_profiles.png")

print("\n✓ PCA & clustering complete.")
