"""
01_get_and_clean_data.py
========================
Stage 1 — Load, clean and save the MEPS HC-243 data.

Input:  data/h243.dta
Output: data/meps_clean.parquet
        figures/01_target_distribution.png
        figures/01_expenditure_by_age.png
        figures/01_chronic_prevalence.png
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from helpers import load_meps, build_analytic_sample, CHRONIC_VARS

# 1. Load raw data
print("Loading MEPS HC-243 ...")
raw = load_meps(ROOT / "data" / "h243.dta")
print(f"  Raw shape: {raw.shape[0]:,} × {raw.shape[1]:,}")

n_raw = len(raw)
n_adults_raw = int(((raw["AGE22X"] >= 18) & (raw["PERWT22F"] > 0)).sum())

# 2. Build analytic sample
print("\nBuilding analytic sample (adults 18+, positive weight) ...")
df = build_analytic_sample(raw)
print(f"  Clean shape: {df.shape[0]:,} × {df.shape[1]:,}")

print(f"\n  Target (totexp):")
print(f"    Zeros: {(df['totexp'] == 0).sum():,} ({(df['totexp'] == 0).mean():.1%})")
pos = df.loc[df["totexp"] > 0, "totexp"]
print(f"    Mean (positive): ${pos.mean():,.0f}")
print(f"    Median (positive): ${pos.median():,.0f}")

# 3. Handle missing values
print("\nHandling missing values ...")

for col in ["RTHLTH53", "MNHLTH53"]:
    if col in df.columns and df[col].isna().any():
        mode_val = df[col].mode().iloc[0]
        n_imp = df[col].isna().sum()
        df[col] = df[col].fillna(mode_val)
        print(f"  {col}: imputed {n_imp} with mode={mode_val}")

for col in CHRONIC_VARS:
    if col in df.columns and df[col].isna().any():
        n_imp = df[col].isna().sum()
        df[col] = df[col].fillna(0)
        print(f"  {col}: imputed {n_imp} NaN → 0")

df["n_chronic"] = df[CHRONIC_VARS].sum(axis=1)

if "educ_years" in df.columns and df["educ_years"].isna().any():
    med = df["educ_years"].median()
    n_imp = df["educ_years"].isna().sum()
    df["educ_years"] = df["educ_years"].fillna(med)
    print(f"  educ_years: imputed {n_imp} with median={med}")

if "region" in df.columns:
    n_drop = df["region"].isna().sum()
    if n_drop > 0:
        df = df.dropna(subset=["region"])
        print(f"  region: dropped {n_drop} rows")

if "married" in df.columns and df["married"].isna().any():
    n_imp = df["married"].isna().sum()
    df["married"] = df["married"].fillna(0)
    print(f"  married: imputed {n_imp} NaN → 0")

print(f"\n  Final: {df.shape[0]:,} × {df.shape[1]:,}, NaN remaining: {df.isna().sum().sum()}")

# Descriptive statistics quoted in the paper
y = df["totexp"]
age_bins = [18, 30, 40, 50, 60, 70, 86]
age_labels = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-85"]
age_mean = df.groupby(pd.cut(df["age"], bins=age_bins, labels=age_labels, right=False),
                      observed=True)["totexp"].mean()
stats = {
    "n_raw": n_raw, "n_adults_positive_weight": n_adults_raw, "n_final": len(df),
    "share_zero": (y == 0).mean(), "mean": y.mean(), "median": y.median(),
    "p90": y.quantile(0.90), "p99": y.quantile(0.99), "max": y.max(),
    "top1pct_share_of_spending": y[y >= y.quantile(0.99)].sum() / y.sum(),
    "top10pct_share_of_spending": y[y >= y.quantile(0.90)].sum() / y.sum(),
    "mean_age": df["age"].mean(), "share_female": df["female"].mean(),
    "mean_n_chronic": df["n_chronic"].mean(),
}
stats.update({f"prev_{c}": (df[c] == 1).mean() for c in CHRONIC_VARS})
stats.update({f"mean_totexp_age_{k}": v for k, v in age_mean.items()})
pd.Series(stats, name="value").to_csv(ROOT / "data" / "descriptive_stats.csv")
print("\nDescriptive statistics:")
print(pd.Series(stats).to_string())

# 4. Save
out_path = ROOT / "data" / "meps_clean.parquet"
df.to_parquet(out_path, index=False)
print(f"\nSaved {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)")

# 5. Figures
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)
sns.set_style("whitegrid")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].hist(df["totexp"].clip(upper=100_000), bins=80, color="#2196F3", edgecolor="white", alpha=0.85)
axes[0].set_xlabel("Total Health Expenditure ($)")
axes[0].set_ylabel("Count")
axes[0].set_title("Distribution of Health Expenditures\n(capped at $100k)")
axes[0].axvline(df["totexp"].median(), color="red", ls="--", label=f'Median = ${df["totexp"].median():,.0f}')
axes[0].axvline(df["totexp"].mean(), color="orange", ls="--", label=f'Mean = ${df["totexp"].mean():,.0f}')
axes[0].legend()

log_pos = np.log1p(df.loc[df["totexp"] > 0, "totexp"])
axes[1].hist(log_pos, bins=60, color="#4CAF50", edgecolor="white", alpha=0.85)
axes[1].set_xlabel("log(1 + Expenditure)")
axes[1].set_ylabel("Count")
axes[1].set_title("Log-transformed (positive only)")
plt.tight_layout()
plt.savefig(FIG / "01_target_distribution.png", dpi=150, bbox_inches="tight")
plt.close()

age_bins = [18, 30, 40, 50, 60, 70, 86]
age_labels = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-85"]
df["age_group"] = pd.cut(df["age"], bins=age_bins, labels=age_labels, right=False)
fig, ax = plt.subplots(figsize=(8, 5))
agg = df.groupby("age_group", observed=True)["totexp"].agg(["mean", "median"]).reset_index()
x = range(len(agg))
ax.bar(x, agg["mean"], width=0.4, align="edge", label="Mean", color="#2196F3")
ax.bar([i + 0.4 for i in x], agg["median"], width=0.4, align="edge", label="Median", color="#FF9800")
ax.set_xticks([i + 0.2 for i in x])
ax.set_xticklabels(agg["age_group"])
ax.set_xlabel("Age Group")
ax.set_ylabel("Health Expenditure ($)")
ax.set_title("Mean vs. Median Health Expenditure by Age Group")
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "01_expenditure_by_age.png", dpi=150, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(figsize=(10, 5))
cond_labels = ["Diabetes", "Hypertension", "CHD", "Angina", "Heart attack",
               "Other heart", "Stroke", "Emphysema", "Asthma", "Cancer", "Arthritis"]
prev = [(df[c] == 1).mean() * 100 for c in CHRONIC_VARS]
bars = ax.barh(cond_labels, prev, color="#E91E63", alpha=0.8)
ax.set_xlabel("Prevalence (%)")
ax.set_title("Prevalence of Chronic Conditions in Analytic Sample")
for bar, p in zip(bars, prev):
    ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2, f"{p:.1f}%", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(FIG / "01_chronic_prevalence.png", dpi=150, bbox_inches="tight")
plt.close()

print("\n✓ Data cleaning complete.")
