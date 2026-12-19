"""
02_glm_baseline.py
==================
Stage 2 — Actuarial baseline: Tweedie GLM for health expenditure prediction.

Input:  data/meps_clean.parquet
Output: figures/02_glm_coefficients.png
        figures/02_glm_actual_vs_predicted.png
        figures/02_glm_residuals.png
        data/model_metrics.csv
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import TweedieRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from helpers import normalised_gini

df = pd.read_parquet(ROOT / "data" / "meps_clean.parquet")
print(f"Loaded {len(df):,} rows")

cont_features = [
    "age", "educ_years", "n_chronic",
    "RTHLTH53", "MNHLTH53",
    "n_office_visits", "n_outpatient", "n_er_visits",
    "n_inpatient", "n_prescriptions",
]
cat_features = ["female", "married", "race", "region", "poverty_cat", "INSCOV22"]
chronic_cols = [
    "DIABDX_M18", "HIBPDX", "CHDDX", "ANGIDX", "MIDX",
    "OHRTDX", "STRKDX", "EMPHDX", "ASTHDX", "CANCERDX", "ARTHDX",
]

all_features = cont_features + cat_features + chronic_cols
target = "totexp"

X = df[all_features].copy()
y = df[target].values
for c in cat_features:
    X[c] = X[c].astype(str)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=df["has_expense"].values,
)
print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), cont_features),
        ("cat", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="infrequent_if_exist"), cat_features),
        ("chronic", "passthrough", chronic_cols),
    ]
)

tweedie_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", TweedieRegressor(power=1.5, alpha=1.0, max_iter=1000, link="log")),
])

print("\nFitting Tweedie GLM (power=1.5, log link) ...")
tweedie_pipe.fit(X_train, y_train)

y_pred_train = np.clip(tweedie_pipe.predict(X_train), 0, None)
y_pred_test = np.clip(tweedie_pipe.predict(X_test), 0, None)

def print_metrics(y_true, y_pred, label):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    gini = normalised_gini(y_true, y_pred)
    print(f"\n  {label}")
    print(f"    RMSE  = ${rmse:,.0f}")
    print(f"    MAE   = ${mae:,.0f}")
    print(f"    R²    = {r2:.4f}")
    print(f"    Gini  = {gini:.4f}")
    return {"rmse": rmse, "mae": mae, "r2": r2, "gini": gini}

print("\n" + "=" * 60)
print("  TWEEDIE GLM — RESULTS")
print("=" * 60)
train_metrics = print_metrics(y_train, y_pred_train, "TRAIN")
test_metrics = print_metrics(y_test, y_pred_test, "TEST")

metrics_df = pd.DataFrame({
    "model": ["Tweedie GLM"],
    "rmse": [test_metrics["rmse"]],
    "mae": [test_metrics["mae"]],
    "r2": [test_metrics["r2"]],
    "gini": [test_metrics["gini"]],
})
metrics_df.to_csv(ROOT / "data" / "model_metrics.csv", index=False)

model = tweedie_pipe.named_steps["model"]
feature_names = tweedie_pipe.named_steps["prep"].get_feature_names_out()
coefs = pd.Series(model.coef_, index=feature_names).sort_values()

print(f"\n  Top 10 positive coefficients:")
for name, val in coefs.tail(10).items():
    print(f"    {name:35s}: {val:+.4f} (×{np.exp(val):.2f})")

print(f"\n  Top 10 negative coefficients:")
for name, val in coefs.head(10).items():
    print(f"    {name:35s}: {val:+.4f} (×{np.exp(val):.2f})")

# Figures
FIG = ROOT / "figures"
sns.set_style("whitegrid")

fig, ax = plt.subplots(figsize=(10, 8))
top = pd.concat([coefs.head(10), coefs.tail(10)])
colors = ["#E91E63" if v < 0 else "#2196F3" for v in top.values]
top.plot.barh(ax=ax, color=colors)
ax.set_xlabel("Coefficient (log link)")
ax.set_title("Tweedie GLM — Top 20 Coefficients\n(exp(coef) = multiplicative effect on cost)")
ax.axvline(0, color="black", lw=0.8)
plt.tight_layout()
plt.savefig(FIG / "02_glm_coefficients.png", dpi=150, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(figsize=(8, 8))
idx = np.random.RandomState(42).choice(len(y_test), size=min(3000, len(y_test)), replace=False)
ax.scatter(y_test[idx], y_pred_test[idx], alpha=0.3, s=10, color="#2196F3")
ax.plot([0, 150_000], [0, 150_000], "r--", lw=1.5, label="Perfect prediction")
ax.set_xlabel("Actual ($)")
ax.set_ylabel("Predicted ($)")
ax.set_title("Tweedie GLM — Actual vs. Predicted")
ax.set_xlim(0, 150_000)
ax.set_ylim(0, 150_000)
ax.legend()
plt.tight_layout()
plt.savefig(FIG / "02_glm_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
residuals = y_test - y_pred_test
axes[0].scatter(y_pred_test, residuals, alpha=0.3, s=8, color="#4CAF50")
axes[0].axhline(0, color="red", ls="--")
axes[0].set_xlabel("Predicted ($)")
axes[0].set_ylabel("Residual ($)")
axes[0].set_title("Residuals vs. Predicted")
axes[0].set_xlim(0, 80_000)

axes[1].hist(residuals.clip(-50_000, 50_000), bins=80, color="#4CAF50", edgecolor="white", alpha=0.85)
axes[1].set_xlabel("Residual ($)")
axes[1].set_ylabel("Count")
axes[1].set_title("Residual Distribution (clipped ±$50k)")
axes[1].axvline(0, color="red", ls="--")
plt.tight_layout()
plt.savefig(FIG / "02_glm_residuals.png", dpi=150, bbox_inches="tight")
plt.close()

print("\n✓ GLM baseline complete.")
