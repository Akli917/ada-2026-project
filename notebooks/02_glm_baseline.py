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
from sklearn.linear_model import TweedieRegressor
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from helpers import regression_metrics, make_train_test, make_preprocessor, pretty_name

df = pd.read_parquet(ROOT / "data" / "meps_clean.parquet")
print(f"Loaded {len(df):,} rows")

X_train, X_test, y_train, y_test = make_train_test(df)
print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

preprocessor = make_preprocessor()

tweedie_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", TweedieRegressor(power=1.5, alpha=1.0, max_iter=1000, link="log")),
])

print("\nFitting Tweedie GLM (power=1.5, log link) ...")
tweedie_pipe.fit(X_train, y_train)

y_pred_train = np.clip(tweedie_pipe.predict(X_train), 0, None)
y_pred_test = np.clip(tweedie_pipe.predict(X_test), 0, None)

def print_metrics(y_true, y_pred, label):
    m = regression_metrics(y_true, y_pred)
    print(f"\n  {label}")
    print(f"    RMSE    = ${m['rmse']:,.0f}")
    print(f"    MAE     = ${m['mae']:,.0f}")
    print(f"    R²      = {m['r2']:.4f}")
    print(f"    Gini    = {m['gini']:.4f}")
    print(f"    Balance = {m['balance']:.3f}")
    return m

print("\n" + "=" * 60)
print("  TWEEDIE GLM — RESULTS")
print("=" * 60)
train_metrics = print_metrics(y_train, y_pred_train, "TRAIN")
test_metrics = print_metrics(y_test, y_pred_test, "TEST")

metrics_df = pd.DataFrame([{"model": "Tweedie GLM", **test_metrics}])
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

coefs.rename("coef").to_csv(ROOT / "data" / "glm_coefficients.csv")

# Figures
FIG = ROOT / "figures"
sns.set_style("whitegrid")

fig, ax = plt.subplots(figsize=(10, 8))
top = pd.concat([coefs.head(10), coefs.tail(10)])
top.index = [pretty_name(n) for n in top.index]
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
