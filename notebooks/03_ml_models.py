"""
03_ml_models.py
===============
Stage 3 — ML models vs. actuarial GLM baseline.

Models: Random Forest, Gradient Boosting (HistGBR), Neural Network (MLP)

Input:  data/meps_clean.parquet, data/model_metrics.csv
Output: figures/03_model_comparison.png
        figures/03_feature_importance_rf.png
        figures/03_actual_vs_predicted_ml.png
        figures/03_shap_summary.png
        data/model_metrics.csv (updated)
"""

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from helpers import regression_metrics, make_train_test, make_preprocessor, pretty_name

df = pd.read_parquet(ROOT / "data" / "meps_clean.parquet")

X_train, X_test, y_train, y_test = make_train_test(df)
print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")

preprocessor = make_preprocessor()

def evaluate(name, y_true, y_pred):
    m = regression_metrics(y_true, y_pred)
    print(f"\n  {name}")
    print(f"    RMSE={m['rmse']:,.0f}  MAE={m['mae']:,.0f}  R²={m['r2']:.4f}  "
          f"Gini={m['gini']:.4f}  Balance={m['balance']:.3f}")
    return {"model": name, **m}

results = []

# --- Random Forest ---
print("\n" + "=" * 60 + "\n  RANDOM FOREST\n" + "=" * 60)
rf_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", RandomForestRegressor(n_estimators=300, max_depth=15, min_samples_leaf=10, n_jobs=-1, random_state=42)),
])
rf_pipe.fit(X_train, y_train)
y_pred_rf = np.clip(rf_pipe.predict(X_test), 0, None)
results.append(evaluate("Random Forest", y_test, y_pred_rf))

feat_names = rf_pipe.named_steps["prep"].get_feature_names_out()
rf_importances = pd.Series(rf_pipe.named_steps["model"].feature_importances_, index=feat_names).sort_values(ascending=False)

rf_importances.rename("mdi").to_csv(ROOT / "data" / "rf_importance.csv")

# --- Gradient Boosting ---
print("\n" + "=" * 60 + "\n  GRADIENT BOOSTING\n" + "=" * 60)
gb_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", HistGradientBoostingRegressor(max_iter=500, max_depth=8, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=42)),
])
gb_pipe.fit(X_train, y_train)
y_pred_gb = np.clip(gb_pipe.predict(X_test), 0, None)
results.append(evaluate("Gradient Boosting", y_test, y_pred_gb))
gb_model = gb_pipe.named_steps["model"]

# --- Neural Network ---
print("\n" + "=" * 60 + "\n  NEURAL NETWORK (MLP)\n" + "=" * 60)
y_train_log = np.log1p(y_train)
nn_pipe = Pipeline([
    ("prep", preprocessor),
    ("model", MLPRegressor(hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam", alpha=0.001,
                           learning_rate="adaptive", learning_rate_init=0.001, max_iter=500,
                           early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=42)),
])
nn_pipe.fit(X_train, y_train_log)
y_pred_nn = np.clip(np.expm1(nn_pipe.predict(X_test)), 0, None)
results.append(evaluate("Neural Network (MLP)", y_test, y_pred_nn))

# --- Comparison ---
glm_metrics = pd.read_csv(ROOT / "data" / "model_metrics.csv")
all_results = pd.concat([glm_metrics, pd.DataFrame(results)], ignore_index=True)
all_results.to_csv(ROOT / "data" / "model_metrics.csv", index=False)

print("\n" + "=" * 60 + "\n  MODEL COMPARISON\n" + "=" * 60)
print(all_results.to_string(index=False))

# --- Figures ---
FIG = ROOT / "figures"
sns.set_style("whitegrid")

fig, axes = plt.subplots(1, 4, figsize=(20, 5))
models = all_results["model"].values
colors = ["#9E9E9E", "#2196F3", "#4CAF50", "#FF9800"]
panels = [("mae", "Mean absolute error ($)\n(lower is better)"),
          ("rmse", "RMSE ($)\n(lower is better)"),
          ("gini", "Normalised Gini\n(higher is better)"),
          ("balance", "Balance: mean prediction / mean cost\n(1 = unbiased)")]
for ax, (metric, title) in zip(axes, panels):
    ax.bar(range(len(models)), all_results[metric], color=colors)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=9)
    ax.set_title(title)
    if metric == "gini":
        ax.set_ylim(0, 1)
    if metric == "balance":
        ax.axhline(1, color="black", ls="--", lw=1)
plt.tight_layout()
plt.savefig(FIG / "03_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(figsize=(10, 8))
rf_top = rf_importances.head(20).sort_values()
rf_top.index = [pretty_name(n) for n in rf_top.index]
rf_top.plot.barh(ax=ax, color="#2196F3")
ax.set_xlabel("Feature Importance (MDI)")
ax.set_title("Random Forest — Top 20 Feature Importances")
plt.tight_layout()
plt.savefig(FIG / "03_feature_importance_rf.png", dpi=150, bbox_inches="tight")
plt.close()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
preds = {"Random Forest": y_pred_rf, "Gradient Boosting": y_pred_gb, "Neural Network": y_pred_nn}
clrs = ["#2196F3", "#4CAF50", "#FF9800"]
rng = np.random.RandomState(42)
idx = rng.choice(len(y_test), size=min(2000, len(y_test)), replace=False)
for ax, (name, y_p), clr in zip(axes, preds.items(), clrs):
    ax.scatter(y_test[idx], y_p[idx], alpha=0.3, s=8, color=clr)
    ax.plot([0, 150_000], [0, 150_000], "r--", lw=1)
    ax.set_xlim(0, 150_000); ax.set_ylim(0, 150_000)
    ax.set_xlabel("Actual ($)"); ax.set_ylabel("Predicted ($)")
    ax.set_title(name)
plt.suptitle("Actual vs. Predicted — ML Models", fontsize=14)
plt.tight_layout()
plt.savefig(FIG / "03_actual_vs_predicted_ml.png", dpi=150, bbox_inches="tight")
plt.close()

# --- SHAP ---
try:
    import shap
    print("\nComputing SHAP values ...")
    X_test_prep = gb_pipe.named_steps["prep"].transform(X_test)
    explainer = shap.TreeExplainer(gb_model)
    shap_values = explainer.shap_values(X_test_prep)
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(shap_values, X_test_prep, feature_names=[pretty_name(n) for n in feat_names], show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(FIG / "03_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved 03_shap_summary.png")
    shap_imp = pd.Series(np.abs(shap_values).mean(axis=0), index=feat_names, name="mean_abs_shap")
    shap_imp.sort_values(ascending=False).to_csv(ROOT / "data" / "shap_importance.csv")
    print("\nTop 10 features by mean |SHAP|:")
    print(shap_imp.sort_values(ascending=False).head(10).to_string())
except ImportError:
    print("\nshap not installed — skipping SHAP analysis.")

print("\n✓ ML models complete.")
