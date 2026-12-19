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
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from helpers import normalised_gini

df = pd.read_parquet(ROOT / "data" / "meps_clean.parquet")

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
X = df[all_features].copy()
y = df["totexp"].values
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

def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    gini = normalised_gini(y_true, y_pred)
    print(f"\n  {name}")
    print(f"    RMSE={rmse:,.0f}  MAE={mae:,.0f}  R²={r2:.4f}  Gini={gini:.4f}")
    return {"model": name, "rmse": rmse, "mae": mae, "r2": r2, "gini": gini}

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

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
models = all_results["model"].values
colors = ["#9E9E9E", "#2196F3", "#4CAF50", "#FF9800"]

for ax, metric, title in zip(axes, ["mae", "gini", "rmse"],
    ["Mean Absolute Error\n(lower is better)", "Gini Coefficient\n(higher is better)", "RMSE\n(lower is better)"]):
    ax.bar(range(len(models)), all_results[metric], color=colors)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=25, ha="right", fontsize=9)
    ax.set_title(title)
    if metric == "gini":
        ax.set_ylim(0.5, 1.0)
plt.tight_layout()
plt.savefig(FIG / "03_model_comparison.png", dpi=150, bbox_inches="tight")
plt.close()

fig, ax = plt.subplots(figsize=(10, 8))
rf_importances.head(20).sort_values().plot.barh(ax=ax, color="#2196F3")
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
    shap.summary_plot(shap_values, X_test_prep, feature_names=feat_names, show=False, max_display=20)
    plt.tight_layout()
    plt.savefig(FIG / "03_shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved 03_shap_summary.png")
except ImportError:
    print("\nshap not installed — skipping SHAP analysis.")

print("\n✓ ML models complete.")
