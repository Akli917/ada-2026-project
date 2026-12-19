"""
05_leakage_check.py
===================
Stage 5 — What happens if same-year utilisation is (wrongly) used as a predictor.

The main models (stages 2-3) use only information an insurer has before the
year starts. Here the four models are refitted with five same-year
utilisation counts added (office visits, outpatient visits, ER visits,
inpatient stays, prescriptions). These are only known at the end of the year
and mechanically drive spending, so this is target leakage. The point of this
stage is to show how much leakage flatters the results.

Input:  data/meps_clean.parquet
Output: data/leakage_metrics.csv
        figures/05_leakage_comparison.png
"""

import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import TweedieRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from helpers import UTIL_COLS, make_preprocessor, make_train_test, regression_metrics

df = pd.read_parquet(ROOT / "data" / "meps_clean.parquet")
X_train, X_test, y_train, y_test = make_train_test(df, extra_cont=UTIL_COLS)

# Same specifications as stages 2 and 3
models = {
    "Tweedie GLM": (TweedieRegressor(power=1.5, alpha=1.0, max_iter=1000, link="log"), False),
    "Random Forest": (RandomForestRegressor(n_estimators=300, max_depth=15, min_samples_leaf=10,
                                            n_jobs=-1, random_state=42), False),
    "Gradient Boosting": (HistGradientBoostingRegressor(max_iter=500, max_depth=8, learning_rate=0.05,
                                                        min_samples_leaf=20, l2_regularization=1.0,
                                                        random_state=42), False),
    "Neural Network (MLP)": (MLPRegressor(hidden_layer_sizes=(128, 64, 32), activation="relu", solver="adam",
                                          alpha=0.001, learning_rate="adaptive", learning_rate_init=0.001,
                                          max_iter=500, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=20, random_state=42), True),
}

rows = []
for name, (est, log_target) in models.items():
    pipe = Pipeline([("prep", make_preprocessor(extra_cont=UTIL_COLS)), ("model", est)])
    pipe.fit(X_train, np.log1p(y_train) if log_target else y_train)
    pred = pipe.predict(X_test)
    pred = np.clip(np.expm1(pred) if log_target else pred, 0, None)
    m = regression_metrics(y_test, pred)
    rows.append({"model": name, **m})
    print(f"  {name:22s} RMSE={m['rmse']:>10,.0f}  MAE={m['mae']:>7,.0f}  "
          f"R²={m['r2']:8.3f}  Gini={m['gini']:.3f}  Balance={m['balance']:.3f}")

leak = pd.DataFrame(rows)
leak.to_csv(ROOT / "data" / "leakage_metrics.csv", index=False)

# Figure: Gini and MAE, ex-ante vs leaky
clean = pd.read_csv(ROOT / "data" / "model_metrics.csv")
sns.set_style("whitegrid")
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
x = np.arange(len(clean))
for ax, metric, title in zip(axes, ["gini", "mae"],
                             ["Normalised Gini (higher is better)", "Mean absolute error, $ (lower is better)"]):
    ax.bar(x - 0.2, clean[metric], width=0.4, label="Ex-ante features (main results)", color="#2196F3")
    ax.bar(x + 0.2, leak[metric], width=0.4, label="+ same-year utilisation (leakage)", color="#E91E63")
    ax.set_xticks(x)
    ax.set_xticklabels(clean["model"], rotation=20, ha="right", fontsize=9)
    ax.set_title(title)
axes[0].set_ylim(0, 1)
axes[0].legend(fontsize=9, loc="lower left")
plt.tight_layout()
plt.savefig(ROOT / "figures" / "05_leakage_comparison.png", dpi=150, bbox_inches="tight")
plt.close()
print("\n✓ Leakage check complete.")
