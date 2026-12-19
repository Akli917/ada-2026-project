# ML vs. Actuarial Models for Health Insurance Cost Prediction

**Advanced Data Analytics — HEC Lausanne, Autumn 2026** · Mohand-Akli Chaouch

Do a random forest, gradient boosting or a neural network predict an adult's annual health expenditure better than the Tweedie GLM used in actuarial pricing, when every model only sees information an insurer has **before** the year starts? Data: Medical Expenditure Panel Survey 2022 (MEPS HC-243), 17,387 adults.

- Paper: [`paper.pdf`](paper.pdf) (LaTeX source in `paper/main.tex`, SIAM template)
- Recording (≈15 min): `recording.mp4`, or the link here if the file is too large: _to be added_

## Main results (test set, n = 3,478)

| Model              | RMSE ($) | MAE ($) | R²     | Gini  | Balance |
|--------------------|---------:|--------:|-------:|------:|--------:|
| Tweedie GLM        | 19,986   | 8,689   | 0.087  | 0.560 | 1.03    |
| Random Forest      | 20,043   | 8,866   | 0.082  | 0.542 | 1.03    |
| Gradient Boosting  | 20,067   | 8,863   | 0.079  | 0.527 | 1.01    |
| Neural Network     | 21,044   | 7,413   | −0.012 | 0.543 | 0.40    |

The GLM is not beaten. Balance = mean prediction / mean actual cost: the neural network's low MAE comes from predicting only 40% of total cost.

Stage 5 shows that adding same-year utilisation (visits, stays, prescriptions — unknown when a premium is set) would have made the tree models look far better (R² ≈ 0.34, Gini ≈ 0.84). That is target leakage, and it is excluded from the main results.

## How to reproduce

Requirements: Python 3.10+ and the packages in `requirements.txt`.

```bash
pip install -r requirements.txt
python notebooks/01_get_and_clean_data.py
python notebooks/02_glm_baseline.py
python notebooks/03_ml_models.py
python notebooks/04_pca_clustering.py
python notebooks/05_leakage_check.py
```

Run from the repository root, in this order: each stage loads what the previous one saved. Total running time: **about 30 seconds** on the course workspace. No resource beyond the workspace is needed. Seeds are fixed, so every number and figure is regenerated identically.

| Stage | Script | Produces |
|---|---|---|
| 1 | `01_get_and_clean_data.py` | `data/meps_clean.parquet`, `data/descriptive_stats.csv`, figures `01_*` |
| 2 | `02_glm_baseline.py` | `data/model_metrics.csv`, `data/glm_coefficients.csv`, figures `02_*` |
| 3 | `03_ml_models.py` | `data/model_metrics.csv` (completed), `data/shap_importance.csv`, `data/rf_importance.csv`, figures `03_*` |
| 4 | `04_pca_clustering.py` | `data/pca_summary.csv`, `data/silhouette_scores.csv`, `data/cluster_profiles.csv`, figures `04_*` |
| 5 | `05_leakage_check.py` | `data/leakage_metrics.csv`, figure `05_leakage_comparison.png` |

Shared code (predictor list, train/test split, preprocessing, metrics, feature names) is in `src/helpers.py`.

## Data

`data/h243.dta` is the MEPS 2022 Full Year Consolidated Data File (HC-243), Stata format, published by the Agency for Healthcare Research and Quality (AHRQ): <https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-243>.

**Licence:** MEPS public use files are U.S. government data released for public use, with personal identifiers removed. AHRQ asks that users cite AHRQ and MEPS as the data source (see the data use agreement in the HC-243 documentation).

## Repository structure

```
├── paper.pdf                     research paper
├── README.md
├── requirements.txt
├── data/
│   ├── h243.dta                  raw MEPS HC-243
│   ├── meps_clean.parquet        cleaned sample (17,387 × 34)
│   └── *.csv                     all numbers quoted in the paper
├── notebooks/                    one script per stage (01–05)
├── src/helpers.py                shared code
├── figures/                      all figures, produced by the scripts
└── paper/main.tex                LaTeX source of the paper
```

## Tools

Code and text were written with the help of Claude (Anthropic); see the appendix of the paper for the full declaration.
