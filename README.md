# ML vs. Actuarial Models for Health Insurance Cost Prediction

**Advanced Data Analytics — HEC Lausanne, Autumn 2026**

Individual semester project comparing a traditional Tweedie GLM against machine learning models (Random Forest, Gradient Boosting, Neural Network) for predicting individual health expenditures, using the 2022 Medical Expenditure Panel Survey (MEPS).

## Results summary

| Model              | RMSE ($) | MAE ($) | R²      | Gini |
|--------------------|----------|---------|---------|------|
| Tweedie GLM        | 86,842   | 9,262   | −16.24  | 0.78 |
| Random Forest      | 17,038   | 6,060   | 0.34    | 0.84 |
| Gradient Boosting  | 17,110   | 6,092   | 0.33    | 0.84 |
| Neural Network     | 18,029   | 5,517   | 0.26    | 0.83 |

## How to reproduce

### Requirements

```
pip install -r requirements.txt
```

Packages: numpy, pandas, scikit-learn, matplotlib, seaborn, pyarrow, shap.

### Data

The raw data file (`data/h243.dta`) is the MEPS 2022 Full Year Consolidated Data File (HC-243), available from [AHRQ](https://meps.ahrq.gov/mepsweb/data_stats/download_data_files_detail.jsp?cboPufNumber=HC-243).

### Running the code

Run the four scripts in order from the repository root:

```bash
python notebooks/01_get_and_clean_data.py
python notebooks/02_glm_baseline.py
python notebooks/03_ml_models.py
python notebooks/04_pca_clustering.py
```

Each script loads the output of the previous one. Total running time: **under 5 minutes** on a standard workspace.

### Paper

The paper (`paper/main.tex`) is typeset in the SIAM article style. Open the [SIAM template on Overleaf](https://www.overleaf.com/latex/templates/template-for-siam-journals/cbbdwqgfhrkd), replace the content with `main.tex`, and compile. The compiled PDF is `paper.pdf` at the root of the repository.

## Repository structure

```
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── h243.dta                  # Raw MEPS data
│   ├── meps_clean.parquet        # Cleaned sample (17,387 × 34)
│   └── model_metrics.csv         # All model results
├── notebooks/
│   ├── 01_get_and_clean_data.py  # Load, clean, save
│   ├── 02_glm_baseline.py       # Tweedie GLM
│   ├── 03_ml_models.py          # RF, GBM, MLP + SHAP
│   └── 04_pca_clustering.py     # PCA + k-means
├── src/
│   ├── __init__.py
│   └── helpers.py                # Shared functions and variable lists
├── figures/                      # All figures (produced by code)
└── paper/
    └── main.tex                  # Research paper (SIAM style)
```

## Licence

The MEPS data are public domain (U.S. government work). The code in this repository is provided for academic evaluation only.
