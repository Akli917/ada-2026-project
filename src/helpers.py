"""
helpers.py — Shared utilities for the ADA semester project.

Project: ML vs. Actuarial Models for Health Insurance Cost Prediction
Data: MEPS HC-243 (2022 Full Year Consolidated)
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"

# ---------------------------------------------------------------------------
# MEPS codes — negative values are special codes
# ---------------------------------------------------------------------------
MEPS_NEGATIVE_CODES = {
    -15: "Cannot be computed",
    -9: "Not ascertained",
    -8: "DK",
    -7: "Refused",
    -1: "Inapplicable",
}


def load_meps(path: str | Path | None = None) -> pd.DataFrame:
    """Load the MEPS HC-243 Stata file and return a DataFrame."""
    if path is None:
        path = DATA_DIR / "h243.dta"
    return pd.read_stata(path, convert_categoricals=False)


# ---------------------------------------------------------------------------
# Cleaning utilities
# ---------------------------------------------------------------------------

def recode_negative_to_nan(
    df: pd.DataFrame,
    cols: list[str],
    inplace: bool = False,
) -> pd.DataFrame:
    """Replace MEPS negative special codes with NaN."""
    if not inplace:
        df = df.copy()
    for c in cols:
        if c in df.columns:
            df.loc[df[c] < 0, c] = np.nan
    return df


def make_binary(
    df: pd.DataFrame,
    cols: list[str],
    yes_value: int = 1,
    inplace: bool = False,
) -> pd.DataFrame:
    """Convert MEPS 1=Yes/2=No variables to 0/1 dummies (1=Yes)."""
    if not inplace:
        df = df.copy()
    for c in cols:
        if c in df.columns:
            df[c] = (df[c] == yes_value).astype("Int8")
    return df


# ---------------------------------------------------------------------------
# Feature-engineering helpers
# ---------------------------------------------------------------------------

DEMO_VARS = {
    "AGE22X": "age",
    "SEX": "female",
    "RACETHX": "race",
    "MARRY22X": "married",
    "EDUCYR": "educ_years",
    "REGION22": "region",
    "POVCAT22": "poverty_cat",
}

CHRONIC_VARS = [
    "DIABDX_M18", "HIBPDX", "CHDDX", "ANGIDX", "MIDX",
    "OHRTDX", "STRKDX", "EMPHDX", "ASTHDX", "CANCERDX", "ARTHDX",
]

HEALTH_VARS = ["RTHLTH53", "MNHLTH53"]
INSURANCE_VARS = ["INSCOV22"]

UTIL_VARS = {
    "OBTOTV22": "n_office_visits",
    "OPTOTV22": "n_outpatient",
    "ERTOT22": "n_er_visits",
    "IPDIS22": "n_inpatient",
    "RXTOT22": "n_prescriptions",
}

TARGET = "TOTEXP22"
SURVEY_VARS = ["PERWT22F", "VARSTR", "VARPSU"]


def build_analytic_sample(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build the clean analytic sample from raw MEPS data.
    """
    mask = (df["AGE22X"] >= 18) & (df["PERWT22F"] > 0)
    d = df.loc[mask].copy()

    keep_cols = (
        list(DEMO_VARS.keys())
        + CHRONIC_VARS
        + HEALTH_VARS
        + INSURANCE_VARS
        + list(UTIL_VARS.keys())
        + [TARGET]
        + SURVEY_VARS
        + ["DUPERSID"]
    )
    d = d[[c for c in keep_cols if c in d.columns]].copy()

    numeric_cols = [c for c in d.columns if c not in ["DUPERSID"]]
    d = recode_negative_to_nan(d, numeric_cols)

    d["female"] = (d["SEX"] == 2).astype("Int8")
    d.drop(columns=["SEX"], inplace=True)

    d["married"] = (d["MARRY22X"] == 1).astype("Int8")
    d.drop(columns=["MARRY22X"], inplace=True)

    for c in CHRONIC_VARS:
        if c in d.columns:
            d[c] = d[c].map({1: 1, 2: 0}).astype("Int8")

    d["n_chronic"] = d[CHRONIC_VARS].sum(axis=1)
    d["log_totexp"] = np.log1p(d[TARGET])
    d["has_expense"] = (d[TARGET] > 0).astype(int)

    rename_map = {**DEMO_VARS, **UTIL_VARS, TARGET: "totexp"}
    rename_map.pop("SEX", None)
    rename_map.pop("MARRY22X", None)
    d.rename(columns=rename_map, inplace=True, errors="ignore")

    d = d.reset_index(drop=True)
    return d


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def gini_coefficient(y_true, y_pred):
    n = len(y_true)
    idx = np.argsort(y_pred)
    y_sorted = np.array(y_true)[idx]
    gini = (2 * np.sum((np.arange(1, n + 1) * y_sorted))) / (n * np.sum(y_sorted)) - (n + 1) / n
    return gini


def normalised_gini(y_true, y_pred):
    return gini_coefficient(y_true, y_pred) / gini_coefficient(y_true, y_true)
