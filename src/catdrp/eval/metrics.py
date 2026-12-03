"""Evaluation metrics (Chapter 3, Section 3.10).

Primary: mean per-drug Spearman over drugs with >= ``min_cells`` test cell lines.
Pooled metrics are reported for comparability with Partin et al. (2026), but they
are dominated by between-drug differences that even a naive drug-mean model captures.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats


def _safe_corr(fn, a, b):
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(fn(a, b)[0])


def per_drug(df: pd.DataFrame, min_cells: int = 10) -> pd.DataFrame:
    """df has columns drug, y, pred. Returns one row per drug."""
    rows = []
    for d, g in df.groupby("drug"):
        if len(g) < min_cells:
            continue
        y, p = g["y"].to_numpy(), g["pred"].to_numpy()
        rows.append({"drug": d, "n": len(g),
                     "spearman": _safe_corr(stats.spearmanr, y, p),
                     "pearson": _safe_corr(stats.pearsonr, y, p),
                     "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
                     "y_sd": float(np.std(y))})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, min_cells: int = 10) -> dict:
    y, p = df["y"].to_numpy(), df["pred"].to_numpy()
    pd_ = per_drug(df, min_cells)
    ss_res, ss_tot = np.sum((y - p) ** 2), np.sum((y - y.mean()) ** 2)
    out = {
        "n_pairs": int(len(df)), "n_cells": int(df["cell"].nunique()), "n_drugs": int(df["drug"].nunique()),
        "n_drugs_scored": int(len(pd_)),
        # per-drug (primary); a constant prediction gives NaN Spearman, counted as 0 here
        "per_drug_spearman": float(pd_["spearman"].fillna(0).mean()) if len(pd_) else np.nan,
        "per_drug_spearman_median": float(pd_["spearman"].fillna(0).median()) if len(pd_) else np.nan,
        "per_drug_pearson": float(pd_["pearson"].fillna(0).mean()) if len(pd_) else np.nan,
        "per_drug_rmse": float(pd_["rmse"].mean()) if len(pd_) else np.nan,
        # pooled (comparability with the CSA benchmark)
        "pooled_rmse": float(np.sqrt(np.mean((y - p) ** 2))),
        "pooled_r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else np.nan,
        "pooled_pearson": _safe_corr(stats.pearsonr, y, p),
        "pooled_spearman": _safe_corr(stats.spearmanr, y, p),
    }
    return out
