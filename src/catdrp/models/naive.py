"""Naive baselines (Bernett et al., 2026, DrEval). Hard to beat on pooled metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .base import DRPModel


def _wmean(df: pd.DataFrame, key: str, w) -> pd.Series:
    if w is None:
        return df.groupby(key)["y"].mean()
    t = df.assign(_w=w, _wy=df["y"] * w)
    g = t.groupby(key)[["_w", "_wy"]].sum()
    return g["_wy"] / g["_w"]


class NaiveDrugMean(DRPModel):
    """B1: each drug's mean response over training cells (global mean for unseen drugs).
    Its per-drug Spearman is undefined/zero by construction."""
    name = "naive_drug_mean"

    def fit(self, store, train, val, sample_weight=None):
        self.mu = float(np.average(train["y"], weights=sample_weight))
        self.drug = _wmean(train, "drug", sample_weight)
        return self

    def predict(self, store, pairs):
        return pairs["drug"].map(self.drug).fillna(self.mu).to_numpy(np.float64)


class NaiveCellMean(NaiveDrugMean):
    name = "naive_cell_mean"

    def fit(self, store, train, val, sample_weight=None):
        self.mu = float(np.average(train["y"], weights=sample_weight))
        self.cell = _wmean(train, "cell", sample_weight)
        return self

    def predict(self, store, pairs):
        return pairs["cell"].map(self.cell).fillna(self.mu).to_numpy(np.float64)


class NaiveMeanEffects(DRPModel):
    """mu + drug effect + cell effect. For unseen cells (cell-blind test) the cell
    effect is 0, so it reduces to the drug mean."""
    name = "naive_mean_effects"

    def fit(self, store, train, val, sample_weight=None):
        self.mu = float(np.average(train["y"], weights=sample_weight))
        self.d_eff = _wmean(train, "drug", sample_weight) - self.mu
        self.c_eff = _wmean(train, "cell", sample_weight) - self.mu
        return self

    def predict(self, store, pairs):
        return (self.mu + pairs["drug"].map(self.d_eff).fillna(0.0)
                + pairs["cell"].map(self.c_eff).fillna(0.0)).to_numpy(np.float64)
