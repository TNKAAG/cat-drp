from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.features import FeatureStore


class DRPModel:
    """Common interface: every model predicts the response of (cell, drug) pairs.

    ``fit`` receives the training and validation pairs (DataFrames with columns
    cell, drug, y) and the FeatureStore. ``sample_weight`` is accepted by every
    model so concordance-aware weights can be plugged in later without changing
    the interface.
    """
    name = "base"
    default_params: dict = {}

    def __init__(self, **params):
        self.params = {**self.default_params, **params}

    def fit(self, store: FeatureStore, train: pd.DataFrame, val: pd.DataFrame,
            sample_weight: np.ndarray | None = None) -> "DRPModel":
        raise NotImplementedError

    def predict(self, store: FeatureStore, pairs: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self):
        return f"{self.__class__.__name__}({self.params})"


def design_matrix(store: FeatureStore, pairs: pd.DataFrame, cell_modalities, drug_tables) -> np.ndarray:
    """Row-wise concatenation of cell and drug features for tabular models."""
    ci, di = store.index(pairs)
    blocks = [store.omics[m][ci] for m in cell_modalities]
    blocks += [store.drug_tables[t][di] for t in drug_tables]
    return np.hstack(blocks).astype(np.float32, copy=False)
