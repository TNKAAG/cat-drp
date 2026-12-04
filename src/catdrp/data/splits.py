"""Train/validation/test splits and leakage checks.

Two schemes:
  * ``csa_official``: the benchmark's own split files (comparable with Partin et al.).
    The audit script reports whether these are pair-level ("mixed") or cell-blind.
  * ``cell_blind``: k folds over cell lines (thesis protocol, Section 3.9.1). Test
    cell lines never appear in training; optional stratification by tissue.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .csa import canon_study, read_split, split_path


def csa_official(response: pd.DataFrame, splits_dir, study: str, split: int):
    return tuple(read_split(response, split_path(splits_dir, study, split, stage))
                 for stage in ("train", "val", "test"))


def study_all(response: pd.DataFrame, splits_dir, study: str) -> pd.DataFrame:
    try:
        return read_split(response, split_path(splits_dir, study, None, None))
    except FileNotFoundError:
        return response[response["study"] == canon_study(study)].copy()


def _assign_folds(cells: np.ndarray, n_folds: int, rng, strata: pd.Series | None) -> dict[str, int]:
    fold = {}
    if strata is None:
        perm = rng.permutation(cells)
        return {c: i % n_folds for i, c in enumerate(perm)}
    groups = pd.Series(cells, index=cells).map(strata).fillna("unknown")
    offset = 0
    for _, members in groups.groupby(groups):
        perm = rng.permutation(members.index.to_numpy())
        for i, c in enumerate(perm):
            fold[c] = (i + offset) % n_folds
        offset += len(perm)  # rotate so small strata do not all land in fold 0
    return fold


def cell_blind_folds(pairs: pd.DataFrame, n_folds: int = 5, val_frac: float = 0.1, seed: int = 0,
                     strata: pd.Series | None = None):
    """Yield (fold, train, val, test) with disjoint cell lines across the three sets."""
    rng = np.random.default_rng(seed)
    cells = np.array(sorted(pairs["cell"].unique()))
    fold = _assign_folds(cells, n_folds, rng, strata)
    for k in range(n_folds):
        test_cells = {c for c in cells if fold[c] == k}
        rest = np.array([c for c in cells if fold[c] != k])
        rest = rng.permutation(rest)
        n_val = max(1, int(round(val_frac * len(rest))))
        val_cells = set(rest[:n_val])
        tr = pairs[~pairs["cell"].isin(test_cells | val_cells)]
        va = pairs[pairs["cell"].isin(val_cells)]
        te = pairs[pairs["cell"].isin(test_cells)]
        yield k, tr.copy(), va.copy(), te.copy()


def label_budget(train: pd.DataFrame, frac: float, seed: int = 0, strata: pd.Series | None = None) -> pd.DataFrame:
    """Keep all responses of a random ``frac`` of training cell lines. Subsets are
    nested across budgets for a fixed seed (same ordering of cells)."""
    rng = np.random.default_rng(seed)
    cells = np.array(sorted(train["cell"].unique()))
    order = rng.permutation(cells)
    if strata is not None:  # interleave strata so every budget is roughly tissue-balanced
        s = pd.Series(order).map(strata).fillna("unknown")
        rank = s.groupby(s).cumcount() / s.map(s.value_counts())
        order = order[np.argsort(rank.to_numpy(), kind="stable")]
    n = max(1, int(round(frac * len(cells))))
    return train[train["cell"].isin(set(order[:n]))].copy()


def remove_cells(pairs: pd.DataFrame, cells) -> pd.DataFrame:
    return pairs[~pairs["cell"].isin(set(cells))].copy()


class LeakageError(AssertionError):
    pass


def check_cell_blind(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame, fit_cells=None):
    tr, va, te = set(train["cell"]), set(val["cell"]), set(test["cell"])
    if tr & te or tr & va or va & te:
        raise LeakageError(f"cell overlap: train/test={len(tr & te)} train/val={len(tr & va)} val/test={len(va & te)}")
    if fit_cells is not None and set(fit_cells) & (te | va):
        raise LeakageError("feature preprocessing was fitted on validation or test cell lines")


def check_fit_cells(fit_cells, train: pd.DataFrame):
    """Preprocessing must be fitted on training cells only."""
    extra = set(fit_cells) - set(train["cell"])
    if extra:
        raise LeakageError(f"{len(extra)} cells used for feature fitting are not training cells")
