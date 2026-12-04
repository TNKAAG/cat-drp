"""Feature construction with train-only fitting.

Every statistic used to transform features (gene selection, means, standard
deviations, imputation values) is computed from the *training* cell lines (and
training drugs) passed to ``fit``. The resulting ``FeatureStore`` remembers which
cells were used, so the runner can assert that no test cell entered preprocessing.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .genes import load_l1000

log = logging.getLogger(__name__)


@dataclass
class ModalitySpec:
    name: str
    file: str
    genes: str = "all"          # "all" | "l1000" | "top_var:<N>" | "same_as:<modality>"
    binarize: bool = False      # x > 0 -> 1 (mutation counts -> mutated / not mutated)
    min_freq: float = 0.0       # for binary data: keep features present in >= this fraction of train cells
    standardize: bool = True
    clip: float | None = 10.0   # clip standardized values


def _select_columns(spec: ModalitySpec, X: pd.DataFrame, chosen: dict[str, list[str]]) -> list[str]:
    cols = list(X.columns)
    g = spec.genes
    if g == "l1000":
        panel = set(load_l1000())
        cols = [c for c in cols if c in panel]
    elif g.startswith("top_var:"):
        n = int(g.split(":")[1])
        cols = X.var(axis=0, skipna=True).sort_values(ascending=False).index[:n].tolist()
    elif g.startswith("same_as:"):
        ref = chosen[g.split(":")[1]]
        cols = [c for c in ref if c in X.columns]
    if spec.binarize or spec.min_freq > 0:
        freq = (X[cols] > 0).mean(axis=0)
        cols = freq[freq >= max(spec.min_freq, 1e-12)].index.tolist()
    # drop features that are constant on the training cells
    sd = X[cols].std(axis=0, skipna=True)
    cols = sd[sd > 0].index.tolist()
    if not cols:
        raise ValueError(f"modality {spec.name}: no features left after selection")
    return cols


class CellFeaturizer:
    def __init__(self, raw: dict[str, pd.DataFrame], specs: list[ModalitySpec]):
        self.raw = raw
        self.specs = {s.name: s for s in specs}
        self.order = [s.name for s in specs]
        self.params: dict[str, dict] = {}
        self.fit_cells: frozenset[str] = frozenset()

    def fit(self, cells) -> "CellFeaturizer":
        cells = pd.Index(sorted(set(map(str, cells))))
        self.fit_cells = frozenset(cells)
        chosen: dict[str, list[str]] = {}
        for name in self.order:  # order matters for "same_as"
            spec, df = self.specs[name], self.raw[name]
            X = df.loc[df.index.intersection(cells)]
            if spec.binarize:
                X = (X > 0).astype(np.float32).where(X.notna())
            cols = _select_columns(spec, X, chosen)
            chosen[name] = cols
            X = X[cols]
            mu = np.array(X.mean(axis=0, skipna=True), dtype=np.float32)
            sd = np.array(X.std(axis=0, skipna=True), dtype=np.float32)
            sd[~np.isfinite(sd) | (sd == 0)] = 1.0
            self.params[name] = {"cols": cols, "mu": mu, "sd": sd, "n_fit": len(X)}
            log.info("modality %-8s %5d features fitted on %d train cells", name, len(cols), len(X))
        return self

    def transform(self, cells) -> tuple[dict[str, np.ndarray], np.ndarray]:
        cells = pd.Index(list(map(str, cells)))
        out, mask = {}, np.zeros((len(cells), len(self.order)), dtype=np.float32)
        for j, name in enumerate(self.order):
            spec, p, df = self.specs[name], self.params[name], self.raw[name]
            present = cells.isin(df.index)
            X = df.reindex(index=cells, columns=p["cols"])
            if spec.binarize:
                X = (X > 0).astype(np.float32).where(X.notna())
            A = np.array(X, dtype=np.float32)
            A = np.where(np.isnan(A), p["mu"][None, :], A)  # impute with train mean
            if spec.standardize:
                A = (A - p["mu"]) / p["sd"]
                if spec.clip:
                    A = np.clip(A, -spec.clip, spec.clip)
            A[~present] = 0.0  # absent modality -> zeros, mask = 0
            out[name] = A.astype(np.float32)
            mask[:, j] = present
        return out, mask


@dataclass
class FeatureStore:
    """Aligned feature arrays for every cell and drug in an experiment."""
    cells: list[str]
    omics: dict[str, np.ndarray]
    mask: np.ndarray
    modalities: list[str]
    drugs: list[str]
    drug_tables: dict[str, np.ndarray] = field(default_factory=dict)  # "ecfp", "mordred"
    smiles: dict[str, str] = field(default_factory=dict)
    fit_cells: frozenset = frozenset()
    _cache: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        self.cell_index = {c: i for i, c in enumerate(self.cells)}
        self.drug_index = {d: i for i, d in enumerate(self.drugs)}

    def index(self, pairs: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        ci = pairs["cell"].map(self.cell_index).to_numpy()
        di = pairs["drug"].map(self.drug_index).to_numpy()
        if np.isnan(ci.astype(float)).any() or np.isnan(di.astype(float)).any():
            raise KeyError("pairs contain cells or drugs absent from the FeatureStore")
        return ci.astype(np.int64), di.astype(np.int64)

    def dims(self) -> dict[str, int]:
        d = {m: a.shape[1] for m, a in self.omics.items()}
        d.update({k: v.shape[1] for k, v in self.drug_tables.items()})
        return d

    # Lazily built drug representations (RDKit needed)
    def drug_graphs(self, max_atoms: int | None = None):
        key = ("graph", max_atoms)
        if key not in self._cache:
            from .drug_repr import build_graphs
            self._cache[key] = build_graphs([self.smiles[d] for d in self.drugs], max_atoms)
        return self._cache[key]

    def smiles_tokens(self, max_len: int = 188):
        key = ("tokens", max_len)
        if key not in self._cache:
            from .drug_repr import tokenize_smiles
            self._cache[key] = tokenize_smiles([self.smiles[d] for d in self.drugs], max_len)
        return self._cache[key]


def fit_drug_table(df: pd.DataFrame, drugs, train_drugs, standardize: bool) -> np.ndarray:
    X = df.reindex(list(drugs))
    if standardize:
        tr = df.loc[df.index.intersection(list(train_drugs))]
        keep = tr.columns[(tr.notna().mean() > 0.5) & (tr.std() > 0)]
        X, tr = X[keep], tr[keep]
        mu, sd = tr.mean(), tr.std().replace(0, 1)
        X = ((X - mu) / sd).clip(-10, 10)
    return X.fillna(0.0).to_numpy(np.float32)
