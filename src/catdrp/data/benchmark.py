"""One-stop loading of the CSA benchmark from a config dict."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .csa import read_drug_table, read_omics, read_response, read_smiles
from .features import CellFeaturizer, FeatureStore, ModalitySpec, fit_drug_table

log = logging.getLogger(__name__)

DEFAULT_MODALITIES = {
    "ge": {"file": "cancer_gene_expression.tsv", "genes": "l1000"},
    "mut": {"file": "cancer_mutation_count.tsv", "binarize": True, "min_freq": 0.01, "standardize": False},
    "cnv": {"file": "cancer_copy_number.tsv", "genes": "same_as:ge"},
}
DEFAULT_DRUGS = {"ecfp": "drug_ecfp4_nbits512.tsv", "smiles": "drug_SMILES.tsv"}


@dataclass
class Benchmark:
    response: pd.DataFrame
    omics: dict[str, pd.DataFrame]
    specs: list[ModalitySpec]
    drug_tables: dict[str, pd.DataFrame]
    smiles: pd.Series
    splits_dir: Path
    required: list[str]

    def complete_pairs(self, pairs: pd.DataFrame) -> pd.DataFrame:
        """Pairs whose cell has every required modality and whose drug has every drug feature."""
        ok = pairs["y"].notna()
        for m in self.required:
            ok &= pairs["cell"].isin(self.omics[m].index)
        for t in self.drug_tables.values():
            ok &= pairs["drug"].isin(t.index)
        ok &= pairs["drug"].isin(self.smiles.index)
        return pairs[ok].copy()

    def build_store(self, train: pd.DataFrame, all_pairs: list[pd.DataFrame]) -> FeatureStore:
        """Fit transforms on ``train`` cells/drugs, then featurize every cell/drug in ``all_pairs``."""
        feat = CellFeaturizer(self.omics, self.specs).fit(train["cell"].unique())
        cat = pd.concat([p[["cell", "drug"]] for p in all_pairs])
        cells = sorted(cat["cell"].unique())
        drugs = sorted(cat["drug"].unique())
        omics, mask = feat.transform(cells)
        train_drugs = set(train["drug"])
        tables = {k: fit_drug_table(v, drugs, train_drugs, standardize=(k != "ecfp"))
                  for k, v in self.drug_tables.items()}
        return FeatureStore(cells=cells, omics=omics, mask=mask, modalities=feat.order, drugs=drugs,
                            drug_tables=tables, smiles={d: self.smiles.get(d) for d in drugs},
                            fit_cells=feat.fit_cells)


def load_benchmark(cfg: dict) -> Benchmark:
    d = cfg["data"]
    root = Path(d["csa_dir"]).expanduser()
    x_dir, y_dir = root / "x_data", root / "y_data"
    cache = d.get("cache_dir")
    response = read_response(y_dir / d.get("response_file", "response.tsv"), d.get("metric", "auc"))
    if d.get("min_r2fit") is not None and "r2fit" in response.columns:
        response = response[response["r2fit"] >= d["min_r2fit"]]

    mods = cfg.get("modalities") or DEFAULT_MODALITIES
    specs, omics = [], {}
    for name, m in mods.items():
        m = dict(m)
        f = m.pop("file")
        specs.append(ModalitySpec(name=name, file=f, **m))
        omics[name] = read_omics(x_dir / f, cache)
        log.info("loaded %-8s %s", name, omics[name].shape)

    drugs = cfg.get("drugs") or DEFAULT_DRUGS
    tables = {k: read_drug_table(x_dir / v) for k, v in drugs.items() if k != "smiles"}
    smiles = read_smiles(x_dir / drugs.get("smiles", "drug_SMILES.tsv"))
    required = d.get("required_modalities", [s.name for s in specs])
    return Benchmark(response, omics, specs, tables, smiles, root / "splits", required)
