"""Benchmark audit (Chapter 3, Sections 3.3.1 and 3.3.5).

Reports, for the CSA data on disk:
  * pairs / cells / drugs per study, before and after requiring complete core omics
  * omics coverage among cell lines with responses (incl. methylation, RPPA, miRNA)
  * GDSCv2 vs CTRPv2 overlap: shared drugs (by ID and by canonical SMILES), shared
    cells, shared pairs, and the concordance of AUC on shared pairs
  * whether the official CSA splits are cell-blind or pair-level ("mixed")

    python scripts/audit_csa.py --csa_dir data/csa_data --out results/audit
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from catdrp.data.csa import read_omics, read_response, read_smiles, read_split, split_path

OMICS = {"ge": "cancer_gene_expression.tsv", "mut": "cancer_mutation_count.tsv", "cnv": "cancer_copy_number.tsv",
         "cnv_disc": "cancer_discretized_copy_number.tsv", "meth": "cancer_DNA_methylation.tsv",
         "rppa": "cancer_RPPA.tsv", "mirna": "cancer_miRNA_expression.tsv"}


def canonical(smi):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    return Chem.MolToSmiles(m) if m is not None else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csa_dir", default="data/csa_data")
    ap.add_argument("--cache_dir", default="cache")
    ap.add_argument("--out", default="results/audit")
    ap.add_argument("--source", default="GDSCv2")
    ap.add_argument("--target", default="CTRPv2")
    ap.add_argument("--core", nargs="*", default=["ge", "mut", "cnv"])
    a = ap.parse_args()
    root, out = Path(a.csa_dir), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lines = ["# CSA benchmark audit", ""]

    resp = read_response(root / "y_data" / "response.tsv")
    lines += [f"response.tsv: {len(resp):,} rows; columns: {', '.join(resp.columns[:16])}", ""]
    omics = {}
    for k, f in OMICS.items():
        p = root / "x_data" / f
        if p.exists():
            omics[k] = read_omics(p, a.cache_dir)
    smiles = read_smiles(root / "x_data" / "drug_SMILES.tsv")

    # ---- per study counts
    core_ok = resp["y"].notna()
    for k in a.core:
        core_ok &= resp["cell"].isin(omics[k].index)
    rows = []
    for st, g in resp.groupby("study"):
        gc = g[core_ok.loc[g.index]]
        row = {"study": st, "pairs": len(g), "cells": g["cell"].nunique(), "drugs": g["drug"].nunique(),
               "pairs_core": len(gc), "cells_core": gc["cell"].nunique(), "drugs_core": gc["drug"].nunique()}
        cells = g["cell"].unique()
        for k, df in omics.items():
            row[f"cov_{k}"] = round(float(np.isin(cells, df.index).mean()), 3)
        rows.append(row)
    counts = pd.DataFrame(rows)
    counts.to_csv(out / "study_counts.csv", index=False)
    lines += ["## Studies (core = " + "+".join(a.core) + "; cov_* = share of response cells with that modality)",
              "", counts.to_markdown(index=False), ""]
    lines += ["## Omics matrices", ""] + [f"- {k}: {df.shape[0]} cells x {df.shape[1]} features" for k, df in omics.items()] + [""]

    # ---- source/target overlap
    S, T = resp[resp["study"] == a.source], resp[resp["study"] == a.target]
    S, T = S[core_ok.loc[S.index]], T[core_ok.loc[T.index]]
    shared_ids = set(S["drug"]) & set(T["drug"])
    can = smiles.map(canonical)
    s_can, t_can = set(can.reindex(S["drug"].unique()).dropna()), set(can.reindex(T["drug"].unique()).dropna())
    shared_cells = set(S["cell"]) & set(T["cell"])
    sm = S.groupby(["cell", "drug"])["y"].mean()
    tm = T.groupby(["cell", "drug"])["y"].mean()
    pairs = pd.concat([sm.rename("y_s"), tm.rename("y_t")], axis=1, join="inner").reset_index()
    lines += [f"## {a.source} vs {a.target} (core omics)", "",
              f"- shared drugs by improve_chem_id: {len(shared_ids)}",
              f"- shared drugs by canonical SMILES: {len(s_can & t_can)}"
              + ("  <- differs from ID match: check drug harmonisation" if len(s_can & t_can) != len(shared_ids) else ""),
              f"- shared cell lines: {len(shared_cells)}",
              f"- shared (cell, drug) pairs: {len(pairs):,}"]
    if len(pairs) > 2:
        per = []
        for d, g in pairs.groupby("drug"):
            if len(g) >= 10:
                per.append({"drug": d, "n": len(g), "spearman": stats.spearmanr(g.y_s, g.y_t)[0],
                            "pearson": stats.pearsonr(g.y_s, g.y_t)[0], "mean_diff": float((g.y_s - g.y_t).mean()),
                            "mad": float((g.y_s - g.y_t).abs().mean())})
        per = pd.DataFrame(per)
        per.to_csv(out / f"shared_drug_agreement_{a.source}_{a.target}.csv", index=False)
        lines += [f"- pooled Spearman of AUC on shared pairs: {stats.spearmanr(pairs.y_s, pairs.y_t)[0]:.3f}",
                  f"- drugs with >= 10 shared cells: {len(per)}"]
        if len(per):
            lines += [f"- per-drug Spearman: median {per.spearman.median():.3f}, "
                      f"IQR {per.spearman.quantile(.25):.3f} to {per.spearman.quantile(.75):.3f}"]
    lines.append("")

    # ---- are the official splits cell-blind?
    lines += ["## Official CSA split 0: cell overlap between train and test", ""]
    for st in sorted(resp["study"].unique()):
        try:
            tr = read_split(resp, split_path(root / "splits", st, 0, "train"))
            te = read_split(resp, split_path(root / "splits", st, 0, "test"))
        except FileNotFoundError:
            continue
        ov = len(set(te["cell"]) & set(tr["cell"])) / max(te["cell"].nunique(), 1)
        dv = len(set(te["drug"]) & set(tr["drug"])) / max(te["drug"].nunique(), 1)
        n_splits = len(list((root / "splits").glob(f"{st}_split_*_train.txt")))
        lines.append(f"- {st}: {n_splits} splits; {ov:.0%} of test cells and {dv:.0%} of test drugs appear in train"
                     + (" -> pair-level (mixed) split" if ov > 0.5 else " -> cell-blind"))
    (out / "audit.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
