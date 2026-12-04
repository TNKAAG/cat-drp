"""Tiny synthetic dataset in the CSA file layout, for tests and smoke runs.

Responses carry real signal (a cell-drug interaction through shared latent factors)
plus a per-study offset and noise, so models should beat the naive baselines.
Gene-level files use the v1 multi-row header layout with the symbol row in different
positions, to exercise the header detection.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .genes import load_l1000

SMILES = [
    "CC(=O)OC1=CC=CC=C1C(=O)O", "CN1C=NC2=C1C(=O)N(C(=O)N2C)C",
    "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    "COC1=C(C=C2C(=C1)N=CN=C2NC3=CC(=C(C=C3)F)Cl)OCCCN4CCOCC4",
    "C1=CC(=CC=C1C(=O)O)N", "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O", "C1CCC(CC1)NC(=O)N",
    "CN(C)C(=N)N=C(N)N", "C1=CC=C2C(=C1)C=CC=N2", "CC12CCC3C(C1CCC2O)CCC4=CC(=O)CCC34C",
    "O=C(O)CCC(=O)O", "C1=CN=CC=C1C(=O)NN", "CC(=O)NC1=CC=C(C=C1)O", "C(C(=O)O)N",
    "CS(=O)(=O)NC1=CC=C(C=C1)[N+](=O)[O-]", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
]
STUDIES = ["CCLE", "CTRPv2", "gCSI", "GDSCv1", "GDSCv2"]


def _write_multiheader(path: Path, df: pd.DataFrame, symbol_row: int, n_rows: int = 3):
    lines = []
    for r in range(n_rows):
        if r == symbol_row:
            names = list(df.columns)
        else:
            names = [f"{'ENSG' if r == 2 else ''}{1000 + i}" for i in range(df.shape[1])]
        lines.append("\t".join([""] + names))
    body = df.round(4).astype(str)
    for idx, row in body.iterrows():
        lines.append("\t".join([idx, *row.tolist()]))
    path.write_text("\n".join(lines) + "\n")


def make_synthetic_csa(root: str | Path, n_cells: int = 80, n_splits: int = 2, seed: int = 0) -> Path:
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    rng = np.random.default_rng(seed)
    root = Path(root)
    for sub in ("x_data", "y_data", "splits"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    cells = [f"ACH-{i:06d}" for i in range(1, n_cells + 1)]
    genes = list(load_l1000()[:300]) + [f"FAKE{i}" for i in range(100)]
    k = 4
    U = rng.normal(size=(n_cells, k))  # cell latent factors
    W = rng.normal(size=(k, len(genes)))
    ge = pd.DataFrame(U @ W + rng.normal(scale=0.5, size=(n_cells, len(genes))), index=cells, columns=genes)
    mut = pd.DataFrame(rng.poisson(0.05 + 0.3 * (U[:, [0]] > 1), size=(n_cells, len(genes))), index=cells, columns=genes)
    cnv = pd.DataFrame(U[:, [1]] * 0.3 + rng.normal(scale=0.3, size=(n_cells, len(genes))), index=cells, columns=genes)
    cnv = cnv.drop(cells[-3:])  # three cells without copy number -> dropped by complete-case filter
    cnv_disc = np.sign(cnv.round()).clip(-2, 2)
    meth = pd.DataFrame(rng.uniform(size=(n_cells, 50)), index=cells, columns=[f"cg{i}" for i in range(50)])
    meth = meth.iloc[: int(0.7 * n_cells)]  # partial coverage (natural missingness)

    x = root / "x_data"
    _write_multiheader(x / "cancer_gene_expression.tsv", ge, symbol_row=2)
    _write_multiheader(x / "cancer_mutation_count.tsv", mut, symbol_row=1)
    _write_multiheader(x / "cancer_copy_number.tsv", cnv, symbol_row=1)
    _write_multiheader(x / "cancer_discretized_copy_number.tsv", cnv_disc, symbol_row=1)
    meth.rename_axis("improve_sample_id").round(4).to_csv(x / "cancer_DNA_methylation.tsv", sep="\t")

    drugs = [f"Drug_{i}" for i in range(len(SMILES))]
    pd.DataFrame({"improve_chem_id": drugs, "canSMILES": SMILES}).to_csv(x / "drug_SMILES.tsv", sep="\t", index=False)
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=512)
    fps = [gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).astype(np.int8) for s in SMILES]
    ecfp = pd.DataFrame(np.vstack(fps), columns=[f"ecfp4.{i}" for i in range(512)])
    ecfp.insert(0, "improve_chem_id", drugs)
    ecfp.to_csv(x / "drug_ecfp4_nbits512.tsv", sep="\t", index=False)
    mord = pd.DataFrame(rng.normal(size=(len(drugs), 20)), columns=[f"md{i}" for i in range(20)])
    mord.insert(0, "improve_chem_id", drugs)
    mord.to_csv(x / "drug_mordred.tsv", sep="\t", index=False)

    V = rng.normal(size=(len(drugs), k))  # drug latent factors
    base = rng.normal(scale=0.8, size=len(drugs))
    rows = []
    for j, st in enumerate(STUDIES):
        sc = rng.choice(n_cells, size=int(0.7 * n_cells), replace=False)
        sd = rng.choice(len(drugs), size=10 if st in ("CCLE", "gCSI") else len(drugs), replace=False)
        offset = rng.normal(scale=0.2)
        for c in sc:
            for d in sd:
                logit = base[d] + 0.7 * U[c] @ V[d] / np.sqrt(k) + offset + rng.normal(scale=0.3)
                rows.append({"source": st, "improve_chem_id": drugs[d], "improve_sample_id": cells[c],
                             "auc": 1 / (1 + np.exp(-logit)), "ic50": rng.normal(), "r2fit": 0.9})
    resp = pd.DataFrame(rows)
    resp.to_csv(root / "y_data" / "response.tsv", sep="\t", index=False)

    for st in STUDIES:
        idx = np.flatnonzero(resp["source"].to_numpy() == st)
        np.savetxt(root / "splits" / f"{st}_all.txt", idx, fmt="%d")
        for s in range(n_splits):
            perm = rng.permutation(idx)
            n_tr, n_va = int(0.8 * len(perm)), int(0.1 * len(perm))
            for stage, ids in (("train", perm[:n_tr]), ("val", perm[n_tr:n_tr + n_va]), ("test", perm[n_tr + n_va:])):
                np.savetxt(root / "splits" / f"{st}_split_{s}_{stage}.txt", np.sort(ids), fmt="%d")
    return root
