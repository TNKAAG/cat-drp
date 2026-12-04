"""Drug representations needed by graph and sequence models.

* Molecular graphs: the 78-dimensional atom features used by GraphDRP (atom symbol,
  degree, total H count, implicit valence, aromaticity), padded to a fixed number of
  atoms with a dense adjacency matrix. DeepCDR used DeepChem's 75-dim features; this
  repo uses the same 78-dim features for both models for simplicity.
* SMILES tokens: character-level indices for tCNNS (one-hot inside the model).
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

_SYMBOLS = ["C", "N", "O", "S", "F", "Si", "P", "Cl", "Br", "Mg", "Na", "Ca", "Fe", "As", "Al", "I", "B",
            "V", "K", "Tl", "Yb", "Sb", "Sn", "Ag", "Pd", "Co", "Se", "Ti", "Zn", "H", "Li", "Ge", "Cu", "Au",
            "Ni", "Cd", "In", "Mn", "Zr", "Cr", "Pt", "Hg", "Pb", "Unknown"]
ATOM_DIM = len(_SYMBOLS) + 11 + 11 + 11 + 1  # 78


def _onehot(x, allowed):
    if x not in allowed:
        x = allowed[-1]
    return [float(x == a) for a in allowed]


def atom_features(atom) -> list[float]:
    return (_onehot(atom.GetSymbol(), _SYMBOLS)
            + _onehot(atom.GetDegree(), list(range(11)))
            + _onehot(atom.GetTotalNumHs(), list(range(11)))
            + _onehot(atom.GetImplicitValence() if hasattr(atom, "GetImplicitValence") else 0, list(range(11)))
            + [float(atom.GetIsAromatic())])


def build_graphs(smiles: list[str], max_atoms: int | None = None) -> dict[str, np.ndarray]:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in smiles]
    n_atoms = [m.GetNumAtoms() if m is not None else 1 for m in mols]
    N = max_atoms or max(n_atoms)
    if max(n_atoms) > N:
        log.warning("%d drugs exceed max_atoms=%d and are truncated", sum(n > N for n in n_atoms), N)
    X = np.zeros((len(mols), N, ATOM_DIM), np.float32)
    A = np.zeros((len(mols), N, N), np.float32)
    M = np.zeros((len(mols), N), np.float32)
    bad = 0
    for i, m in enumerate(mols):
        if m is None:
            bad += 1
            M[i, 0] = 1.0  # one dummy atom so pooling is defined
            continue
        for a in m.GetAtoms():
            j = a.GetIdx()
            if j < N:
                X[i, j] = atom_features(a)
                M[i, j] = 1.0
        for b in m.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if u < N and v < N:
                A[i, u, v] = A[i, v, u] = 1.0
    if bad:
        log.warning("%d SMILES could not be parsed by RDKit", bad)
    return {"x": X, "adj": A, "mask": M}


def tokenize_smiles(smiles: list[str], max_len: int = 188) -> dict:
    # multi-character tokens first so that Cl/Br are single symbols
    import re
    pat = re.compile(r"(\[[^\]]+\]|Br|Cl|Si|Se|Na|Ca|Li|@@|%\d{2}|.)")
    toks = [pat.findall(s if isinstance(s, str) else "") for s in smiles]
    vocab = ["<pad>"] + sorted({t for ts in toks for t in ts})
    idx = {t: i for i, t in enumerate(vocab)}
    T = np.zeros((len(toks), max_len), np.int64)
    for i, ts in enumerate(toks):
        ids = [idx[t] for t in ts][:max_len]
        T[i, :len(ids)] = ids
    return {"tokens": T, "vocab_size": len(vocab)}
