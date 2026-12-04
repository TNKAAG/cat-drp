"""Readers for the IMPROVE Cross-Study Analysis (CSA) benchmark data.

Expected layout (Partin et al., 2025, Zenodo 10.5281/zenodo.15258883):

    csa_data/
      x_data/   cancer_gene_expression.tsv, cancer_mutation_count.tsv,
                cancer_copy_number.tsv, cancer_discretized_copy_number.tsv,
                cancer_DNA_methylation.tsv, cancer_RPPA.tsv, cancer_miRNA_expression.tsv,
                drug_SMILES.tsv, drug_ecfp4_nbits512.tsv, drug_mordred.tsv
      y_data/   response.tsv
      splits/   <STUDY>_all.txt, <STUDY>_split_<k>_{train,val,test}.txt

Two header layouts exist in the wild:
  * v1 (FTP release): gene-level files carry several header rows (e.g. Entrez ID,
    gene symbol, Ensembl ID) before the first data row, and the row order differs
    between files.
  * v2 (IMPROVE pipeline output): one header row, first column ``improve_sample_id``.
The reader detects the layout and, for multi-row headers, picks the row that looks
most like HGNC gene symbols (largest overlap with the L1000 panel).
"""
from __future__ import annotations

import hashlib
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .genes import load_l1000

log = logging.getLogger(__name__)

CELL_COL = "improve_sample_id"
DRUG_COL = "improve_chem_id"
STUDY_COL = "source"

# Canonical study names as used in the CSA split file names.
_STUDY_CANON = {
    "ccle": "CCLE",
    "ctrp": "CTRPv2", "ctrpv2": "CTRPv2", "ctrp2": "CTRPv2",
    "gcsi": "gCSI",
    "gdsc1": "GDSCv1", "gdscv1": "GDSCv1",
    "gdsc2": "GDSCv2", "gdscv2": "GDSCv2",
}
_DEPMAP_ID = re.compile(r"^ACH-\d+")


def canon_study(name: str) -> str:
    key = str(name).strip().lower().replace("_", "").replace("-", "")
    return _STUDY_CANON.get(key, str(name).strip())


# --------------------------------------------------------------------------- omics
def _header_rows(path: Path, max_lines: int = 8) -> list[list[str]]:
    rows = []
    with open(path, "r") as fh:
        for _ in range(max_lines):
            line = fh.readline()
            if not line:
                break
            rows.append(line.rstrip("\n").split("\t"))
    return rows


def read_omics(path: str | Path, cache_dir: str | Path | None = None) -> pd.DataFrame:
    """Read one omics matrix as a float32 DataFrame (index = improve_sample_id)."""
    path = Path(path)
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        stat = path.stat()
        key = hashlib.md5(f"{path.resolve()}|{stat.st_size}|{stat.st_mtime}".encode()).hexdigest()[:10]
        cached = cache_dir / f"{path.stem}.{key}.parquet"
        if cached.exists():
            return pd.read_parquet(cached)

    if path.suffix == ".parquet":
        df = pd.read_parquet(path)
        if CELL_COL in df.columns:
            df = df.set_index(CELL_COL)
    else:
        head = _header_rows(path)
        n_header = next((i for i, r in enumerate(head) if _DEPMAP_ID.match(r[0] or "")), 1)
        n_header = max(n_header, 1)
        raw = pd.read_csv(path, sep="\t", header=None, dtype=str, low_memory=False)
        header_block, body = raw.iloc[:n_header], raw.iloc[n_header:]
        if n_header == 1:
            names = header_block.iloc[0, 1:].tolist()
        else:
            l1000 = set(load_l1000())
            overlaps = [len(l1000 & set(header_block.iloc[i, 1:].astype(str))) for i in range(n_header)]
            best = int(np.argmax(overlaps))
            if overlaps[best] == 0:  # not a gene-level file: use the last header row
                best = n_header - 1
            names = header_block.iloc[best, 1:].tolist()
            log.info("%s: %d header rows, using row %d as feature names", path.name, n_header, best)
        df = body.iloc[:, 1:].apply(pd.to_numeric, errors="coerce")
        df.columns = [str(c) for c in names]
        df.index = body.iloc[:, 0].astype(str).values
        df.index.name = CELL_COL

    df = df.astype(np.float32)
    df = df.loc[~df.index.duplicated(keep="first"), ~df.columns.duplicated(keep="first")]
    df = df.dropna(how="all")  # a row of NaNs means the modality is absent for that cell
    if cache_dir is not None:
        df.to_parquet(cached)
    return df


# --------------------------------------------------------------------------- drugs
def read_drug_table(path: str | Path) -> pd.DataFrame:
    """Read a drug feature table (ECFP or Mordred) indexed by improve_chem_id."""
    df = pd.read_csv(path, sep="\t", low_memory=False)
    if DRUG_COL not in df.columns:
        df = df.rename(columns={df.columns[0]: DRUG_COL})
    df = df.set_index(DRUG_COL)
    df = df.apply(pd.to_numeric, errors="coerce").astype(np.float32)
    return df.loc[~df.index.duplicated(keep="first")]


def read_smiles(path: str | Path) -> pd.Series:
    df = pd.read_csv(path, sep="\t")
    if DRUG_COL not in df.columns:
        df = df.rename(columns={df.columns[0]: DRUG_COL})
    smi_col = next((c for c in df.columns if c.lower() in ("cansmiles", "smiles", "canonical_smiles")), df.columns[1])
    s = df.drop_duplicates(DRUG_COL).set_index(DRUG_COL)[smi_col].astype(str)
    s.name = "smiles"
    return s


# --------------------------------------------------------------------------- response + splits
def read_response(path: str | Path, metric: str = "auc") -> pd.DataFrame:
    """Read response.tsv. Adds ``row_idx`` (0-based file row, used by split files)
    and a canonical ``study`` column."""
    df = pd.read_csv(path, sep="\t", low_memory=False)
    df["row_idx"] = np.arange(len(df))
    missing = {STUDY_COL, CELL_COL, DRUG_COL, metric} - set(df.columns)
    if missing:
        raise ValueError(f"response file lacks columns {missing}; has {list(df.columns)[:15]}")
    df["study"] = df[STUDY_COL].map(canon_study)
    df = df.rename(columns={CELL_COL: "cell", DRUG_COL: "drug", metric: "y"})
    df["cell"] = df["cell"].astype(str)
    df["drug"] = df["drug"].astype(str)
    return df


def split_path(splits_dir: str | Path, study: str, split: int | None, stage: str | None) -> Path:
    splits_dir = Path(splits_dir)
    study = canon_study(study)
    name = f"{study}_all.txt" if split is None else f"{study}_split_{split}_{stage}.txt"
    p = splits_dir / name
    if p.exists():
        return p
    # tolerate case differences (e.g. GCSI vs gCSI)
    for cand in splits_dir.iterdir():
        if cand.name.lower() == name.lower():
            return cand
    raise FileNotFoundError(f"split file {name} not found in {splits_dir}")


def read_split(response: pd.DataFrame, path: str | Path) -> pd.DataFrame:
    """Return the rows of ``response`` listed in a CSA split file.

    The CSA documentation states that split files hold 0-based row indices of
    response.tsv. If the response table has a ``split_id`` column (newer IMPROVE
    releases), that column is matched instead.
    """
    ids = np.loadtxt(path, dtype=np.int64, ndmin=1)
    key = "split_id" if "split_id" in response.columns else "row_idx"
    out = response[response[key].isin(ids)]
    if len(out) != len(np.unique(ids)):
        log.warning("%s: %d ids, %d matched rows", Path(path).name, len(np.unique(ids)), len(out))
    return out.copy()
