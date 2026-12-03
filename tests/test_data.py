import numpy as np
import pandas as pd
import pytest

from catdrp.data.benchmark import load_benchmark
from catdrp.data.csa import canon_study, read_omics, read_response, read_split, split_path
from catdrp.data.genes import load_l1000
from catdrp.data.splits import (LeakageError, cell_blind_folds, check_cell_blind, check_fit_cells, label_budget)


def test_l1000_panel():
    g = load_l1000()
    assert len(g) > 900 and "TP53" in g


def test_multirow_header_picks_symbol_row(csa_dir):
    ge = read_omics(csa_dir / "x_data" / "cancer_gene_expression.tsv")   # symbols in header row 2
    cnv = read_omics(csa_dir / "x_data" / "cancer_copy_number.tsv")      # symbols in header row 1
    for df in (ge, cnv):
        assert "TP53" in df.columns or len(set(df.columns) & set(load_l1000())) > 100
        assert df.index[0].startswith("ACH-") and df.dtypes.iloc[0] == np.float32


def test_single_header(csa_dir):
    meth = read_omics(csa_dir / "x_data" / "cancer_DNA_methylation.tsv")
    assert meth.columns[0] == "cg0" and len(meth) < 60


def test_study_names():
    assert canon_study("GDSC2") == "GDSCv2" and canon_study("ctrp") == "CTRPv2" and canon_study("GCSI") == "gCSI"


def test_split_files_are_row_indices(csa_dir):
    resp = read_response(csa_dir / "y_data" / "response.tsv")
    tr = read_split(resp, split_path(csa_dir / "splits", "GDSCv2", 0, "train"))
    ids = np.loadtxt(split_path(csa_dir / "splits", "GDSCv2", 0, "train"), dtype=int)
    assert (tr["row_idx"].to_numpy() == np.sort(ids)).all() and (tr["study"] == "GDSCv2").all()


def test_complete_case_filter(cfg):
    b = load_benchmark(cfg)
    comp = b.complete_pairs(b.response)
    assert comp["cell"].isin(b.omics["cnv"].index).all() and len(comp) < len(b.response)


def test_cell_blind_folds_are_disjoint(cfg):
    b = load_benchmark(cfg)
    src = b.complete_pairs(b.response).query("study == 'GDSCv2'")
    seen_test = set()
    for k, tr, va, te in cell_blind_folds(src, n_folds=5, seed=1):
        check_cell_blind(tr, va, te)
        seen_test |= set(te["cell"])
    assert seen_test == set(src["cell"])  # every cell is a test cell exactly once


def test_features_fitted_on_train_only(cfg):
    b = load_benchmark(cfg)
    src = b.complete_pairs(b.response).query("study == 'GDSCv2'")
    _, tr, va, te = next(cell_blind_folds(src))
    store = b.build_store(tr, [tr, va, te])
    check_fit_cells(store.fit_cells, tr)
    check_cell_blind(tr, va, te, store.fit_cells)
    with pytest.raises(LeakageError):
        check_cell_blind(tr, va, te, store.fit_cells | set(te["cell"]))
    # training cells are standardised with their own statistics -> mean ~ 0
    ci, _ = store.index(tr.drop_duplicates("cell"))
    assert np.abs(store.omics["ge"][ci].mean(0)).max() < 1e-3
    # missing methylation -> zeros and mask 0
    j = store.modalities.index("meth")
    assert (store.mask[:, j] == 0).any() and np.all(store.omics["meth"][store.mask[:, j] == 0] == 0)


def test_label_budget_nested(cfg):
    b = load_benchmark(cfg)
    tr = b.complete_pairs(b.response).query("study == 'CTRPv2'")
    small, big = label_budget(tr, 0.1, seed=3), label_budget(tr, 0.5, seed=3)
    assert set(small["cell"]) <= set(big["cell"])
