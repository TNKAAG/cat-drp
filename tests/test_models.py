import numpy as np
import pandas as pd
import pytest
from scipy import stats

from catdrp.data.benchmark import load_benchmark
from catdrp.data.splits import csa_official
from catdrp.eval.metrics import per_drug, summarize
from catdrp.experiments.run import run
from catdrp.models import REGISTRY, make_model
from catdrp.models.torch_base import TorchDRP


@pytest.fixture(scope="module")
def setup(cfg):
    b = load_benchmark(cfg)
    comp = set(b.complete_pairs(b.response)["row_idx"])
    tr, va, te = (p[p["row_idx"].isin(comp)] for p in csa_official(b.response, b.splits_dir, "GDSCv2", 0))
    return b, tr, va, te, b.build_store(tr, [tr, va, te])


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_model_fits_and_predicts(setup, cfg, name):
    b, tr, va, te, store = setup
    cls, _ = REGISTRY[name]
    params = dict(cfg["model_params"].get(name, {}))
    if issubclass(cls, TorchDRP):
        params.update(cfg["train"])
    m = make_model(name, **params).fit(store, tr, va)
    p = m.predict(store, te)
    assert p.shape == (len(te),) and np.isfinite(p).all()


def test_sample_weights_accepted(setup, cfg):
    b, tr, va, te, store = setup
    w = np.random.default_rng(0).uniform(0.5, 1.5, len(tr))
    for name in ("naive_drug_mean", "lgbm", "late_fusion_att"):
        cls, _ = REGISTRY[name]
        params = dict(cfg["model_params"].get(name, {}), **(cfg["train"] if issubclass(cls, TorchDRP) else {}))
        assert np.isfinite(make_model(name, **params).fit(store, tr, va, sample_weight=w).predict(store, te)).all()


def test_attention_weights_respect_mask(setup, cfg):
    b, tr, va, te, store = setup
    m = make_model("late_fusion_att", modalities=["ge", "mut", "cnv", "meth"], **cfg["train"]).fit(store, tr, va)
    a = m.attention(store, te)
    ci, _ = store.index(te)
    j = store.modalities.index("meth")
    assert np.allclose(a.sum(1), 1, atol=1e-4) and np.allclose(a[store.mask[ci, j] == 0, 3], 0)


def test_metrics_match_scipy():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"cell": np.tile(np.arange(20), 3), "drug": np.repeat(["a", "b", "c"], 20),
                       "y": rng.uniform(size=60)})
    df["pred"] = df["y"] + rng.normal(scale=0.1, size=60)
    pdg = per_drug(df, 10)
    for d, g in df.groupby("drug"):
        assert np.isclose(pdg.set_index("drug").loc[d, "spearman"], stats.spearmanr(g.y, g.pred)[0])
    s = summarize(df)
    assert np.isclose(s["per_drug_spearman"], pdg["spearman"].mean()) and s["n_drugs_scored"] == 3


def test_runner_end_to_end(cfg):
    res = run(cfg, ["naive_drug_mean", "xgboost", "late_fusion_att"])
    assert set(res["eval_set"]) == {"GDSCv2:test", "CTRPv2:all"}
    assert (res.query("model == 'naive_drug_mean' and stratum == 'all'")["per_drug_spearman"].fillna(0) == 0).all()
