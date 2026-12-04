"""Run baseline experiments on the CSA benchmark.

Protocol (Partin et al., 2026, extended): train on a source study's training split,
early-stop on its validation split, evaluate on its test split ("within-study") and
zero-shot on every target study's full data ("cross-study").

    python -m catdrp.experiments.run --config configs/csa_within_cross.yaml
    python -m catdrp.experiments.run --config configs/csa_within_cross.yaml \
        --models naive_mean_effects lgbm --set experiment.source=CTRPv2 experiment.split.ids=[0,1]
"""
from __future__ import annotations

import argparse
import ast
import logging
import time
from pathlib import Path

import pandas as pd
import yaml

from ..data.benchmark import load_benchmark
from ..data.csa import canon_study
from ..data.splits import cell_blind_folds, check_cell_blind, check_fit_cells, csa_official, study_all
from ..eval.metrics import per_drug, summarize
from ..models import REGISTRY, make_model
from ..models.torch_base import TorchDRP

log = logging.getLogger("catdrp")


# ----------------------------------------------------------------------------- config
def _set(cfg: dict, dotted: str, value: str):
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    try:
        node[keys[-1]] = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        if value.startswith("[") and value.endswith("]"):  # bare list such as [CTRPv2,GDSCv1]
            node[keys[-1]] = [ast.literal_eval(v) if v.strip().lstrip("-").isdigit() else v.strip()
                              for v in value[1:-1].split(",") if v.strip()]
        else:
            node[keys[-1]] = value


def load_config(path, overrides=()) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for o in overrides:
        k, v = o.split("=", 1)
        _set(cfg, k, v)
    return cfg


# ----------------------------------------------------------------------------- splits
def iter_splits(bench, complete: pd.DataFrame, exp: dict):
    source = canon_study(exp["source"])
    sp = exp.get("split", {"scheme": "csa_official", "ids": [0]})
    if sp["scheme"] == "csa_official":
        keep = set(complete["row_idx"])
        for k in sp.get("ids", [0]):
            parts = csa_official(bench.response, bench.splits_dir, source, k)
            parts = [p[p["row_idx"].isin(keep)] for p in parts]
            yield f"csa{k}", parts
    elif sp["scheme"] == "cell_blind":
        src = complete[complete["study"] == source]
        strata = None
        if sp.get("strata_file"):
            s = pd.read_csv(sp["strata_file"], sep=None, engine="python")
            strata = s.set_index(s.columns[0])[sp.get("strata_col", s.columns[1])]
        folds = sp.get("ids")
        for k, tr, va, te in cell_blind_folds(src, sp.get("n_folds", 5), sp.get("val_frac", 0.1),
                                              sp.get("seed", 0), strata):
            if folds is None or k in folds:
                yield f"cb{k}", (tr, va, te)
    else:
        raise ValueError(f"unknown split scheme {sp['scheme']}")


def _strata(df: pd.DataFrame, train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    cin = df["cell"].isin(set(train["cell"]))
    din = df["drug"].isin(set(train["drug"]))
    return {"all": df, "new_cells": df[~cin], "new_drugs": df[~din],
            "new_cells_seen_drugs": df[~cin & din],      # fair cross-study test for drugs the model knows
            "new_cells_and_drugs": df[~cin & ~din], "seen_cells_and_drugs": df[cin & din]}


# ----------------------------------------------------------------------------- main
def run(cfg: dict, models: list[str] | None = None) -> pd.DataFrame:
    exp = cfg["experiment"]
    out_dir = Path(cfg.get("output_dir", "results")) / exp.get("name", "run")
    (out_dir / "predictions").mkdir(parents=True, exist_ok=True)
    (out_dir / "config_used.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    models = models or cfg.get("models") or list(REGISTRY)
    min_cells = cfg.get("eval", {}).get("min_cells_per_drug", 10)
    min_stratum = cfg.get("eval", {}).get("min_pairs_per_stratum", 50)

    bench = load_benchmark(cfg)
    complete = bench.complete_pairs(bench.response)
    log.info("pairs with complete required features: %d of %d", len(complete), len(bench.response))
    targets = [canon_study(t) for t in exp.get("targets", [])]

    results, drug_rows = [], []
    for split_name, (tr, va, te) in iter_splits(bench, complete, exp):
        if exp.get("debug_max_pairs"):
            n = exp["debug_max_pairs"]
            tr, va, te = (p.sample(min(len(p), n), random_state=0) for p in (tr, va, te))
        eval_sets = {f"{canon_study(exp['source'])}:test": te}
        for t in targets:
            tp = study_all(bench.response, bench.splits_dir, t)
            tp = tp[tp["row_idx"].isin(set(complete["row_idx"]))]
            if exp.get("debug_max_pairs"):
                tp = tp.sample(min(len(tp), exp["debug_max_pairs"]), random_state=0)
            eval_sets[f"{t}:all"] = tp
        sdir = out_dir / "split_ids"
        sdir.mkdir(exist_ok=True)
        for part, df_ in (("train", tr), ("val", va), ("test", te)):
            pd.Series(sorted(df_["cell"].unique())).to_csv(sdir / f"{split_name}_{part}_cells.txt", index=False, header=False)
        store = bench.build_store(tr, [tr, va, *eval_sets.values()])
        check_fit_cells(store.fit_cells, tr)
        if exp.get("split", {}).get("scheme") == "cell_blind":
            check_cell_blind(tr, va, te, store.fit_cells)
        log.info("[%s] train %d | val %d | %s", split_name, len(tr), len(va),
                 " | ".join(f"{k} {len(v)}" for k, v in eval_sets.items()))

        for name in models:
            cls, _ = REGISTRY[name]
            params = {}
            if issubclass(cls, TorchDRP):
                params.update(cfg.get("train", {}))
            params.update((cfg.get("model_params") or {}).get(name, {}))
            model = make_model(name, **params)
            t0 = time.time()
            model.fit(store, tr, va)
            fit_sec = time.time() - t0
            if hasattr(model, "history"):
                pd.DataFrame(model.history).to_csv(out_dir / f"history_{name}_{split_name}.csv", index=False)
            for set_name, df in eval_sets.items():
                pred = model.predict(store, df)
                pdf = df[["cell", "drug", "study", "y"]].assign(pred=pred)
                pdf.to_parquet(out_dir / "predictions" / f"{name}_{split_name}_{set_name.replace(':', '_')}.parquet")
                for stratum, sdf in _strata(pdf, tr).items():
                    if len(sdf) < (1 if stratum == "all" else min_stratum):
                        continue
                    row = {"model": name, "split": split_name, "eval_set": set_name, "stratum": stratum,
                           "fit_sec": round(fit_sec, 1), **summarize(sdf, min_cells)}
                    results.append(row)
                pdg = per_drug(pdf, min_cells).assign(model=name, split=split_name, eval_set=set_name)
                drug_rows.append(pdg)
                r = next(x for x in reversed(results) if x["eval_set"] == set_name and x["stratum"] == "all")
                log.info("%-18s %-6s %-14s per-drug rho %.3f | pooled R2 %.3f | RMSE %.4f",
                         name, split_name, set_name, r["per_drug_spearman"], r["pooled_r2"], r["pooled_rmse"])
            pd.DataFrame(results).to_csv(out_dir / "results.csv", index=False)
            pd.concat(drug_rows).to_csv(out_dir / "per_drug.csv", index=False)
    res = pd.DataFrame(results)
    if len(res):
        summary = (res[res["stratum"] == "all"]
                   .groupby(["model", "eval_set"])[["per_drug_spearman", "pooled_r2", "pooled_rmse", "fit_sec"]]
                   .agg(["mean", "std"]).round(4))
        summary.to_csv(out_dir / "summary.csv")
        log.info("\n%s", summary.to_string())
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--models", nargs="*", help=f"subset of {sorted(REGISTRY)}")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. experiment.source=CTRPv2")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S")
    run(load_config(a.config, a.set), a.models)


if __name__ == "__main__":
    main()
