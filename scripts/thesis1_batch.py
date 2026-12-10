"""Thesis 1 preliminary results: priorities 1-5 in one run (10 Dec 2026).

    P1  Audit: GDSCv2 duplicate rows / duplicate drug IDs, GDSCv2-CTRPv2 overlap, drugs per eval set
    P2  Concordance panel on shared GDSCv2-CTRPv2 pairs (no training): per-drug Spearman, Pearson,
        Lin's CCC = Pearson x bias factor (Cb), mean difference, mean absolute difference
    P3  Reporting fixes on the 4 Dec cell-blind run: full strata (incl. seen cells / new drugs),
        shared-drug and common-drug subsets; link of screen agreement to zero-shot per-drug accuracy
    P4  Reverse direction: CTRPv2 as source (cell-blind), zero-shot to GDSCv2
    P5  Label budget: XGBoost target-only on GDSCv2 at 5/10/25/50/100% of training cell lines

Each step is wrapped so a failure is logged and the next step still runs.

    python scripts/thesis1_batch.py                      # everything (about 15-25 min on the RTX 5050)
    python scripts/thesis1_batch.py --steps 1 2          # a subset
    python scripts/thesis1_batch.py --set data.csa_dir=D:/csa_data   # any config override

Outputs in results/thesis1_batch/:
    batch_output.txt   compact summary: paste or attach this
    batch_log.txt      full logs and tracebacks
    p*.csv             tables behind the summary
    figs/*.png         figures
"""
from __future__ import annotations

import argparse
import warnings
import logging
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from catdrp.data.benchmark import load_benchmark
from catdrp.data.csa import canon_study
from catdrp.data.splits import check_cell_blind, check_fit_cells, label_budget, study_all
from catdrp.eval.metrics import per_drug, summarize
from catdrp.experiments.run import iter_splits, load_config
from catdrp.models import make_model

log = logging.getLogger("thesis1_batch")
warnings.filterwarnings("ignore")
SRC, TGT = "GDSCv2", "CTRPv2"
ALL_STUDIES = ["GDSCv2", "CTRPv2", "GDSCv1", "CCLE", "gCSI"]
BUDGETS = [0.05, 0.10, 0.25, 0.50, 1.00]
MIN_CELLS = 10


# ============================================================================ plumbing
class Tee:
    def __init__(self, path: Path):
        self.f = open(path, "w", encoding="utf-8")
        self.out = sys.stdout

    def write(self, s):
        self.out.write(s)
        self.f.write(s)

    def flush(self):
        self.out.flush()
        self.f.flush()


def hdr(title: str):
    print(f"\n=== {title} ===")


def show(df: pd.DataFrame, digits: int = 3, index: bool = False):
    if df is None or len(df) == 0:
        print("(empty)")
        return
    print(df.to_string(index=index, float_format=lambda x: f"{x:.{digits}f}"))


def ms(x) -> str:
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return "nan"
    return f"{x.mean():.3f}+/-{x.std():.3f}" if len(x) > 1 else f"{x.mean():.3f}"


def q(x) -> str:
    x = pd.Series(x).dropna()
    if len(x) == 0:
        return "n=0"
    return (f"median {x.median():.3f} | IQR {x.quantile(.25):.3f} to {x.quantile(.75):.3f} | "
            f"min {x.min():.3f} | max {x.max():.3f}")


def plt_or_none():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        print("  [figures skipped: matplotlib not installed -> pip install matplotlib]")
        return None


class Ctx:
    """Shared state; the benchmark is loaded once, lazily, so a load error fails steps, not the script."""

    def __init__(self, cfg: dict, args):
        self.cfg, self.args = cfg, args
        self.out = Path(args.out)
        self.figs = self.out / "figs"
        self.figs.mkdir(parents=True, exist_ok=True)
        self._bench = self._complete = self._canon = None
        self.p2 = None          # per-drug concordance table (P2), used by P3
        self.common = None      # drugs present in all five screens (P1)
        self.p3_xgb = None      # forward-direction headline numbers (P3), used by P4

    @property
    def bench(self):
        if self._bench is None:
            t0 = time.time()
            self._bench = load_benchmark(self.cfg)
            log.info("benchmark loaded in %.0f s", time.time() - t0)
        return self._bench

    @property
    def complete(self) -> pd.DataFrame:
        if self._complete is None:
            self._complete = self.bench.complete_pairs(self.bench.response)
        return self._complete

    @property
    def canon(self) -> pd.Series:
        """drug ID -> RDKit canonical SMILES (NaN if missing or unparsable)."""
        if self._canon is None:
            from rdkit import Chem, RDLogger
            RDLogger.DisableLog("rdApp.*")

            def c(s):
                m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
                return Chem.MolToSmiles(m) if m is not None else np.nan
            ids = pd.Index(sorted(self.bench.response["drug"].unique()))
            self._canon = pd.Series([c(self.bench.smiles.get(d)) for d in ids], index=ids)
        return self._canon

    def exp(self, source: str, folds=None) -> dict:
        e = dict(self.cfg["experiment"])
        e["source"] = source
        e["split"] = dict(e.get("split", {}))
        e["split"]["scheme"] = "cell_blind"
        if folds is not None:
            e["split"]["ids"] = list(folds)
        return e

    def model_params(self, name: str) -> dict:
        p = dict((self.cfg.get("model_params") or {}).get(name, {}))
        if self.args.quick and name in ("xgboost", "lgbm"):
            p["n_estimators"] = 40
        return p


# ============================================================================ shared helpers
def eval_sets(ctx: Ctx, te: pd.DataFrame, source: str, targets) -> dict:
    """Same construction as catdrp.experiments.run: source test + every target's full complete-case data."""
    keep = set(ctx.complete["row_idx"])
    sets = {f"{source}:test": te}
    for t in targets:
        tp = study_all(ctx.bench.response, ctx.bench.splits_dir, t)
        sets[f"{t}:all"] = tp[tp["row_idx"].isin(keep)]
    return sets


def train_eval(ctx: Ctx, source: str, targets, models, tag: str):
    """Mirror of the runner's loop (same splits, featurization, models). Returns folds and predictions."""
    pdir = ctx.out / tag / "predictions"
    pdir.mkdir(parents=True, exist_ok=True)
    folds, preds, fits = {}, {}, []
    for split, (tr, va, te) in iter_splits(ctx.bench, ctx.complete, ctx.exp(source, ctx.args.folds)):
        sets = eval_sets(ctx, te, source, targets)
        store = ctx.bench.build_store(tr, [tr, va, *sets.values()])
        check_fit_cells(store.fit_cells, tr)
        check_cell_blind(tr, va, te, store.fit_cells)
        folds[split] = tr
        for name in models:
            m = make_model(name, **ctx.model_params(name))
            t0 = time.time()
            m.fit(store, tr, va)
            fits.append({"model": name, "split": split, "fit_sec": time.time() - t0})
            for sname, df in sets.items():
                pdf = df[["cell", "drug", "study", "y"]].assign(pred=m.predict(store, df))
                pdf.to_parquet(pdir / f"{name}_{split}_{sname.replace(':', '_')}.parquet")
                preds[(name, split, sname)] = pdf
        log.info("[%s %s] done: train %d pairs", tag, split, len(tr))
    return folds, preds, pd.DataFrame(fits)


def strata(df: pd.DataFrame, tr: pd.DataFrame, common: set | None, is_test: bool) -> dict:
    cin, din = df["cell"].isin(set(tr["cell"])), df["drug"].isin(set(tr["drug"]))
    out = {"all": df}
    if not is_test:
        out.update({"seen_drugs": df[din],                      # shared-drug subset
                    "new_cells_seen_drugs": df[~cin & din],
                    "seen_cells_seen_drugs": df[cin & din],
                    "seen_cells_new_drugs": df[cin & ~din],     # stratum missing from the 4 Dec report
                    "new_cells_new_drugs": df[~cin & ~din]})
    if common:
        out["common5_drugs"] = df[df["drug"].isin(common)]      # same drugs in every screen
    return out


def score(preds: dict, folds: dict, common: set | None) -> pd.DataFrame:
    rows = []
    for (model, split, sname), pdf in preds.items():
        for st, sdf in strata(pdf, folds[split], common, sname.endswith(":test")).items():
            if len(sdf) == 0:
                rows.append({"model": model, "split": split, "eval_set": sname, "stratum": st, "n_pairs": 0})
                continue
            s = summarize(sdf, MIN_CELLS)
            rows.append({"model": model, "split": split, "eval_set": sname, "stratum": st, **s})
    return pd.DataFrame(rows)


def compact(res: pd.DataFrame, main="xgboost", base="naive_mean_effects") -> pd.DataFrame:
    """One row per eval set x stratum: xgboost vs naive, mean +/- SD over folds."""
    out = []
    order = ["all", "seen_drugs", "new_cells_seen_drugs", "seen_cells_seen_drugs", "seen_cells_new_drugs",
             "new_cells_new_drugs", "common5_drugs"]
    for (es, st), g in res.groupby(["eval_set", "stratum"], sort=False):
        a, b = g[g.model == main], g[g.model == base]
        row = {"eval_set": es.replace(":all", "").replace(":test", " test"), "stratum": st,
               "pairs": int(a["n_pairs"].mean()) if len(a) else 0,
               "drugs_scored": round(a["n_drugs_scored"].mean(), 1) if "n_drugs_scored" in a and len(a) else 0,
               "xgb_rho": ms(a.get("per_drug_spearman")), "naive_rho": ms(b.get("per_drug_spearman"))}
        if len(a) and len(b) and "per_drug_spearman" in a:
            row["gain"] = round(a["per_drug_spearman"].mean() - b["per_drug_spearman"].mean(), 3)
        row["xgb_R2"] = ms(a.get("pooled_r2")) if len(a) else "nan"
        out.append(row)
    df = pd.DataFrame(out)
    df["_o"] = df["stratum"].map({s: i for i, s in enumerate(order)})
    df["_e"] = (~df["eval_set"].str.endswith("test")).astype(int)
    return df.sort_values(["_e", "eval_set", "_o"]).drop(columns=["_o", "_e"])


def per_drug_rho(preds: dict, folds: dict, model: str, sname: str, stratum: str) -> pd.Series:
    """Per-drug Spearman averaged over folds for one model / eval set / stratum."""
    parts = []
    for (m, split, s), pdf in preds.items():
        if m == model and s == sname:
            sdf = strata(pdf, folds[split], None, s.endswith(":test"))[stratum]
            pdg = per_drug(sdf, MIN_CELLS)
            if len(pdg):
                parts.append(pdg.set_index("drug")["spearman"].fillna(0))
    return pd.concat(parts, axis=1).mean(axis=1) if parts else pd.Series(dtype=float)


# ============================================================================ P1 audit
def p1_audit(ctx: Ctx):
    resp, comp, canon = ctx.bench.response, ctx.complete, ctx.canon
    print("response.tsv columns:", ", ".join(c for c in resp.columns if c != "row_idx"))
    print(f"rows {len(resp):,} | complete-case (core omics + drug features) {len(comp):,}")

    rows = []
    studies = [s for s in ALL_STUDIES if s in set(resp["study"])] + sorted(set(resp["study"]) - set(ALL_STUDIES))
    for st in studies:
        g, c = resp[resp.study == st], comp[comp.study == st]
        up = c.groupby(["cell", "drug"]).ngroups
        rows.append({"study": st, "rows": len(g), "cells": g.cell.nunique(), "drug_ids": g.drug.nunique(),
                     "rows_cc": len(c), "cells_cc": c.cell.nunique(), "drug_ids_cc": c.drug.nunique(),
                     "drugs_by_smiles_cc": canon.reindex(c.drug.unique()).dropna().nunique(),
                     "uniq_pairs_cc": up, "dup_rows_cc": len(c) - up,
                     "rows_per_cell": round(len(c) / max(c.cell.nunique(), 1), 1)})
    t = pd.DataFrame(rows)
    t.to_csv(ctx.out / "p1_study_counts.csv", index=False)
    print("\n[P1a] per study (cc = complete case, the modelling set)")
    show(t, 1)

    # ---- GDSCv2: why ~244 rows per cell line?
    g = comp[comp.study == SRC]
    k = g.groupby(["cell", "drug"]).size()
    print(f"\n[P1b] {SRC} duplicates")
    print(f"rows per (cell, drug): " + ", ".join(f"{int(n)}x: {c:,}" for n, c in k.value_counts().sort_index().items()))
    print(f"unique drugs per cell line: mean {g.groupby('cell').drug.nunique().mean():.1f}, "
          f"max {g.groupby('cell').drug.nunique().max()}")
    if (k > 1).any():
        g2 = g.assign(rep=g.groupby(["cell", "drug"]).cumcount())
        dups = g2[g2.set_index(["cell", "drug"]).index.isin(k[k > 1].index)]
        num = [c for c in g.select_dtypes("number").columns if c not in ("row_idx", "rep")]
        varying = {c: float((dups.groupby(["cell", "drug"])[c].nunique() > 1).mean()) for c in num}
        print("share of duplicated pairs whose value differs between rows: "
              + ", ".join(f"{c} {v:.2f}" for c, v in varying.items()))
        w = g2[g2.rep < 2].pivot_table(index=["cell", "drug"], columns="rep", values="y").dropna()
        w = w.reset_index()
        pdr = [stats.spearmanr(x[0], x[1])[0] for _, x in w.groupby("drug") if len(x) >= MIN_CELLS and x[0].std() > 0]
        print(f"replicate agreement (row 1 vs row 2, same ID): pairs {len(w):,}, pooled Spearman "
              f"{stats.spearmanr(w[0], w[1])[0]:.3f}, mean |diff| {np.mean(np.abs(w[0] - w[1])):.4f}, "
              f"per-drug Spearman {q(pdr)} (n drugs {len(pdr)})")
        drug_dup = dups.drug.value_counts()
        print(f"drugs involved in duplicate rows: {drug_dup.size} (top: "
              + ", ".join(f"{d} {n}" for d, n in drug_dup.head(5).items()) + ")")
    else:
        print("no (cell, drug) pair has more than one row -> the extra rows are extra drug IDs")

    ids = pd.Series(sorted(g.drug.unique()))
    smi = canon.reindex(ids).to_numpy()
    dd = pd.DataFrame({"drug": ids, "smi": smi})
    grp = dd.dropna().groupby("smi")["drug"].apply(list)
    multi = grp[grp.map(len) > 1]
    print(f"{SRC} drug IDs {len(ids)} | distinct canonical SMILES {grp.size} | IDs without SMILES "
          f"{dd.smi.isna().sum()} | compounds with >1 ID {len(multi)} (covering {multi.map(len).sum()} IDs)")
    twin = []
    for ids_ in multi:
        a, b = ids_[0], ids_[1]
        x = g[g.drug == a].groupby("cell").y.mean()
        y = g[g.drug == b].groupby("cell").y.mean()
        j = pd.concat([x, y], axis=1, join="inner").dropna()
        if len(j) >= MIN_CELLS and j.iloc[:, 0].std() > 0 and j.iloc[:, 1].std() > 0:
            twin.append({"ids": f"{a}|{b}", "shared_cells": len(j), "spearman": stats.spearmanr(j.iloc[:, 0], j.iloc[:, 1])[0],
                         "mean_diff": float((j.iloc[:, 0] - j.iloc[:, 1]).mean())})
    if twin:
        tw = pd.DataFrame(twin)
        tw.to_csv(ctx.out / "p1_same_compound_twin_ids.csv", index=False)
        print(f"same compound, two IDs, agreement across shared cells: Spearman {q(tw.spearman)}")
        print("  examples: " + "; ".join(f"{r.ids} (n={r.shared_cells}, rho={r.spearman:.2f})" for r in tw.head(6).itertuples()))
    print(f"cells per {SRC} drug ID: {q(g.groupby('drug').cell.nunique())}")

    # ---- GDSCv2 vs CTRPv2 overlap and drugs per eval set
    S, T = comp[comp.study == SRC], comp[comp.study == TGT]
    sid, tid = set(S.drug), set(T.drug)
    ssm, tsm = set(canon.reindex(list(sid)).dropna()), set(canon.reindex(list(tid)).dropna())
    pairs = S.groupby(["cell", "drug"]).size().index.intersection(T.groupby(["cell", "drug"]).size().index)
    print(f"\n[P1c] {SRC} vs {TGT} (complete case)")
    print(f"shared drugs by ID {len(sid & tid)} | by canonical SMILES {len(ssm & tsm)} | shared cells "
          f"{len(set(S.cell) & set(T.cell))} | shared (cell, drug) pairs {len(pairs):,}")

    drugs = {st: set(comp[comp.study == st].drug) for st in studies}
    cells = {st: set(comp[comp.study == st].cell) for st in studies}
    ctx.common = set.intersection(*[drugs[s] for s in ALL_STUDIES if s in drugs])
    rows = [{"study": st, "drugs": len(drugs[st]), f"drugs_shared_{SRC}": len(drugs[st] & drugs[SRC]),
             f"drugs_shared_{TGT}": len(drugs[st] & drugs[TGT]),
             f"cells_shared_{SRC}": len(cells[st] & cells[SRC]), f"cells_shared_{TGT}": len(cells[st] & cells[TGT])}
            for st in studies]
    t = pd.DataFrame(rows)
    t.to_csv(ctx.out / "p1_eval_set_overlap.csv", index=False)
    print("\n[P1d] drugs and cells per eval set, and overlap with each source")
    show(t)
    print(f"drugs present in all five screens: {len(ctx.common)}")


# ============================================================================ P2 concordance panel
def agreement(x: np.ndarray, y: np.ndarray) -> dict:
    """x = source AUC, y = target AUC on shared cells. Population moments, so CCC = Pearson x Cb exactly."""
    mx, my, sx, sy = x.mean(), y.mean(), x.std(), y.std()
    r = float(np.corrcoef(x, y)[0, 1])
    v, u = sx / sy, (mx - my) / np.sqrt(sx * sy)
    cb = 2.0 / (v + 1.0 / v + u ** 2)
    ccc = r * cb
    return {"spearman": float(stats.spearmanr(x, y)[0]), "pearson": r, "ccc": ccc, "cb": cb,
            "mean_diff": mx - my, "mad": float(np.mean(np.abs(x - y))), "sd_ratio": v, "loc_shift_u": u,
            "sd_src": sx, "sd_tgt": sy, "mean_src": mx, "mean_tgt": my,
            "bias_share": (r * (1 - cb)) / (1 - ccc) if ccc < 1 else np.nan}  # share of 1-CCC due to offset/scale


def p2_concordance(ctx: Ctx):
    comp = ctx.complete
    S = comp[comp.study == SRC].groupby(["cell", "drug"]).y.mean().rename("y_s")   # replicates averaged
    T = comp[comp.study == TGT].groupby(["cell", "drug"]).y.mean().rename("y_t")
    J = pd.concat([S, T], axis=1, join="inner").reset_index()
    rows = []
    for d, g in J.groupby("drug"):
        if len(g) >= MIN_CELLS and g.y_s.std() > 0 and g.y_t.std() > 0:
            rows.append({"drug": d, "n": len(g), **agreement(g.y_s.to_numpy(), g.y_t.to_numpy())})
    P = pd.DataFrame(rows)
    P["smiles"] = P["drug"].map(ctx.bench.smiles)
    P.to_csv(ctx.out / "p2_concordance_per_drug.csv", index=False)
    ctx.p2 = P
    pooled = agreement(J.y_s.to_numpy(), J.y_t.to_numpy())
    print(f"shared pairs {len(J):,} | drugs with >= {MIN_CELLS} shared cells: {len(P)} "
          f"(shared cells per drug {q(P.n)})")
    print(f"pooled over all pairs: Spearman {pooled['spearman']:.3f} | Pearson {pooled['pearson']:.3f} | "
          f"CCC {pooled['ccc']:.3f} | Cb {pooled['cb']:.3f} | mean diff {pooled['mean_diff']:+.4f}")
    print(f"\n[P2a] per-drug distributions (diff = {SRC} - {TGT} AUC; Cb = bias factor, 1 = no offset/scale gap)")
    for c in ["spearman", "pearson", "ccc", "cb", "mean_diff", "mad", "sd_ratio", "bias_share"]:
        print(f"  {c:<10} {q(P[c])}")
    print(f"  share of drugs: Spearman < 0.3 {np.mean(P.spearman < .3):.2f} | Spearman >= 0.6 "
          f"{np.mean(P.spearman >= .6):.2f} | Cb < 0.8 {np.mean(P.cb < .8):.2f} | "
          f"mean diff > 0 {np.mean(P.mean_diff > 0):.2f} | CCC < 0.5*Pearson {np.mean(P.ccc < .5 * P.pearson):.2f}")
    print(f"  is low agreement a low-spread artefact? Spearman(per-drug rho, SD of {SRC} AUC) = "
          f"{stats.spearmanr(P.spearman, P.sd_src)[0]:.3f}; Spearman(per-drug rho, n shared cells) = "
          f"{stats.spearmanr(P.spearman, P.n)[0]:.3f}")
    cols = ["drug", "n", "spearman", "pearson", "ccc", "cb", "mean_diff", "sd_src"]
    best, worst = P.nlargest(6, "spearman"), P.nsmallest(6, "spearman")
    print("\n[P2b] best-agreeing drugs")
    show(best[cols])
    print("[P2c] worst-agreeing drugs")
    show(worst[cols])
    print("[P2d] largest offsets (|mean diff|)")
    show(P.reindex(P.mean_diff.abs().sort_values(ascending=False).index).head(6)[cols])
    print("SMILES of the drugs above (to name them):")
    for d in pd.unique(pd.concat([best.drug, worst.drug])):
        print(f"  {d}: {str(ctx.bench.smiles.get(d))[:90]}")

    plt = plt_or_none()
    if plt is None:
        return
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    for a, c, lab in zip(ax, ["spearman", "pearson", "ccc", "cb"],
                         ["Spearman", "Pearson", "Lin's CCC", "Bias factor Cb"]):
        a.hist(P[c].dropna(), bins=30, color="#4C72B0", edgecolor="white")
        a.axvline(P[c].median(), color="k", ls="--", lw=1)
        a.set_title(f"{lab} (median {P[c].median():.2f})", fontsize=10)
        a.set_xlabel(f"per-drug {lab}")
    ax[0].set_ylabel("drugs")
    fig.suptitle(f"{SRC} vs {TGT} agreement on shared cell lines ({len(P)} drugs)", fontsize=11)
    fig.tight_layout()
    fig.savefig(ctx.figs / "p2_concordance_distributions.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.scatter(P.pearson, P.cb, s=12, alpha=.7, c=P.mean_diff, cmap="coolwarm")
    for lvl in (.2, .4, .6, .8):
        xs = np.linspace(max(lvl, 1e-3), 1, 50)
        ax.plot(xs, lvl / xs, color="grey", lw=.6)
        ax.text(1.0, lvl, f"CCC={lvl}", fontsize=7, color="grey", va="bottom", ha="right")
    ax.set_xlabel("Pearson r (precision)")
    ax.set_ylabel("Bias factor Cb (accuracy)")
    ax.set_ylim(0, 1.02)
    ax.set_title("CCC = r x Cb per drug (colour = mean diff)", fontsize=10)
    fig.tight_layout()
    fig.savefig(ctx.figs / "p2_ccc_decomposition.png", dpi=200)
    plt.close(fig)

    med = P.iloc[(P.spearman - P.spearman.median()).abs().argsort()[:1]]
    ex = pd.concat([best.head(1), med, worst.head(1)])
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
    for a, r in zip(ax, ex.itertuples()):
        g = J[J.drug == r.drug]
        a.scatter(g.y_s, g.y_t, s=8, alpha=.6)
        lo, hi = min(g.y_s.min(), g.y_t.min()), max(g.y_s.max(), g.y_t.max())
        a.plot([lo, hi], [lo, hi], "k--", lw=.8)
        a.set_title(f"{r.drug}: rho {r.spearman:.2f}, CCC {r.ccc:.2f}, Cb {r.cb:.2f}", fontsize=9)
        a.set_xlabel(f"{SRC} AUC")
    ax[0].set_ylabel(f"{TGT} AUC")
    fig.tight_layout()
    fig.savefig(ctx.figs / "p2_example_drugs.png", dpi=200)
    plt.close(fig)
    print("figures: figs/p2_concordance_distributions.png, figs/p2_ccc_decomposition.png, figs/p2_example_drugs.png")


# ============================================================================ P3 reporting fixes
def p3_reporting(ctx: Ctx):
    prev = Path(ctx.args.prev_dir)
    exp = ctx.exp(SRC, ctx.args.folds)
    targets = [canon_study(t) for t in ctx.cfg["experiment"].get("targets", [])]
    folds = {s: tr for s, (tr, va, te) in iter_splits(ctx.bench, ctx.complete, exp)}

    sid = prev / "split_ids"
    if sid.exists():
        ok = all(set(pd.read_csv(sid / f"{s}_train_cells.txt", header=None)[0].astype(str)) == set(tr.cell)
                 for s, tr in folds.items() if (sid / f"{s}_train_cells.txt").exists())
        print(f"fold reconstruction matches the 4 Dec split_ids: {'yes' if ok else 'NO -> strata may be off'}")

    preds, models = {}, ["xgboost", "naive_mean_effects"]
    pdir = prev / "predictions"
    for m in models:
        for s in folds:
            for f in sorted(pdir.glob(f"{m}_{s}_*.parquet")) if pdir.exists() else []:
                sname = f.stem[len(f"{m}_{s}_"):]
                sname = sname.replace("_test", ":test").replace("_all", ":all")
                preds[(m, s, sname)] = pd.read_parquet(f)
    have = {(m, s) for (m, s, _) in preds}
    if all((m, s) in have for m in models for s in folds):
        print(f"using saved 4 Dec predictions from {pdir} ({len(preds)} files)")
    else:
        print(f"4 Dec predictions not found in {pdir}: retraining xgboost + naive_mean_effects (same protocol)")
        folds, preds, fits = train_eval(ctx, SRC, targets, models, "p3_rerun")
        print(f"xgboost fit time per fold: {ms(fits[fits.model == 'xgboost'].fit_sec)} s")

    res = score(preds, folds, ctx.common)
    res.to_csv(ctx.out / "p3_strata_by_fold.csv", index=False)
    cov = []
    for (m, s, sname), pdf in preds.items():
        if m == "xgboost" and not sname.endswith(":test"):
            st = strata(pdf, folds[s], None, False)
            cov.append(sum(len(st[k]) for k in ("new_cells_seen_drugs", "seen_cells_seen_drugs",
                                                 "seen_cells_new_drugs", "new_cells_new_drugs")) == len(pdf))
    print(f"four disjoint strata cover every pair: {'yes' if all(cov) else 'NO'}")
    t = compact(res)
    t.to_csv(ctx.out / "p3_strata_summary.csv", index=False)
    print(f"\n[P3a] GDSCv2 -> zero-shot, every stratum (mean+/-SD over folds; per-drug Spearman; "
          f"seen = in the fold's training data; common5 = {len(ctx.common or [])} drugs in all screens)")
    show(t)
    xa = res[(res.model == "xgboost")]
    ctx.p3_xgb = {k: xa[(xa.eval_set == es) & (xa.stratum == st)].per_drug_spearman.mean()
                  for k, es, st in [("in_domain", f"{SRC}:test", "all"), ("zs_all", f"{TGT}:all", "all"),
                                    ("zs_new_cells_seen_drugs", f"{TGT}:all", "new_cells_seen_drugs"),
                                    ("zs_common5", f"{TGT}:all", "common5_drugs")]}

    # ---- does screen agreement predict zero-shot accuracy per drug?
    if ctx.p2 is None:
        print("[P3b] skipped: P2 table not available")
        return
    zs = per_drug_rho(preds, folds, "xgboost", f"{TGT}:all", "new_cells_seen_drugs").rename("zs_rho")
    ind = per_drug_rho(preds, folds, "xgboost", f"{SRC}:test", "all").rename("indomain_rho")
    L = ctx.p2.set_index("drug").join([zs, ind], how="inner").dropna(subset=["zs_rho", "indomain_rho"])
    L.to_csv(ctx.out / "p3_agreement_vs_zeroshot.csv")

    def rk(a, b):
        return stats.spearmanr(L[a], L[b])

    def partial(a, b, c):  # Spearman partial correlation of a and b given c
        ra, rb, rc = (L[x].rank() for x in (a, b, c))
        ea = ra - np.polyval(np.polyfit(rc, ra, 1), rc)
        eb = rb - np.polyval(np.polyfit(rc, rb, 1), rc)
        return stats.pearsonr(ea, eb)

    print(f"\n[P3b] per drug: screen agreement ({SRC} vs {TGT}) vs XGBoost zero-shot rho on {TGT} "
          f"new cells, n = {len(L)} drugs")
    for a in ["spearman", "ccc", "cb", "mad"]:
        r, p = rk(a, "zs_rho")
        print(f"  Spearman(agreement {a:<8}, zero-shot rho) = {r:+.3f} (p={p:.1e})")
    r, p = rk("spearman", "indomain_rho")
    print(f"  Spearman(agreement spearman, in-domain {SRC} rho) = {r:+.3f} (p={p:.1e})   <- drug predictability")
    r, p = partial("spearman", "zs_rho", "indomain_rho")
    print(f"  partial (agreement spearman, zero-shot rho | in-domain rho) = {r:+.3f} (p={p:.1e})")
    r, p = partial("spearman", "zs_rho", "sd_src")
    print(f"  partial (agreement spearman, zero-shot rho | {SRC} AUC SD) = {r:+.3f} (p={p:.1e})")
    L["tercile"] = pd.qcut(L.spearman.rank(method="first"), 3, labels=["low", "mid", "high"])
    tt = L.groupby("tercile", observed=True).agg(drugs=("zs_rho", "size"), agreement=("spearman", "median"),
                                                  zero_shot_rho=("zs_rho", "mean"), in_domain_rho=("indomain_rho", "mean"))
    print("  by agreement tercile:")
    show(tt.reset_index())

    plt = plt_or_none()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ax.scatter(L.spearman, L.zs_rho, s=12, alpha=.7)
    ax.axhline(0, color="grey", lw=.6)
    ax.set_xlabel(f"Screen agreement per drug (Spearman, {SRC} vs {TGT})")
    ax.set_ylabel(f"XGBoost zero-shot rho on {TGT} (new cells)")
    ax.set_title(f"rho = {rk('spearman', 'zs_rho')[0]:.2f}, {len(L)} drugs", fontsize=10)
    fig.tight_layout()
    fig.savefig(ctx.figs / "p3_agreement_vs_zeroshot.png", dpi=200)
    plt.close(fig)
    print("figure: figs/p3_agreement_vs_zeroshot.png")


# ============================================================================ P4 reverse direction
def p4_reverse(ctx: Ctx):
    folds, preds, fits = train_eval(ctx, TGT, [SRC], ["naive_mean_effects", "xgboost"], "p4_ctrpv2_cell_blind")
    res = score(preds, folds, ctx.common)
    res.to_csv(ctx.out / "p4_strata_by_fold.csv", index=False)
    print(f"source {TGT}, cell-blind {len(folds)} folds; train pairs per fold {ms([len(t) for t in folds.values()])}; "
          f"train cells {ms([t.cell.nunique() for t in folds.values()])}; xgboost fit {ms(fits[fits.model == 'xgboost'].fit_sec)} s")
    show(compact(res))
    xa = res[res.model == "xgboost"]
    rev = {k: xa[(xa.eval_set == es) & (xa.stratum == st)].per_drug_spearman.mean()
           for k, es, st in [("in_domain", f"{TGT}:test", "all"), ("zs_all", f"{SRC}:all", "all"),
                             ("zs_new_cells_seen_drugs", f"{SRC}:all", "new_cells_seen_drugs"),
                             ("zs_common5", f"{SRC}:all", "common5_drugs")]}
    if ctx.p3_xgb:
        fw = ctx.p3_xgb
        print(f"\n[P4b] XGBoost both directions (mean per-drug Spearman)")
        show(pd.DataFrame([{"direction": f"{SRC}->{TGT}", **fw}, {"direction": f"{TGT}->{SRC}", **rev}]))


# ============================================================================ P5 label budget
def p5_budget(ctx: Ctx):
    rows = []
    for split, (tr, va, te) in iter_splits(ctx.bench, ctx.complete, ctx.exp(SRC, ctx.args.folds)):
        for frac in BUDGETS:
            trb = label_budget(tr, frac, seed=0)
            store = ctx.bench.build_store(trb, [trb, va, te])   # features fitted on the budget's cells only
            check_fit_cells(store.fit_cells, trb)
            check_cell_blind(trb, va, te, store.fit_cells)
            m = make_model("xgboost", **ctx.model_params("xgboost"))
            t0 = time.time()
            m.fit(store, trb, va)
            s = summarize(te[["cell", "drug", "y"]].assign(pred=m.predict(store, te)), MIN_CELLS)
            rows.append({"split": split, "budget": frac, "train_cells": trb.cell.nunique(), "train_pairs": len(trb),
                         "fit_sec": time.time() - t0, "rho": s["per_drug_spearman"], "pooled_r2": s["pooled_r2"]})
            log.info("P5 %s %.2f rho %.3f", split, frac, s["per_drug_spearman"])
    R = pd.DataFrame(rows)
    R.to_csv(ctx.out / "p5_label_budget_by_fold.csv", index=False)
    t = R.groupby("budget").agg(train_cells=("train_cells", "mean"), train_pairs=("train_pairs", "mean"),
                                rho_mean=("rho", "mean"), rho_sd=("rho", "std"), r2_mean=("pooled_r2", "mean"),
                                fit_sec=("fit_sec", "mean")).reset_index()
    per_fold = R.pivot(index="budget", columns="split", values="rho")
    t = t.merge(per_fold, left_on="budget", right_index=True)
    print(f"XGBoost target-only on {SRC}, cell-blind folds, nested cell-line budgets (seed 0); "
          f"metric = per-drug Spearman on held-out cells")
    show(t)
    if 1.0 in R.budget.values:
        print(f"100% budget reproduces the 4 Dec B2 value (0.256)? got {R[R.budget == 1.0].rho.mean():.3f}")

    plt = plt_or_none()
    if plt is None:
        return
    fig, ax = plt.subplots(figsize=(4.8, 3.8))
    for s, g in R.groupby("split"):
        ax.plot(g.budget * 100, g.rho, color="grey", alpha=.4, lw=.8, marker=".")
    ax.errorbar(t.budget * 100, t.rho_mean, yerr=t.rho_sd, color="#C44E52", marker="o", capsize=3, label="mean +/- SD")
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 25, 50, 100])
    ax.set_xticklabels(["5", "10", "25", "50", "100"])
    ax.set_xlabel(f"% of {SRC} training cell lines")
    ax.set_ylabel("per-drug Spearman (held-out cells)")
    ax.set_title("XGBoost target-only label budget", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ctx.figs / "p5_label_budget.png", dpi=200)
    plt.close(fig)
    print("figure: figs/p5_label_budget.png")


# ============================================================================ main
STEPS = {1: ("P1 audit", p1_audit), 2: ("P2 concordance panel", p2_concordance),
         3: ("P3 reporting fixes (4 Dec run)", p3_reporting), 4: ("P4 reverse direction", p4_reverse),
         5: ("P5 label budget", p5_budget)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/cell_blind.yaml")
    ap.add_argument("--prev_dir", default="results/gdsc2_cell_blind", help="output folder of the 4 Dec run")
    ap.add_argument("--out", default="results/thesis1_batch")
    ap.add_argument("--steps", nargs="*", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--folds", nargs="*", type=int, default=None, help="default: the config's fold ids")
    ap.add_argument("--quick", action="store_true", help="smoke test: few trees")
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. data.csa_dir=...")
    a = ap.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, handlers=[logging.FileHandler(out / "batch_log.txt", "w", encoding="utf-8")],
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s", datefmt="%H:%M:%S", force=True)
    sys.stdout = Tee(out / "batch_output.txt")
    cfg = load_config(a.config, a.set)
    ctx = Ctx(cfg, a)

    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = "?"
    try:
        import torch
        import xgboost
        env = f"xgboost {xgboost.__version__} | cuda {torch.cuda.is_available()}"
    except Exception as e:
        env = f"env check failed: {e}"
    print(f"THESIS1 BATCH {time.strftime('%Y-%m-%d %H:%M')} | commit {commit or '?'} | python {platform.python_version()} | {env}")
    print(f"config {a.config} | csa_dir {cfg['data']['csa_dir']} | steps {a.steps} | folds {a.folds or 'config'}"
          + (" | QUICK MODE" if a.quick else ""))

    status, t_all = [], time.time()
    for k in a.steps:
        name, fn = STEPS[k]
        hdr(name)
        t0 = time.time()
        try:
            fn(ctx)
            status.append((name, "OK", time.time() - t0, ""))
        except Exception as e:
            tb = traceback.extract_tb(e.__traceback__)
            where = f"{Path(tb[-1].filename).name}:{tb[-1].lineno}" if tb else "?"
            msg = f"{type(e).__name__}: {str(e)[:200]} @ {where}"
            print(f"!! FAILED: {msg}  (full traceback in batch_log.txt)")
            log.error("step %s failed\n%s", name, traceback.format_exc())
            status.append((name, "FAILED", time.time() - t0, msg))
        sys.stdout.flush()

    hdr("STATUS")
    for name, st, sec, msg in status:
        print(f"{name:<34} {st:<7} {sec:6.0f} s  {msg}")
    print(f"total {(time.time() - t_all) / 60:.1f} min | outputs in {out}/ (batch_output.txt, *.csv, figs/)")


if __name__ == "__main__":
    main()
