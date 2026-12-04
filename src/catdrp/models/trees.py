"""Tree ensembles on concatenated cell + drug features.

LightGBM mirrors the CSA benchmark's LGBM model (Partin et al., 2026), which used
L1000 gene expression plus drug descriptors; here the drug block defaults to ECFP4.
"""
from __future__ import annotations

import inspect
import logging

import numpy as np

from .base import DRPModel, design_matrix

log = logging.getLogger(__name__)


def _cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


class _TreeModel(DRPModel):
    default_params = {"cell_modalities": ["ge"], "drug_tables": ["ecfp"], "max_train_rows": None, "seed": 0}

    def _xy(self, store, df, w=None, cap=None):
        if cap and len(df) > cap:
            idx = np.random.default_rng(self.params["seed"]).choice(len(df), cap, replace=False)
            df = df.iloc[idx]
            w = None if w is None else np.asarray(w)[idx]
        X = design_matrix(store, df, self.params["cell_modalities"], self.params["drug_tables"])
        return X, df["y"].to_numpy(np.float32), w

    def predict(self, store, pairs):
        out = []
        for s in range(0, len(pairs), 200_000):  # chunk to bound memory
            X = design_matrix(store, pairs.iloc[s:s + 200_000], self.params["cell_modalities"], self.params["drug_tables"])
            out.append(self.model.predict(X))
        return np.concatenate(out).astype(np.float64) if out else np.zeros(0)


class LGBMModel(_TreeModel):
    name = "lgbm"
    default_params = {**_TreeModel.default_params, "n_estimators": 3000, "learning_rate": 0.05,
                      "num_leaves": 31, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.5,
                      "min_child_samples": 20, "early_stopping_rounds": 50, "n_jobs": -1}

    def fit(self, store, train, val, sample_weight=None):
        import lightgbm as lgb
        p = self.params
        X, y, w = self._xy(store, train, sample_weight, p["max_train_rows"])
        Xv, yv, _ = self._xy(store, val)
        self.model = lgb.LGBMRegressor(
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], num_leaves=p["num_leaves"],
            subsample=p["subsample"], subsample_freq=p["subsample_freq"], colsample_bytree=p["colsample_bytree"],
            min_child_samples=p["min_child_samples"], n_jobs=p["n_jobs"], random_state=p["seed"], verbose=-1)
        # LightGBM >= 4.6 renamed eval_set to eval_X/eval_y; support both
        val_kw = ({"eval_X": (Xv,), "eval_y": (yv,)} if "eval_X" in inspect.signature(self.model.fit).parameters
                  else {"eval_set": [(Xv, yv)]})
        self.model.fit(X, y, sample_weight=w, callbacks=[lgb.early_stopping(p["early_stopping_rounds"], verbose=False)],
                       **val_kw)
        log.info("lgbm best iteration %s", self.model.best_iteration_)
        return self


class XGBModel(_TreeModel):
    name = "xgboost"
    default_params = {**_TreeModel.default_params, "n_estimators": 3000, "learning_rate": 0.05, "max_depth": 6,
                      "subsample": 0.8, "colsample_bytree": 0.5, "min_child_weight": 1.0,
                      "early_stopping_rounds": 50, "device": "auto", "n_jobs": -1}

    def fit(self, store, train, val, sample_weight=None):
        import xgboost as xgb
        p = self.params
        device = ("cuda" if _cuda_available() else "cpu") if p["device"] == "auto" else p["device"]
        X, y, w = self._xy(store, train, sample_weight, p["max_train_rows"])
        Xv, yv, _ = self._xy(store, val)
        self.model = xgb.XGBRegressor(
            n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
            subsample=p["subsample"], colsample_bytree=p["colsample_bytree"], min_child_weight=p["min_child_weight"],
            tree_method="hist", device=device, n_jobs=p["n_jobs"], random_state=p["seed"],
            early_stopping_rounds=p["early_stopping_rounds"])
        self.model.fit(X, y, sample_weight=w, eval_set=[(Xv, yv)], verbose=False)
        log.info("xgboost best iteration %s (device=%s)", self.model.best_iteration, device)
        # Inputs are NumPy arrays on the CPU, so predict on the CPU: avoids the slow device-mismatch fallback
        self.model.set_params(device="cpu")
        return self


class RFModel(_TreeModel):
    name = "rf"
    default_params = {**_TreeModel.default_params, "n_estimators": 200, "max_features": 0.33,
                      "min_samples_leaf": 5, "max_samples": 0.5, "n_jobs": -1, "max_train_rows": 200_000}

    def fit(self, store, train, val, sample_weight=None):
        from sklearn.ensemble import RandomForestRegressor
        p = self.params
        X, y, w = self._xy(store, train, sample_weight, p["max_train_rows"])
        self.model = RandomForestRegressor(
            n_estimators=p["n_estimators"], max_features=p["max_features"], min_samples_leaf=p["min_samples_leaf"],
            max_samples=p["max_samples"], n_jobs=p["n_jobs"], random_state=p["seed"])
        self.model.fit(X, y, sample_weight=w)
        return self
