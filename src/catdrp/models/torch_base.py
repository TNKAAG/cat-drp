"""Shared PyTorch training loop.

Feature arrays live on the device as buffers; a mini-batch is just a vector of
(cell index, drug index) pairs, so even CTRPv2's ~287k pairs train quickly on a
laptop GPU. Early stopping on validation MSE restores the best weights.
"""
from __future__ import annotations

import copy
import logging
import time

import numpy as np
import torch
from torch import nn

from .base import DRPModel

log = logging.getLogger(__name__)


def resolve_device(name: str = "auto") -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Net(nn.Module):
    """Base module: subclasses register the arrays they need via ``add_array`` and
    implement ``forward(ci, di)``."""

    def add_array(self, name: str, arr, dtype=torch.float32):
        self.register_buffer(name, torch.as_tensor(np.ascontiguousarray(arr), dtype=dtype), persistent=False)


class TorchDRP(DRPModel):
    default_params = {"lr": 1e-3, "weight_decay": 0.0, "batch_size": 512, "max_epochs": 100, "patience": 10,
                      "device": "auto", "amp": True, "seed": 0, "eval_batch_size": 4096, "grad_clip": 5.0}

    def build(self, store) -> Net:
        raise NotImplementedError

    # ------------------------------------------------------------------ training
    def fit(self, store, train, val, sample_weight=None):
        p = self.params
        set_seed(p["seed"])
        dev = resolve_device(p["device"])
        self.device = dev
        self.net = self.build(store).to(dev)
        n_par = sum(x.numel() for x in self.net.parameters())
        log.info("%s: %.2fM parameters on %s", self.name, n_par / 1e6, dev)

        ci, di = (torch.as_tensor(a, device=dev) for a in store.index(train))
        y = torch.as_tensor(train["y"].to_numpy(np.float32), device=dev)
        w = None if sample_weight is None else torch.as_tensor(np.asarray(sample_weight, np.float32), device=dev)
        vci, vdi = (torch.as_tensor(a, device=dev) for a in store.index(val))
        vy = torch.as_tensor(val["y"].to_numpy(np.float32), device=dev)

        opt = torch.optim.Adam(self.net.parameters(), lr=p["lr"], weight_decay=p["weight_decay"])
        use_amp = p["amp"] and dev.type == "cuda"
        best, best_state, bad, self.history = np.inf, None, 0, []
        gen = torch.Generator(device="cpu").manual_seed(p["seed"])
        for epoch in range(p["max_epochs"]):
            t0 = time.time()
            self.net.train()
            perm = torch.randperm(len(y), generator=gen).to(dev)
            tot, n = 0.0, 0
            for s in range(0, len(y), p["batch_size"]):
                b = perm[s:s + p["batch_size"]]
                if len(b) < 2:  # BatchNorm cannot train on a single sample
                    continue
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                    pred = self.net(ci[b], di[b]).float()
                err = (pred - y[b]) ** 2
                loss = err.mean() if w is None else (w[b] * err).sum() / w[b].sum().clamp_min(1e-8)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if p["grad_clip"]:
                    nn.utils.clip_grad_norm_(self.net.parameters(), p["grad_clip"])
                opt.step()
                tot += loss.item() * len(b)
                n += len(b)
            val_mse = float(((self._predict_idx(vci, vdi) - vy) ** 2).mean())
            self.history.append({"epoch": epoch, "train_loss": tot / max(n, 1), "val_mse": val_mse,
                                 "sec": time.time() - t0})
            log.info("%s epoch %3d train %.5f val %.5f (%.1fs)", self.name, epoch, tot / max(n, 1), val_mse,
                     time.time() - t0)
            if val_mse < best - 1e-6:
                best, bad, best_state = val_mse, 0, copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= p["patience"]:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        self.best_val_mse = best
        return self

    @torch.no_grad()
    def _predict_idx(self, ci, di) -> torch.Tensor:
        self.net.eval()
        out = []
        use_amp = self.params["amp"] and self.device.type == "cuda"
        for s in range(0, len(ci), self.params["eval_batch_size"]):
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                out.append(self.net(ci[s:s + self.params["eval_batch_size"]],
                                    di[s:s + self.params["eval_batch_size"]]).float())
        return torch.cat(out) if out else torch.zeros(0, device=ci.device)

    def predict(self, store, pairs):
        ci, di = (torch.as_tensor(a, device=self.device) for a in store.index(pairs))
        return self._predict_idx(ci, di).cpu().numpy().astype(np.float64)


# ---------------------------------------------------------------------- layers
def mlp(dims: list[int], dropout: float = 0.0, norm: str | None = None, act=nn.ReLU, last_act: bool = True):
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2 or last_act:
            if norm == "batch":
                layers.append(nn.BatchNorm1d(dims[i + 1]))
            elif norm == "layer":
                layers.append(nn.LayerNorm(dims[i + 1]))
            layers.append(act())
            if dropout:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)
