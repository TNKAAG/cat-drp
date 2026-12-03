"""UNO (Xia et al., 2018; IMPROVE version used in Partin et al., 2026).

One dense tower per feature type (cell expression; drug fingerprint/descriptors),
towers concatenated, then a dense regression head. UNO and GraphDRP generalised
best across datasets in the CSA benchmark.
"""
from __future__ import annotations

import torch
from torch import nn

from .torch_base import Net, TorchDRP, mlp


class UNONet(Net):
    def __init__(self, store, cell_modalities, drug_tables, tower_dims, head_dims, dropout):
        super().__init__()
        self.cell_mods, self.drug_tabs = list(cell_modalities), list(drug_tables)
        towers = {}
        for m in self.cell_mods:
            self.add_array(f"x_{m}", store.omics[m])
            towers[m] = mlp([store.omics[m].shape[1], *tower_dims], dropout)
        for t in self.drug_tabs:
            self.add_array(f"x_{t}", store.drug_tables[t])
            towers[t] = mlp([store.drug_tables[t].shape[1], *tower_dims], dropout)
        self.towers = nn.ModuleDict(towers)
        self.head = nn.Sequential(mlp([tower_dims[-1] * len(towers), *head_dims], dropout), nn.Linear(head_dims[-1], 1))

    def forward(self, ci, di):
        hs = [self.towers[m](getattr(self, f"x_{m}")[ci]) for m in self.cell_mods]
        hs += [self.towers[t](getattr(self, f"x_{t}")[di]) for t in self.drug_tabs]
        return self.head(torch.cat(hs, 1)).squeeze(-1)


class UNO(TorchDRP):
    name = "uno"
    default_params = {**TorchDRP.default_params, "cell_modalities": ["ge"], "drug_tables": ["ecfp"],
                      "tower_dims": [1000, 1000, 1000], "head_dims": [1000, 1000, 1000], "dropout": 0.1,
                      "lr": 1e-4}

    def build(self, store):
        p = self.params
        return UNONet(store, p["cell_modalities"], p["drug_tables"], p["tower_dims"], p["head_dims"], p["dropout"])
