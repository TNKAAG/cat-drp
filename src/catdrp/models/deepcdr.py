"""DeepCDR (Liu et al., 2020, Bioinformatics).

Drug: uniform GCN over the molecular graph (256-256-256-100), global max pooling.
Cell: one dense branch per omics modality (256 -> BN -> dropout -> 100).
Fusion: concatenation -> Dense(300, tanh) -> 1D CNN (30x150, 10x5, 5x5 with max
pooling) -> regression output.

Deviations: the original mutation branch is a CNN over 34,673 genomic loci; the CSA
data are gene-level, so every modality uses a dense branch. Original modalities were
expression, mutation and methylation; add ``meth`` to ``modalities`` to match.
"""
from __future__ import annotations

import torch
from torch import nn

from .graph_layers import DenseGCN, GraphEncoderMixin, normalized_adjacency
from .torch_base import Net, TorchDRP


class DeepCDRNet(Net, GraphEncoderMixin):
    def __init__(self, store, modalities, gcn_dims, dropout, max_atoms):
        super().__init__()
        self.mods = list(modalities)
        self.add_graphs(store, max_atoms)
        self.g_adj = normalized_adjacency(self.g_adj, self.g_mask)
        self.gcn = DenseGCN(self.g_x.shape[-1], gcn_dims, dropout)
        branches = {}
        for m in self.mods:
            self.add_array(f"x_{m}", store.omics[m])
            branches[m] = nn.Sequential(nn.Linear(store.omics[m].shape[1], 256), nn.Tanh(), nn.BatchNorm1d(256),
                                        nn.Dropout(dropout), nn.Linear(256, 100), nn.ReLU())
        self.branches = nn.ModuleDict(branches)
        fused = gcn_dims[-1] + 100 * len(self.mods)
        self.fc = nn.Sequential(nn.Linear(fused, 300), nn.Tanh(), nn.Dropout(dropout))
        self.cnn = nn.Sequential(
            nn.Conv1d(1, 30, 150), nn.ReLU(), nn.MaxPool1d(2),
            nn.Conv1d(30, 10, 5), nn.ReLU(), nn.MaxPool1d(3),
            nn.Conv1d(10, 5, 5), nn.ReLU(), nn.MaxPool1d(3), nn.Dropout(dropout), nn.Flatten(), nn.Dropout(0.2))
        with torch.no_grad():
            n_flat = self.cnn(torch.zeros(1, 1, 300)).shape[1]
        self.out = nn.Linear(n_flat, 1)

    def _drug(self, X, A, M):
        h = self.gcn(X, A, M)
        return h.masked_fill(M.unsqueeze(-1) == 0, -1e4).max(1).values  # global max pool

    def forward(self, ci, di):
        zd = self.encode_drugs(di, self._drug)
        hs = [self.branches[m](getattr(self, f"x_{m}")[ci]) for m in self.mods]
        x = self.fc(torch.cat([zd, *hs], 1)).unsqueeze(1)
        return self.out(self.cnn(x)).squeeze(-1)


class DeepCDR(TorchDRP):
    name = "deepcdr"
    default_params = {**TorchDRP.default_params, "modalities": ["ge", "mut"], "gcn_dims": [256, 256, 256, 100],
                      "dropout": 0.1, "max_atoms": None, "batch_size": 256}

    def build(self, store):
        p = self.params
        return DeepCDRNet(store, p["modalities"], p["gcn_dims"], p["dropout"], p["max_atoms"])
