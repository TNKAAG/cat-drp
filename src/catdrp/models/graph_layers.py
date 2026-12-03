"""Dense (padded) graph layers in plain PyTorch, so no torch-geometric install is needed.

Graphs are stored as atom features X [D, N, F], adjacency A [D, N, N] and atom mask
[D, N]. Each batch encodes only the unique drugs it contains, then gathers.
"""
from __future__ import annotations

import torch
from torch import nn


def normalized_adjacency(A: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """D^-1/2 (A + I) D^-1/2 restricted to real atoms (Kipf & Welling, 2017)."""
    eye = torch.diag_embed(mask)
    A = A + eye
    deg = A.sum(-1).clamp_min(1.0)
    d = deg.rsqrt() * mask
    return d.unsqueeze(-1) * A * d.unsqueeze(-2)


def masked_bn(bn: nn.BatchNorm1d, h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    sel = mask > 0
    out = torch.zeros_like(h)
    out[sel] = bn(h[sel]).to(h.dtype)
    return out


class DenseGCN(nn.Module):
    def __init__(self, in_dim, dims, dropout=0.1):
        super().__init__()
        self.lins = nn.ModuleList()
        self.bns = nn.ModuleList()
        d = in_dim
        for h in dims:
            self.lins.append(nn.Linear(d, h))
            self.bns.append(nn.BatchNorm1d(h))
            d = h
        self.drop = nn.Dropout(dropout)

    def forward(self, X, A_norm, mask):
        h = X
        for i, (lin, bn) in enumerate(zip(self.lins, self.bns)):
            h = torch.relu(A_norm @ lin(h)) * mask.unsqueeze(-1)
            if i < len(self.lins) - 1:
                h = self.drop(masked_bn(bn, h, mask))
        return h


class DenseGIN(nn.Module):
    """Graph Isomorphism Network layers (Xu et al., 2019) as used by GraphDRP."""

    def __init__(self, in_dim, dim=32, n_layers=5):
        super().__init__()
        self.mlps = nn.ModuleList()
        self.bns = nn.ModuleList()
        d = in_dim
        for _ in range(n_layers):
            self.mlps.append(nn.Sequential(nn.Linear(d, dim), nn.ReLU(), nn.Linear(dim, dim)))
            self.bns.append(nn.BatchNorm1d(dim))
            d = dim

    def forward(self, X, A, mask):
        h = X
        for f, bn in zip(self.mlps, self.bns):
            h = torch.relu(f(h + A @ h)) * mask.unsqueeze(-1)
            h = masked_bn(bn, h, mask)
        return h


class GraphEncoderMixin:
    """Helper: register graph buffers and encode unique drugs per batch."""

    def add_graphs(self, store, max_atoms=None):
        g = store.drug_graphs(max_atoms)
        self.add_array("g_x", g["x"])
        self.add_array("g_adj", g["adj"])
        self.add_array("g_mask", g["mask"])

    def encode_drugs(self, di, fn):
        ud, inv = torch.unique(di, return_inverse=True)
        return fn(self.g_x[ud], self.g_adj[ud], self.g_mask[ud])[inv]
