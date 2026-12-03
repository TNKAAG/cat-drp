"""Late-integration multi-omics network (MOLI-style; Sharifi-Noghabi et al., 2019).

This is also the thesis backbone (Chapter 3, Section 3.6):
  * one two-layer encoder per omics modality -> embedding h_{c,m}
  * fusion: ``attention`` = mask-aware attention over available modalities
    (missing modalities get zero weight), or ``concat`` = MOLI's concatenation
  * drug encoder on the ECFP fingerprint -> z_d
  * head on [h_c, z_d, h_c * z_d] -> predicted AUC
  * modality dropout (Neverova et al., 2016) during training, keeping >= 1 modality

Original MOLI was a per-drug classifier with a triplet loss; this is the pan-drug
regression variant, so one model serves every drug.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .torch_base import Net, TorchDRP, mlp


class LateFusionNet(Net):
    def __init__(self, store, modalities, emb, enc_hidden, head_dims, dropout, fusion, modality_dropout):
        super().__init__()
        self.mods = list(modalities)
        self.fusion, self.p_drop = fusion, modality_dropout
        mod_idx = [store.modalities.index(m) for m in self.mods]
        self.add_array("mask", store.mask[:, mod_idx])
        enc = {}
        for m in self.mods:
            self.add_array(f"x_{m}", store.omics[m])
            enc[m] = nn.Sequential(nn.Linear(store.omics[m].shape[1], enc_hidden), nn.LayerNorm(enc_hidden), nn.ReLU(),
                                   nn.Dropout(dropout), nn.Linear(enc_hidden, emb), nn.LayerNorm(emb), nn.ReLU())
        self.enc = nn.ModuleDict(enc)
        if fusion == "attention":
            self.att_W = nn.Linear(emb, emb)
            self.att_v = nn.Linear(emb, 1, bias=False)
        else:
            self.proj = nn.Linear(emb * len(self.mods), emb)
        self.add_array("x_ecfp", store.drug_tables["ecfp"])
        self.drug = mlp([store.drug_tables["ecfp"].shape[1], 256, emb], dropout)
        self.head = nn.Sequential(mlp([3 * emb, *head_dims], dropout), nn.Linear(head_dims[-1], 1))

    def cell_embedding(self, ci):
        H = torch.stack([self.enc[m](getattr(self, f"x_{m}")[ci]) for m in self.mods], 1)  # B x M x E
        M = self.mask[ci].clone()
        if self.training and self.p_drop > 0:
            keep = (torch.rand_like(M) > self.p_drop).float() * M
            empty = keep.sum(1) == 0  # restore one random available modality
            if empty.any():
                r = torch.rand_like(M[empty]) * M[empty]
                keep[empty] = torch.zeros_like(r).scatter_(1, r.argmax(1, keepdim=True), 1.0)
            M = keep
        if self.fusion == "attention":
            b = self.att_v(torch.tanh(self.att_W(H))).squeeze(-1)
            b = b.float().masked_fill(M == 0, -1e4)
            alpha = torch.softmax(b, 1) * (M.sum(1, keepdim=True) > 0)
            h = (alpha.unsqueeze(-1).to(H.dtype) * H).sum(1)
        else:
            alpha = M
            h = self.proj((H * M.unsqueeze(-1).to(H.dtype)).flatten(1))
        return h, alpha

    def forward(self, ci, di):
        h, _ = self.cell_embedding(ci)
        z = self.drug(self.x_ecfp[di])
        return self.head(torch.cat([h, z, h * z], 1)).squeeze(-1)


class MOLI(TorchDRP):
    name = "moli"
    default_params = {**TorchDRP.default_params, "modalities": ["ge", "mut", "cnv"], "emb": 128, "enc_hidden": 256,
                      "head_dims": [256, 128], "dropout": 0.2, "fusion": "attention", "modality_dropout": 0.2}

    def build(self, store):
        p = self.params
        return LateFusionNet(store, p["modalities"], p["emb"], p["enc_hidden"], p["head_dims"], p["dropout"],
                             p["fusion"], p["modality_dropout"])

    @torch.no_grad()
    def attention(self, store, pairs) -> np.ndarray:
        """Per-sample modality weights alpha_{c,m} (for interpretation)."""
        self.net.eval()
        ci, _ = store.index(pairs)
        _, a = self.net.cell_embedding(torch.as_tensor(ci, device=self.device))
        return a.float().cpu().numpy()
