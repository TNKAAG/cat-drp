"""tCNNS (Liu et al., 2019, BMC Cancer).

Two 1D CNN branches: one over the one-hot encoded SMILES string, one over the
genomic feature vector (40/80/60 filters, kernel 7, max pool 3), concatenated and
passed through two 1024-unit layers with dropout 0.5. The original genomic input was
735 binary mutation and copy-number features; here it is ``cell_modalities``.
SMILES are tokenised so that bracket atoms and two-letter elements are one symbol.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .graphdrp import conv_tower
from .torch_base import Net, TorchDRP


class TCNNSNet(Net):
    def __init__(self, store, cell_modalities, max_len, dropout, output):
        super().__init__()
        tok = store.smiles_tokens(max_len)
        self.vocab = tok["vocab_size"]
        self.add_array("tokens", tok["tokens"], dtype=torch.long)
        self.add_array("x_cell", torch.cat([torch.as_tensor(store.omics[m]) for m in cell_modalities], 1))
        self.drug_cnn = conv_tower([self.vocab, 40, 80, 60], 7, 3)
        self.cell_cnn = conv_tower([1, 40, 80, 60], 7, 3)
        with torch.no_grad():
            nd = self.drug_cnn(torch.zeros(1, self.vocab, max_len)).shape[1]
            nc = self.cell_cnn(torch.zeros(1, 1, self.x_cell.shape[1])).shape[1]
        self.head = nn.Sequential(nn.Linear(nd + nc, 1024), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(1024, 1024), nn.ReLU(), nn.Dropout(dropout), nn.Linear(1024, 1))
        self.output = output

    def forward(self, ci, di):
        ud, inv = torch.unique(di, return_inverse=True)
        oh = F.one_hot(self.tokens[ud], self.vocab).float()
        oh[..., 0] = 0.0  # padding is all-zero, as in the original
        zd = self.drug_cnn(oh.transpose(1, 2))[inv]
        hc = self.cell_cnn(self.x_cell[ci].unsqueeze(1))
        out = self.head(torch.cat([zd, hc], 1)).squeeze(-1)
        return torch.sigmoid(out) if self.output == "sigmoid" else out


class TCNNS(TorchDRP):
    name = "tcnns"
    default_params = {**TorchDRP.default_params, "cell_modalities": ["mut", "cnv"], "max_len": 188, "dropout": 0.5,
                      "batch_size": 256, "lr": 1e-4, "output": "linear"}

    def build(self, store):
        p = self.params
        return TCNNSNet(store, p["cell_modalities"], p["max_len"], p["dropout"], p["output"])
