"""GraphDRP, GIN variant (Nguyen et al., 2022, IEEE/ACM TCBB).

Drug: 5 GIN layers (dim 32) with batch norm, global add pooling, FC to 128.
Cell: 1D CNN (32/64/128 filters, kernel 8, max pool 3) over a concatenated genomic
vector, FC to 128. The original used 735 binary mutation and copy-number features;
here the vector is the concatenation of ``cell_modalities`` (default mut + cnv).
Head: 1024 -> 128 -> 1 with dropout 0.2.
"""
from __future__ import annotations

import torch
from torch import nn

from .graph_layers import DenseGIN, GraphEncoderMixin
from .torch_base import Net, TorchDRP


def conv_tower(channels, kernel, pool):
    layers, c_in = [], channels[0]
    for c in channels[1:]:
        layers += [nn.Conv1d(c_in, c, kernel), nn.ReLU(), nn.MaxPool1d(pool)]
        c_in = c
    return nn.Sequential(*layers, nn.Flatten())


class GraphDRPNet(Net, GraphEncoderMixin):
    def __init__(self, store, cell_modalities, gin_dim, dropout, max_atoms, output):
        super().__init__()
        self.add_graphs(store, max_atoms)
        self.gin = DenseGIN(self.g_x.shape[-1], gin_dim, 5)
        self.drug_fc = nn.Sequential(nn.Linear(gin_dim, 128), nn.ReLU(), nn.Dropout(dropout))
        self.add_array("x_cell", torch.cat([torch.as_tensor(store.omics[m]) for m in cell_modalities], 1))
        L = self.x_cell.shape[1]
        self.cell_cnn = conv_tower([1, 32, 64, 128], 8, 3)
        with torch.no_grad():
            n_flat = self.cell_cnn(torch.zeros(1, 1, L)).shape[1]
        self.cell_fc = nn.Linear(n_flat, 128)
        self.head = nn.Sequential(nn.Linear(256, 1024), nn.ReLU(), nn.Dropout(dropout),
                                  nn.Linear(1024, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1))
        self.output = output

    def _drug(self, X, A, M):
        return self.drug_fc((self.gin(X, A, M) * M.unsqueeze(-1)).sum(1))  # global add pool

    def forward(self, ci, di):
        zd = self.encode_drugs(di, self._drug)
        hc = self.cell_fc(self.cell_cnn(self.x_cell[ci].unsqueeze(1)))
        out = self.head(torch.cat([zd, hc], 1)).squeeze(-1)
        return torch.sigmoid(out) if self.output == "sigmoid" else out


class GraphDRP(TorchDRP):
    name = "graphdrp"
    default_params = {**TorchDRP.default_params, "cell_modalities": ["mut", "cnv"], "gin_dim": 32, "dropout": 0.2,
                      "max_atoms": None, "batch_size": 256, "lr": 1e-4, "output": "linear"}

    def build(self, store):
        p = self.params
        return GraphDRPNet(store, p["cell_modalities"], p["gin_dim"], p["dropout"], p["max_atoms"], p["output"])
