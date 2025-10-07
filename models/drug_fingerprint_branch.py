# models/drug_fingerprint_branch.py

import math
import torch
import torch.nn as nn
import pickle

from config import (
    DEFAULT_OUTPUT_DIM, DEFAULT_DROPOUT,
    DRUG_FINGERPRINT_MORGAN, DRUG_FINGERPRINT_ESPF, DRUG_FINGERPRINT_PUBCHEM,
    FINGERPRINT_TYPE, FINGERPRINT_WEIGHTS
)

def build_dynamic_encoder(in_dim, bottleneck, dropout):
    # Decide layer count L based on ratio
    ratio = in_dim / bottleneck
    L = max(1, int(math.log2(ratio)))
    r = (bottleneck / in_dim) ** (1.0 / L)
    sizes = [in_dim]
    for k in range(1, L):
        sizes.append(int(sizes[-1] * r))
    sizes.append(bottleneck)

    layers = []
    for i in range(len(sizes) - 1):
        layers.append(nn.Linear(sizes[i], sizes[i+1]))
        layers.append(nn.ReLU())
        layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class DrugFingerprintBranch(nn.Module):
    def __init__(self, out_dim=DEFAULT_OUTPUT_DIM,
                 dropout=DEFAULT_DROPOUT,
                 fingerprint_type=None):
        super().__init__()
        self.dropout_rate = dropout
        self.fp_type = fingerprint_type or FINGERPRINT_TYPE

        if self.fp_type in ("morgan", "all"):
            with open(DRUG_FINGERPRINT_MORGAN, 'rb') as f:
                self.morgan_dict = pickle.load(f)
            self.enc_morgan = build_dynamic_encoder(2048, out_dim, dropout)

        if self.fp_type in ("espf", "all"):
            with open(DRUG_FINGERPRINT_ESPF, 'rb') as f:
                self.espf_dict = pickle.load(f)
            self.enc_espf = build_dynamic_encoder(2586, out_dim, dropout)

        if self.fp_type in ("pubchem", "all"):
            with open(DRUG_FINGERPRINT_PUBCHEM, 'rb') as f:
                self.pubchem_dict = pickle.load(f)
            self.enc_pubchem = build_dynamic_encoder(881, out_dim, dropout)

        if self.fp_type in ("morgan", "espf", "pubchem"):
            self.fc_final = nn.Sequential(
                nn.Linear(out_dim, out_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            )

        if self.fp_type == "all":
            self.w_m = FINGERPRINT_WEIGHTS["morgan"]
            self.w_e = FINGERPRINT_WEIGHTS["espf"]
            self.w_p = FINGERPRINT_WEIGHTS["pubchem"]

    def _lookup(self, fp_dict, drug_id, length, device):
        bits = fp_dict.get(drug_id, [0] * length)
        return torch.tensor(bits, dtype=torch.float32, device=device)

    def forward(self, data):
        device = next(self.parameters()).device
        out_embs = []

        for drug_id in data.drug_id:
            parts = []
            if self.fp_type in ("morgan", "all"):
                m = self._lookup(self.morgan_dict, drug_id, 2048, device)
                parts.append(self.enc_morgan(m))
            if self.fp_type in ("espf", "all"):
                e = self._lookup(self.espf_dict, drug_id, 2586, device)
                parts.append(self.enc_espf(e))
            if self.fp_type in ("pubchem", "all"):
                p = self._lookup(self.pubchem_dict, drug_id, 881, device)
                parts.append(self.enc_pubchem(p))

            if self.fp_type == "all":
                fused = self.w_m * parts[0] + self.w_e * parts[1] + self.w_p * parts[2]
            else:
                fused = self.fc_final(parts[0])

            out_embs.append(fused)

        return torch.stack(out_embs, dim=0)