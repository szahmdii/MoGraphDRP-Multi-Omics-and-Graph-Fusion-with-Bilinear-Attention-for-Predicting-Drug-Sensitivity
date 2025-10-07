# models/drug_fusion.py

import torch
import torch.nn as nn
from config import (
    FUSION_ATTENTION_TYPE,
    CROSS_ATT_HEADS, CROSS_ATT_DROPOUT
)

class DrugFusionModule(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        att_type = FUSION_ATTENTION_TYPE.lower()

        if att_type == "cross":
            # Note: we do NOT use batch_first here, so inputs must be (seq_len, batch, embed_dim)
            self.attn = nn.MultiheadAttention(
                embed_dim=input_dim,
                num_heads=CROSS_ATT_HEADS,
                dropout=CROSS_ATT_DROPOUT
            )
            self.norm = nn.LayerNorm(input_dim)
            self.fc   = nn.Linear(input_dim, input_dim)

        else:
            # fallback to simple gating
            self.att_vec = nn.Parameter(torch.randn(input_dim * 2))
            # self.fc      = nn.Linear(input_dim * 2, input_dim)
            self.fc      = nn.Linear(input_dim, input_dim)

        self.att_type = att_type

    def forward(self, emb1, emb2):
        # emb1, emb2: [batch, dim]
        if self.att_type == "cross":
            # Prepare for MHA: sequence length = 1
            # -> Q, K, V have shape (1, batch, dim)
            Q = emb1.unsqueeze(0)
            K = emb2.unsqueeze(0)
            V = emb2.unsqueeze(0)

            att_out, _ = self.attn(Q, K, V)    # (1, batch, dim)
            x = att_out.squeeze(0)             # (batch, dim)
            x = self.norm(x)
            return self.fc(x)

        else:
            # Simple learned gating
            comb = torch.cat([emb1, emb2], dim=1)  # (batch, 2*dim)
            w = torch.sigmoid(self.att_vec)        # (2*dim,)
            d = emb1.size(1)
            w1, w2 = w[:d], w[d:]
            fused = emb1 * w1 + emb2 * w2          # (batch, dim)
            return self.fc(fused)