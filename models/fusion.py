# models/fusion.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.weight_norm import weight_norm

from models.mlp import MLP

class FCNet(nn.Module):
    def __init__(self, dims, act='ReLU', dropout=0):
        super(FCNet, self).__init__()
        layers = []
        for i in range(len(dims) - 2):
            in_dim = dims[i]
            out_dim = dims[i + 1]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            layers.append(weight_norm(nn.Linear(in_dim, out_dim), dim=None))
            if act:
                layers.append(getattr(nn, act)())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        layers.append(weight_norm(nn.Linear(dims[-2], dims[-1]), dim=None))
        if act:
            layers.append(getattr(nn, act)())
        self.main = nn.Sequential(*layers)

    def forward(self, x):
        return self.main(x)


class BANLayer(nn.Module):
    def __init__(self, v_dim, q_dim, h_dim, h_out, act='ReLU', dropout=0.5, k=3):
        super(BANLayer, self).__init__()
        self.c = 32
        self.k = k
        self.v_dim = v_dim
        self.q_dim = q_dim
        self.h_dim = h_dim
        self.h_out = h_out

        self.v_net = FCNet([v_dim, h_dim * self.k], act=act, dropout=dropout)
        self.q_net = FCNet([q_dim, h_dim * self.k], act=act, dropout=dropout)
        if k > 1:
            self.p_net = nn.AvgPool1d(self.k, stride=self.k)

        if h_out <= self.c:
            self.h_mat = nn.Parameter(
                torch.Tensor(1, h_out, 1, h_dim * self.k).normal_()
            )
            self.h_bias = nn.Parameter(
                torch.Tensor(1, h_out, 1, 1).normal_()
            )
        else:
            self.h_net = weight_norm(nn.Linear(h_dim * self.k, h_out), dim=None)

        self.bn = nn.BatchNorm1d(h_dim)

    def attention_pooling(self, v, q, att_map):
        fusion_logits = torch.einsum('bvk,bvq,bqk->bk', (v, att_map, q))
        if self.k > 1:
            fusion_logits = fusion_logits.unsqueeze(1)
            fusion_logits = self.p_net(fusion_logits).squeeze(1) * self.k
        return fusion_logits

    def forward(self, v, q, softmax=False):
        v_num = v.size(1)
        q_num = q.size(1)

        if self.h_out <= self.c:
            v_ = self.v_net(v)
            q_ = self.q_net(q)
            att_maps = (
                torch.einsum('xhyk,bvk,bqk->bhvq', (self.h_mat, v_, q_))
                + self.h_bias
            )
        else:
            v_ = self.v_net(v).transpose(1, 2).unsqueeze(3)
            q_ = self.q_net(q).transpose(1, 2).unsqueeze(2)
            d_ = torch.matmul(v_, q_)
            att_maps = self.h_net(
                d_.transpose(1, 2).transpose(2, 3)
            ).transpose(2, 3).transpose(1, 2)

        if softmax:
            p = F.softmax(
                att_maps.view(-1, self.h_out, v_num * q_num), dim=2
            )
            att_maps = p.view(-1, self.h_out, v_num, q_num)

        logits, att = self.attention_pooling(v_, q_, att_maps[:, 0, :, :]), att_maps
        for i in range(1, self.h_out):
            logits = logits + self.attention_pooling(v_, q_, att_maps[:, i, :, :])
        logits = self.bn(logits)
        return logits, att_maps


# class BilinearFusionClassifier(nn.Module):
#     def __init__(self, drug_dim, cell_dim, mlp_in_dim, mlp_hidden_dim, ban_heads, ban_dropout):
#         super(BilinearFusionClassifier, self).__init__()
#         self.ban = BANLayer(
#             v_dim=drug_dim, q_dim=cell_dim,
#             h_dim=mlp_in_dim, h_out=ban_heads,
#             act='ReLU', dropout=ban_dropout, k=3
#         )
#         self.mlp = MLP(mlp_in_dim, mlp_hidden_dim, out_dim=1)

#     def forward(self, drug_emb, cell_emb):
#         # drug_emb: [batch, drug_dim]
#         # cell_emb: [batch, cell_dim]
#         v = drug_emb.unsqueeze(1)  # [batch,1,drug_dim]
#         q = cell_emb.unsqueeze(1)  # [batch,1,cell_dim]
#         fusion, att = self.ban(v, q)
#         fusion = fusion.squeeze(1)
#         predict = self.mlp(fusion)
#         if predict.dim() == 1:
#             predict = predict.unsqueeze(1)
#         return predict, att




class BilinearFusionClassifier(nn.Module):
    def __init__(self, drug_dim, cell_dim, mlp_in_dim, mlp_hidden_dim, ban_heads, ban_dropout):
        super(BilinearFusionClassifier, self).__init__()
        self.ban = BANLayer(
            v_dim=drug_dim, q_dim=cell_dim,
            h_dim=mlp_in_dim, h_out=ban_heads,
            act='ReLU', dropout=ban_dropout, k=3
        )
        self.mlp = MLP(mlp_in_dim, mlp_hidden_dim, out_dim=1)

    def forward(self, drug_emb, cell_emb):
        # drug_emb: [batch,D], cell_emb: [batch,C]
        v = drug_emb.unsqueeze(1)  # [B,1,D]
        q = cell_emb.unsqueeze(1)  # [B,1,C]

        # 1) Bilinear attention fusion
        fusion, att = self.ban(v, q)    # fusion: [B,1,h], att: [B,heads,1,1]
        fusion = fusion.squeeze(1)      # -> [B,h]

        # 2) Regression
        predict = self.mlp(fusion)      # -> [B,1]
        if predict.dim() == 1:
            predict = predict.unsqueeze(1)

        # 3) Return both
        return predict, fusion, att