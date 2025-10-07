"""
Module for the cell branch model that encodes multi-omics cell line data.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from config import DEFAULT_OUTPUT_DIM, DEFAULT_DROPOUT

class MultiOmicsCellLineBranch(nn.Module):
    def __init__(self, exp_dim, mut_dim, meth_dim, path_dim,
                 output_dim=DEFAULT_OUTPUT_DIM, dropout=DEFAULT_DROPOUT):
        super(MultiOmicsCellLineBranch, self).__init__()
        self.dropout_rate = dropout
        
        # Expression branch
        self.exp_fc1 = nn.Linear(exp_dim, 256)
        self.exp_bn = nn.BatchNorm1d(256)
        self.exp_fc2 = nn.Linear(256, output_dim)
        
        # Mutation branch
        self.mut_fc1 = nn.Linear(mut_dim, 256)
        self.mut_bn = nn.BatchNorm1d(256)
        self.mut_fc2 = nn.Linear(256, output_dim)
        
        # Methylation branch
        self.meth_fc1 = nn.Linear(meth_dim, 256)
        self.meth_bn = nn.BatchNorm1d(256)
        self.meth_fc2 = nn.Linear(256, output_dim)
        
        # Pathway branch
        self.path_fc1 = nn.Linear(path_dim, 256)
        self.path_bn = nn.BatchNorm1d(256)
        self.path_fc2 = nn.Linear(256, output_dim)

    def forward(self, exp, mut, meth, path):
        exp = exp.squeeze(1)
        mut = mut.squeeze(1)
        meth = meth.squeeze(1)
        path = path.squeeze(1)
        
        x_exp = F.relu(self.exp_bn(self.exp_fc1(exp)))
        x_exp = F.dropout(x_exp, p=self.dropout_rate, training=self.training)
        x_exp = F.relu(self.exp_fc2(x_exp))
        
        x_mut = F.relu(self.mut_bn(self.mut_fc1(mut)))
        x_mut = F.dropout(x_mut, p=self.dropout_rate, training=self.training)
        x_mut = F.relu(self.mut_fc2(x_mut))
        
        x_meth = F.relu(self.meth_bn(self.meth_fc1(meth)))
        x_meth = F.dropout(x_meth, p=self.dropout_rate, training=self.training)
        x_meth = F.relu(self.meth_fc2(x_meth))
        
        x_path = F.relu(self.path_bn(self.path_fc1(path)))
        x_path = F.dropout(x_path, p=self.dropout_rate, training=self.training)
        x_path = F.relu(self.path_fc2(x_path))
        
        x_cell = torch.cat([x_exp, x_mut, x_meth, x_path], dim=1)
        return x_cell
