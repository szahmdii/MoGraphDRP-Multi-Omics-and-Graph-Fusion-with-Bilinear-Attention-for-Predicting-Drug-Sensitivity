# # models/drug_gnn.py

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch_geometric.nn import GCNConv, GATConv, GINConv, global_add_pool as gmp
# from torch.nn import Sequential, Linear, ReLU

# from models.drug_fingerprint_branch import DrugFingerprintBranch
# from models.drug_fusion import DrugFusionModule
# from models.cell_branch import MultiOmicsCellLineBranch
# from models.fusion import BilinearFusionClassifier
# from config import DEFAULT_NUM_FEATURES_XD, DEFAULT_OUTPUT_DIM, DEFAULT_DROPOUT


# class GCNNetMultiOmics(nn.Module):
#     def __init__(self, exp_dim, mut_dim, meth_dim, path_dim,
#                  drug_in_dim=DEFAULT_NUM_FEATURES_XD, drug_out_dim=DEFAULT_OUTPUT_DIM,
#                  dropout=DEFAULT_DROPOUT):
#         super().__init__()
#         # GNN sub-branch
#         self.conv1 = GCNConv(drug_in_dim, drug_in_dim)
#         self.conv2 = GCNConv(drug_in_dim, drug_in_dim * 2)
#         self.conv3 = GCNConv(drug_in_dim * 2, drug_in_dim * 4)
#         self.fc_g1 = nn.Linear(drug_in_dim * 4, 1024)
#         self.fc_g2 = nn.Linear(1024, drug_out_dim)
#         self.relu  = nn.ReLU()
#         self.dropout = nn.Dropout(dropout)

#         # Fingerprint branch
#         self.drug_fingerprint_branch = DrugFingerprintBranch(
#             out_dim=drug_out_dim, dropout=dropout
#         )

#         # Fusion modules
#         self.drug_fusion_module = DrugFusionModule(input_dim=drug_out_dim)
#         self.cell_branch = MultiOmicsCellLineBranch(
#             exp_dim, mut_dim, meth_dim, path_dim,
#             output_dim=drug_out_dim, dropout=dropout
#         )

#         # Bilinear fusion classifier
#         self.bilinear_classifier = BilinearFusionClassifier(
#             drug_dim=drug_out_dim,
#             cell_dim=4 * drug_out_dim,
#             mlp_in_dim=DEFAULT_OUTPUT_DIM,
#             mlp_hidden_dim=[512, 128],
#             ban_heads=3,
#             ban_dropout=0.5
#         )

#     def gnn_branch_forward(self, data):
#         x, edge_index, batch = data.x, data.edge_index, data.batch
#         x = self.relu(self.conv1(x, edge_index))
#         x = self.relu(self.conv2(x, edge_index))
#         x = self.relu(self.conv3(x, edge_index))
#         x = gmp(x, batch)
#         x = self.fc_g1(x)
#         x = self.relu(x)
#         return self.fc_g2(x)

#     def forward(self, data):
#         drug_emb_gnn = self.gnn_branch_forward(data)
#         drug_emb_fp  = self.drug_fingerprint_branch(data)
#         fused_drug   = self.drug_fusion_module(drug_emb_gnn, drug_emb_fp)
#         cell_emb     = self.cell_branch(
#             data.exp, data.mut, data.meth, data.path
#         )
#         out, _ = self.bilinear_classifier(fused_drug, cell_emb)
#         return out, fused_drug


# class GINConvNetMultiOmics(nn.Module):
#     def __init__(self, exp_dim, mut_dim, meth_dim, path_dim,
#                  drug_in_dim=DEFAULT_NUM_FEATURES_XD, drug_out_dim=DEFAULT_OUTPUT_DIM,
#                  dropout=DEFAULT_DROPOUT):
#         super().__init__()
#         dim = 32
#         self.dropout = nn.Dropout(dropout)
#         self.relu    = nn.ReLU()

#         nn1 = Sequential(Linear(drug_in_dim, dim), ReLU(), Linear(dim, dim))
#         self.conv1 = GINConv(nn1); self.bn1 = nn.BatchNorm1d(dim)
#         nn2 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
#         self.conv2 = GINConv(nn2); self.bn2 = nn.BatchNorm1d(dim)
#         nn3 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
#         self.conv3 = GINConv(nn3); self.bn3 = nn.BatchNorm1d(dim)
#         self.fc1_xd = Linear(dim, drug_out_dim)

#         self.drug_fingerprint_branch = DrugFingerprintBranch(
#             out_dim=drug_out_dim, dropout=dropout
#         )
#         self.drug_fusion_module = DrugFusionModule(input_dim=drug_out_dim)
#         self.cell_branch = MultiOmicsCellLineBranch(
#             exp_dim, mut_dim, meth_dim, path_dim,
#             output_dim=drug_out_dim, dropout=dropout
#         )
#         self.bilinear_classifier = BilinearFusionClassifier(
#             drug_dim=drug_out_dim,
#             cell_dim=4 * drug_out_dim,
#             mlp_in_dim=DEFAULT_OUTPUT_DIM,
#             mlp_hidden_dim=[512, 128],
#             ban_heads=3,
#             ban_dropout=0.5
#         )

#     def gnn_branch_forward(self, data):
#         x, edge_index, batch = data.x, data.edge_index, data.batch
#         x = self.relu(self.conv1(x, edge_index)); x = self.bn1(x)
#         x = self.relu(self.conv2(x, edge_index)); x = self.bn2(x)
#         x = self.relu(self.conv3(x, edge_index)); x = self.bn3(x)
#         x = gmp(x, batch)
#         x = self.relu(self.fc1_xd(x))
#         return self.dropout(x)

#     def forward(self, data):
#         drug_emb_gnn = self.gnn_branch_forward(data)
#         drug_emb_fp  = self.drug_fingerprint_branch(data)
#         fused_drug   = self.drug_fusion_module(drug_emb_gnn, drug_emb_fp)
#         cell_emb     = self.cell_branch(
#             data.exp, data.mut, data.meth, data.path
#         )
#         out, _ = self.bilinear_classifier(fused_drug, cell_emb)
#         return out, fused_drug


# class GATNetMultiOmics(nn.Module):
#     def __init__(self, exp_dim, mut_dim, meth_dim, path_dim,
#                  drug_in_dim=DEFAULT_NUM_FEATURES_XD, drug_out_dim=DEFAULT_OUTPUT_DIM,
#                  dropout=DEFAULT_DROPOUT):
#         super().__init__()
#         self.dropout_rate = dropout
#         self.gcn1 = GATConv(drug_in_dim, drug_in_dim, heads=10, dropout=dropout)
#         self.gcn2 = GATConv(drug_in_dim * 10, drug_out_dim, dropout=dropout)
#         self.gcn3 = GATConv(drug_out_dim, drug_out_dim, dropout=dropout)
#         self.fc_g1 = nn.Linear(drug_out_dim, drug_out_dim)

#         self.drug_fingerprint_branch = DrugFingerprintBranch(
#             out_dim=drug_out_dim, dropout=dropout
#         )
#         self.drug_fusion_module = DrugFusionModule(input_dim=drug_out_dim)
#         self.cell_branch = MultiOmicsCellLineBranch(
#             exp_dim, mut_dim, meth_dim, path_dim,
#             output_dim=drug_out_dim, dropout=dropout
#         )
#         self.bilinear_classifier = BilinearFusionClassifier(
#             drug_dim=drug_out_dim,
#             cell_dim=4 * drug_out_dim,
#             mlp_in_dim=DEFAULT_OUTPUT_DIM,
#             mlp_hidden_dim=[512, 128],
#             ban_heads=3,
#             ban_dropout=0.5
#         )

#     def gnn_branch_forward(self, data):
#         x, edge_index, batch = data.x, data.edge_index, data.batch
#         x = F.dropout(x, p=self.dropout_rate, training=self.training)
#         x = F.relu(self.gcn1(x, edge_index))
#         x = F.dropout(x, p=self.dropout_rate, training=self.training)
#         x = F.relu(self.gcn2(x, edge_index))
#         x = F.relu(self.gcn3(x, edge_index))
#         x = gmp(x, batch)
#         x = self.fc_g1(x)
#         x = F.relu(x)
#         return x

#     def forward(self, data):
#         drug_emb_gnn = self.gnn_branch_forward(data)
#         drug_emb_fp  = self.drug_fingerprint_branch(data)
#         fused_drug   = self.drug_fusion_module(drug_emb_gnn, drug_emb_fp)
#         cell_emb     = self.cell_branch(
#             data.exp, data.mut, data.meth, data.path
#         )
#         out, _ = self.bilinear_classifier(fused_drug, cell_emb)
#         return out, fused_drug


# class GINConvNetTransformerMultiOmics(nn.Module):
#     def __init__(self, exp_dim, mut_dim, meth_dim, path_dim,
#                  drug_in_dim=DEFAULT_NUM_FEATURES_XD, drug_out_dim=DEFAULT_OUTPUT_DIM,
#                  dropout=DEFAULT_DROPOUT):
#         super().__init__()
#         dim = 96
#         self.dropout = nn.Dropout(dropout)
#         self.relu    = nn.ReLU()

#         nn1 = Sequential(Linear(drug_in_dim, dim), ReLU(), Linear(dim, dim))
#         self.conv1 = GINConv(nn1); self.bn1 = nn.BatchNorm1d(dim)
#         self.encoder_layer = nn.TransformerEncoderLayer(
#             d_model=dim, nhead=2, dropout=dropout, batch_first=True
#         )
#         self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=1)
#         nn2 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
#         self.conv2 = GINConv(nn2); self.bn2 = nn.BatchNorm1d(dim)
#         self.fc1_xd = Linear(dim, drug_out_dim)

#         self.drug_fingerprint_branch = DrugFingerprintBranch(
#             out_dim=drug_out_dim, dropout=dropout
#         )
#         self.drug_fusion_module = DrugFusionModule(input_dim=drug_out_dim)
#         self.cell_branch = MultiOmicsCellLineBranch(
#             exp_dim, mut_dim, meth_dim, path_dim,
#             output_dim=drug_out_dim, dropout=dropout
#         )
#         self.bilinear_classifier = BilinearFusionClassifier(
#             drug_dim=drug_out_dim,
#             cell_dim=4 * drug_out_dim,
#             mlp_in_dim=DEFAULT_OUTPUT_DIM,
#             mlp_hidden_dim=[512, 128],
#             ban_heads=3,
#             ban_dropout=0.5
#         )

#     def gnn_branch_forward(self, data):
#         x, edge_index, batch = data.x, data.edge_index, data.batch
#         x = F.relu(self.conv1(x, edge_index)); x = self.bn1(x)
#         x = x.unsqueeze(1)
#         x = self.transformer(x)
#         x = x.squeeze(1)
#         x = F.relu(self.conv2(x, edge_index)); x = self.bn2(x)
#         x = gmp(x, batch)
#         x = F.relu(self.fc1_xd(x))
#         x = F.dropout(x, p=0.2, training=self.training)
#         return x

#     def forward(self, data):
#         drug_emb_gnn = self.gnn_branch_forward(data)
#         drug_emb_fp  = self.drug_fingerprint_branch(data)
#         fused_drug   = self.drug_fusion_module(drug_emb_gnn, drug_emb_fp)
#         cell_emb     = self.cell_branch(
#             data.exp, data.mut, data.meth, data.path
#         )
#         out, _ = self.bilinear_classifier(fused_drug, cell_emb)
#         return out, fused_drug






















import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, GINConv, global_add_pool as gmp
from torch.nn import Sequential, Linear, ReLU

from models.drug_fingerprint_branch import DrugFingerprintBranch
from models.drug_fusion import DrugFusionModule
from models.cell_branch import MultiOmicsCellLineBranch
from models.fusion import BilinearFusionClassifier
from config import DEFAULT_NUM_FEATURES_XD, DEFAULT_OUTPUT_DIM, DEFAULT_DROPOUT


class GCNNetMultiOmics(nn.Module):
    def __init__(self, exp_dim, mut_dim, meth_dim, path_dim,
                 drug_in_dim=DEFAULT_NUM_FEATURES_XD, drug_out_dim=DEFAULT_OUTPUT_DIM,
                 dropout=DEFAULT_DROPOUT):
        super().__init__()
        # GNN sub-branch
        self.conv1 = GCNConv(drug_in_dim, drug_in_dim)
        self.conv2 = GCNConv(drug_in_dim, drug_in_dim * 2)
        self.conv3 = GCNConv(drug_in_dim * 2, drug_in_dim * 4)
        self.fc_g1 = nn.Linear(drug_in_dim * 4, 1024)
        self.fc_g2 = nn.Linear(1024, drug_out_dim)
        self.relu  = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        # Fingerprint branch
        self.drug_fingerprint_branch = DrugFingerprintBranch(
            out_dim=drug_out_dim, dropout=dropout
        )

        # Fusion modules
        self.drug_fusion_module = DrugFusionModule(input_dim=drug_out_dim)
        self.cell_branch = MultiOmicsCellLineBranch(
            exp_dim, mut_dim, meth_dim, path_dim,
            output_dim=drug_out_dim, dropout=dropout
        )

        # Bilinear fusion classifier
        self.bilinear_classifier = BilinearFusionClassifier(
            drug_dim=drug_out_dim,
            cell_dim=4 * drug_out_dim,
            mlp_in_dim=DEFAULT_OUTPUT_DIM,
            mlp_hidden_dim=[512, 128],
            ban_heads=3,
            ban_dropout=0.5
        )

    def gnn_branch_forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.relu(self.conv1(x, edge_index))
        x = self.relu(self.conv2(x, edge_index))
        x = self.relu(self.conv3(x, edge_index))
        x = gmp(x, batch)
        x = self.relu(self.fc_g1(x))
        return self.fc_g2(x)

    def forward(self, data):
        drug_emb_gnn = self.gnn_branch_forward(data)
        drug_emb_fp  = self.drug_fingerprint_branch(data)
        fused_drug   = self.drug_fusion_module(drug_emb_gnn, drug_emb_fp)
        cell_emb     = self.cell_branch(
            data.exp, data.mut, data.meth, data.path
        )
        pred, fusion_vec, _ = self.bilinear_classifier(fused_drug, cell_emb)
        return pred, fusion_vec


class GINConvNetMultiOmics(nn.Module):
    def __init__(self, exp_dim, mut_dim, meth_dim, path_dim,
                 drug_in_dim=DEFAULT_NUM_FEATURES_XD, drug_out_dim=DEFAULT_OUTPUT_DIM,
                 dropout=DEFAULT_DROPOUT):
        super().__init__()
        dim = 32
        self.dropout = nn.Dropout(dropout)
        self.relu    = nn.ReLU()

        nn1 = Sequential(Linear(drug_in_dim, dim), ReLU(), Linear(dim, dim))
        self.conv1 = GINConv(nn1); self.bn1 = nn.BatchNorm1d(dim)
        nn2 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
        self.conv2 = GINConv(nn2); self.bn2 = nn.BatchNorm1d(dim)
        nn3 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
        self.conv3 = GINConv(nn3); self.bn3 = nn.BatchNorm1d(dim)
        self.fc1_xd = Linear(dim, drug_out_dim)

        self.drug_fingerprint_branch = DrugFingerprintBranch(
            out_dim=drug_out_dim, dropout=dropout
        )
        self.drug_fusion_module = DrugFusionModule(input_dim=drug_out_dim)
        self.cell_branch = MultiOmicsCellLineBranch(
            exp_dim, mut_dim, meth_dim, path_dim,
            output_dim=drug_out_dim, dropout=dropout
        )
        self.bilinear_classifier = BilinearFusionClassifier(
            drug_dim=drug_out_dim,
            cell_dim=4 * drug_out_dim,
            mlp_in_dim=DEFAULT_OUTPUT_DIM,
            mlp_hidden_dim=[512, 128],
            ban_heads=3,
            ban_dropout=0.5
        )

    def gnn_branch_forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.relu(self.conv1(x, edge_index)); x = self.bn1(x)
        x = self.relu(self.conv2(x, edge_index)); x = self.bn2(x)
        x = self.relu(self.conv3(x, edge_index)); x = self.bn3(x)
        x = gmp(x, batch)
        x = self.relu(self.fc1_xd(x))
        return self.dropout(x)

    def forward(self, data):
        drug_emb_gnn = self.gnn_branch_forward(data)
        drug_emb_fp  = self.drug_fingerprint_branch(data)
        fused_drug   = self.drug_fusion_module(drug_emb_gnn, drug_emb_fp)
        cell_emb     = self.cell_branch(
            data.exp, data.mut, data.meth, data.path
        )
        pred, fusion_vec, _ = self.bilinear_classifier(fused_drug, cell_emb)
        return pred, fusion_vec


class GATNetMultiOmics(nn.Module):
    def __init__(self, exp_dim, mut_dim, meth_dim, path_dim,
                 drug_in_dim=DEFAULT_NUM_FEATURES_XD, drug_out_dim=DEFAULT_OUTPUT_DIM,
                 dropout=DEFAULT_DROPOUT):
        super().__init__()
        self.dropout_rate = dropout
        self.gcn1 = GATConv(drug_in_dim, drug_in_dim, heads=10, dropout=dropout)
        self.gcn2 = GATConv(drug_in_dim * 10, drug_out_dim, dropout=dropout)
        self.gcn3 = GATConv(drug_out_dim, drug_out_dim, dropout=dropout)
        self.fc_g1 = nn.Linear(drug_out_dim, drug_out_dim)

        self.drug_fingerprint_branch = DrugFingerprintBranch(
            out_dim=drug_out_dim, dropout=dropout
        )
        self.drug_fusion_module = DrugFusionModule(input_dim=drug_out_dim)
        self.cell_branch = MultiOmicsCellLineBranch(
            exp_dim, mut_dim, meth_dim, path_dim,
            output_dim=drug_out_dim, dropout=dropout
        )
        self.bilinear_classifier = BilinearFusionClassifier(
            drug_dim=drug_out_dim,
            cell_dim=4 * drug_out_dim,
            mlp_in_dim=DEFAULT_OUTPUT_DIM,
            mlp_hidden_dim=[512, 128],
            ban_heads=3,
            ban_dropout=0.5
        )

    def gnn_branch_forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = F.relu(self.gcn1(x, edge_index))
        x = F.dropout(x, p=self.dropout_rate, training=self.training)
        x = F.relu(self.gcn2(x, edge_index))
        x = F.relu(self.gcn3(x, edge_index))
        x = gmp(x, batch)
        x = self.fc_g1(x)
        x = F.relu(x)
        return x

    def forward(self, data):
        drug_emb_gnn = self.gnn_branch_forward(data)
        drug_emb_fp  = self.drug_fingerprint_branch(data)
        fused_drug   = self.drug_fusion_module(drug_emb_gnn, drug_emb_fp)
        cell_emb     = self.cell_branch(
            data.exp, data.mut, data.meth, data.path
        )
        pred, fusion_vec, _ = self.bilinear_classifier(fused_drug, cell_emb)
        return pred, fusion_vec


class GINConvNetTransformerMultiOmics(nn.Module):
    def __init__(self, exp_dim, mut_dim, meth_dim, path_dim,
                 drug_in_dim=DEFAULT_NUM_FEATURES_XD, drug_out_dim=DEFAULT_OUTPUT_DIM,
                 dropout=DEFAULT_DROPOUT):
        super().__init__()
        dim = 96
        self.dropout = nn.Dropout(dropout)
        self.relu    = nn.ReLU()

        nn1 = Sequential(Linear(drug_in_dim, dim), ReLU(), Linear(dim, dim))
        self.conv1 = GINConv(nn1); self.bn1 = nn.BatchNorm1d(dim)
        self.encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim, nhead=2, dropout=dropout, batch_first=True
        )
        self.transformer = nn.TransformerEncoder(self.encoder_layer, num_layers=1)
        nn2 = Sequential(Linear(dim, dim), ReLU(), Linear(dim, dim))
        self.conv2 = GINConv(nn2); self.bn2 = nn.BatchNorm1d(dim)
        self.fc1_xd = Linear(dim, drug_out_dim)

        self.drug_fingerprint_branch = DrugFingerprintBranch(
            out_dim=drug_out_dim, dropout=dropout
        )
        self.drug_fusion_module = DrugFusionModule(input_dim=drug_out_dim)
        self.cell_branch = MultiOmicsCellLineBranch(
            exp_dim, mut_dim, meth_dim, path_dim,
            output_dim=drug_out_dim, dropout=dropout
        )
        self.bilinear_classifier = BilinearFusionClassifier(
            drug_dim=drug_out_dim,
            cell_dim=4 * drug_out_dim,
            mlp_in_dim=DEFAULT_OUTPUT_DIM,
            mlp_hidden_dim=[512, 128],
            ban_heads=3,
            ban_dropout=0.5
        )

    def gnn_branch_forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = F.relu(self.conv1(x, edge_index)); x = self.bn1(x)
        x = x.unsqueeze(1)
        x = self.transformer(x)
        x = x.squeeze(1)
        x = F.relu(self.conv2(x, edge_index)); x = self.bn2(x)
        x = gmp(x, batch)
        x = F.relu(self.fc1_xd(x))
        x = F.dropout(x, p=0.2, training=self.training)
        return x

    def forward(self, data):
        drug_emb_gnn = self.gnn_branch_forward(data)
        drug_emb_fp  = self.drug_fingerprint_branch(data)
        fused_drug   = self.drug_fusion_module(drug_emb_gnn, drug_emb_fp)
        cell_emb     = self.cell_branch(
            data.exp, data.mut, data.meth, data.path
        )
        pred, fusion_vec, _ = self.bilinear_classifier(fused_drug, cell_emb)
        return pred, fusion_vec
