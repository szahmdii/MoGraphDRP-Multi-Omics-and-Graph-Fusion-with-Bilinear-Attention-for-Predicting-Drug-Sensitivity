# data/preprocessing.py

"""
Module for data loading and preprocessing.
Includes functions for loading omics data, IC50 labels, drug SMILES,
and constructing graph representations from SMILES.
"""

import os
import pandas as pd
import numpy as np
import csv
import networkx as nx
from rdkit import Chem
import logging
from config import (
    CELL_EXP_CSV, CELL_MUT_CSV, CELL_METH_CSV, CELL_PATH_CSV,
    GDSC2_IC50_CSV, DRUG_SMILE_CSV, DATA_FOLDER
)


def load_multiomics_data():
    exp_df = pd.read_csv(CELL_EXP_CSV, index_col=0)
    logging.info("Loaded Expression data with %d entries.", len(exp_df))
    mut_df = pd.read_csv(CELL_MUT_CSV, index_col=0)
    meth_df = pd.read_csv(CELL_METH_CSV, index_col=0)
    path_df = pd.read_csv(CELL_PATH_CSV, index_col=0)
    return exp_df, mut_df, meth_df, path_df


def load_ic50():
    df = pd.read_csv(GDSC2_IC50_CSV, index_col=0)
    logging.info("IC50 DataFrame shape: %s", df.shape)
    pair_list = []
    for cell in df.index:
        for drug in df.columns:
            val = df.loc[cell, drug]
            if not np.isnan(val):
                pair_list.append((cell, drug, val))
    return pair_list


def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception("Input {} not in allowable set {}".format(x, allowable_set))
    return [x == s for s in allowable_set]


def one_of_k_encoding_unk(x, allowable_set):
    if x not in allowable_set:
        x = allowable_set[-1]
    return [x == s for s in allowable_set]


def atom_features(atom):
    return np.array(
        one_of_k_encoding_unk(atom.GetSymbol(),
                              ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg',
                               'Na', 'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl',
                               'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H',
                               'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr',
                               'Pt', 'Hg', 'Pb', 'Unknown']) +
        one_of_k_encoding(atom.GetDegree(), list(range(11))) +
        one_of_k_encoding_unk(atom.GetTotalNumHs(), list(range(11))) +
        one_of_k_encoding_unk(atom.GetImplicitValence(), list(range(11))) +
        [atom.GetIsAromatic()]
    )


def smile_to_graph(smile):
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        raise ValueError(f"Failed parsing SMILES: {smile}")
    c_size = mol.GetNumAtoms()
    features = []
    for atom in mol.GetAtoms():
        feat = atom_features(atom)
        features.append(feat / np.sum(feat))
    edges = []
    for bond in mol.GetBonds():
        edges.append([bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()])
    g = nx.Graph(edges).to_directed()
    edge_index = list(g.edges)
    return c_size, features, edge_index


def load_drug_smile_custom():
    drug_dict = {}
    drug_smile = []
    with open(DRUG_SMILE_CSV, "r") as f:
        reader = csv.reader(f)
        header = next(reader)
        for row in reader:
            drug_id = row[1]  # pubchem_id
            smile_str = row[5]  # canonical SMILES
            if drug_id not in drug_dict:
                index = len(drug_dict)
                drug_dict[drug_id] = index
                drug_smile.append(smile_str)
    smile_graph = {}
    for smile in drug_smile:
        try:
            c_size, features, edge_idx = smile_to_graph(smile)
            smile_graph[smile] = (c_size, features, edge_idx)
        except Exception as e:
            logging.error("Error processing SMILES %s: %s", smile, e)
    return drug_dict, drug_smile, smile_graph


def build_multiomics_dataset():
    from data.dataset import MultiOmicsDataset

    exp_df, mut_df, meth_df, path_df = load_multiomics_data()
    drug_dict, drug_smile, smile_graph = load_drug_smile_custom()
    pair_list = load_ic50()
    logging.info("Total number of drug-cell pairs: %d", len(pair_list))

    xd, x_exp, x_mut, x_meth, x_path, y, drug_ids, cell_ids = [], [], [], [], [], [], [], []

    for (cell, drug, ic50) in pair_list:
        if drug not in drug_dict or cell not in exp_df.index:
            continue
        idx = drug_dict[drug]
        xd.append(drug_smile[idx])
        x_exp.append(exp_df.loc[cell].values)
        x_mut.append(mut_df.loc[cell].values)
        x_meth.append(meth_df.loc[cell].values)
        x_path.append(path_df.loc[cell].values)
        y.append(ic50)
        drug_ids.append(drug)
        cell_ids.append(cell)

    logging.info("Total samples after filtering: %d", len(xd))

    indices = np.arange(len(xd))
    np.random.shuffle(indices)
    train_size = int(0.8 * len(indices))
    val_size   = int(0.1 * len(indices))

    train_idx = indices[:train_size]
    val_idx   = indices[train_size:train_size + val_size]
    test_idx  = indices[train_size + val_size:]

    def subset(lst, idxs):
        return [lst[i] for i in idxs]

    splits = {}
    for name, idxs in zip(
        ["train", "val", "test"], [train_idx, val_idx, test_idx]
    ):
        splits[name] = {
            'xd':         subset(xd, idxs),
            'x_exp':      subset(x_exp, idxs),
            'x_mut':      subset(x_mut, idxs),
            'x_meth':     subset(x_meth, idxs),
            'x_path':     subset(x_path, idxs),
            'y':          subset(y, idxs),
            'drug_ids':   subset(drug_ids, idxs),
            'cell_ids':   subset(cell_ids, idxs),
        }

    # Create datasets
    train_data = MultiOmicsDataset(
        root=DATA_FOLDER, dataset="multiomics_train",
        xd=splits['train']['xd'],
        x_exp=splits['train']['x_exp'],
        x_mut=splits['train']['x_mut'],
        x_meth=splits['train']['x_meth'],
        x_path=splits['train']['x_path'],
        y=splits['train']['y'],
        smile_graph=smile_graph,
        drug_ids=splits['train']['drug_ids'],
        cell_ids=splits['train']['cell_ids']
    )
    val_data = MultiOmicsDataset(
        root=DATA_FOLDER, dataset="multiomics_val",
        xd=splits['val']['xd'],
        x_exp=splits['val']['x_exp'],
        x_mut=splits['val']['x_mut'],
        x_meth=splits['val']['x_meth'],
        x_path=splits['val']['x_path'],
        y=splits['val']['y'],
        smile_graph=smile_graph,
        drug_ids=splits['val']['drug_ids'],
        cell_ids=splits['val']['cell_ids']
    )
    test_data = MultiOmicsDataset(
        root=DATA_FOLDER, dataset="multiomics_test",
        xd=splits['test']['xd'],
        x_exp=splits['test']['x_exp'],
        x_mut=splits['test']['x_mut'],
        x_meth=splits['test']['x_meth'],
        x_path=splits['test']['x_path'],
        y=splits['test']['y'],
        smile_graph=smile_graph,
        drug_ids=splits['test']['drug_ids'],
        cell_ids=splits['test']['cell_ids']
    )

    logging.info(
        "Train size: %d, Val size: %d, Test size: %d",
        len(train_data), len(val_data), len(test_data)
    )