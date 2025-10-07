# main.py

import os
import argparse
import logging
import numpy as np
import torch
import pandas as pd
from prettytable import PrettyTable
from torch_geometric.loader import DataLoader

from config import (
    DATA_FOLDER,
    DEFAULT_NUM_EPOCHS, DEFAULT_LEARNING_RATE,
    DEFAULT_TRAIN_BATCH, DEFAULT_VAL_BATCH, DEFAULT_TEST_BATCH,
    EXP_DIM, MUT_DIM, METH_DIM, PATH_DIM,
    FUSION_ATTENTION_TYPE,
    HARD_SAMPLE_MODE, HARD_SAMPLE_WEIGHT_FACTOR
)
from data.preprocessing import build_multiomics_dataset, load_multiomics_data, load_drug_smile_custom, load_ic50
from data.dataset import MultiOmicsDataset, MultiOmicsData
from trainer import TrainerMultiOmics
from utils.plotting import draw_loss, draw_pearson
from utils.collate_fn import custom_collate

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


# near top of main.py
from torch_geometric.data import Batch










def export_all_predictions(model, device, export_path):
    import pandas as pd
    from data.preprocessing import load_multiomics_data, load_drug_smile_custom, load_ic50
    from data.dataset import MultiOmicsData

    exp_df, mut_df, meth_df, path_df = load_multiomics_data()
    drug_dict, drug_smile, smile_graph = load_drug_smile_custom()
    pair_list = load_ic50()

    records = []
    model.eval()

    for cell, drug, _ in pair_list:
        if drug not in drug_dict or cell not in exp_df.index:
            continue

        # build the single-sample Data
        smiles_str = drug_smile[drug_dict[drug]]

        c_size, feats, edge_idx = smile_graph[smiles_str]

        if len(edge_idx) == 0:                      # <- handle molecules with no bonds
            ei = torch.empty((2, 0), dtype=torch.long)
        else:
            ei = torch.tensor(edge_idx, dtype=torch.long).t().contiguous()

        data = MultiOmicsData(
            x=torch.tensor(feats, dtype=torch.float32),
            edge_index=ei,
            y=torch.FloatTensor([0.0])
        )
        
        data.exp     = torch.FloatTensor(exp_df.loc[cell].values).unsqueeze(0)
        data.mut     = torch.FloatTensor(mut_df.loc[cell].values).unsqueeze(0)
        data.meth    = torch.FloatTensor(meth_df.loc[cell].values).unsqueeze(0)
        data.path    = torch.FloatTensor(path_df.loc[cell].values).unsqueeze(0)
        data.drug_id = drug
        data.cell_id = cell

        # **Wrap into a batch of size 1:**
        batch = Batch.from_data_list([data])
        batch.drug_id = [drug]
        batch.cell_id = [cell]
        batch = batch.to(device)

        # forward pass
        with torch.no_grad():
            pred, _ = model(batch)

        records.append({
            'cell':            cell,
            'drug':            drug,
            'predicted_ic50':  pred.item()
        })

    # create DataFrame and pivot
    df = pd.DataFrame(records)
    df_wide = df.pivot(index='cell', columns='drug', values='predicted_ic50')

    os.makedirs(os.path.dirname(export_path), exist_ok=True)
    df_wide.to_csv(export_path)
    logging.info("Exported all predictions to %s", export_path)













def main():
    parser = argparse.ArgumentParser(description='Train & export drug response model')
    parser.add_argument('--train', action='store_true', help='Run training pipeline')
    parser.add_argument('--train_all', type=int, default=0, help='Train all model variants')
    parser.add_argument('--model', type=int, default=0, help='Which model to train: 0=GCN,1=GIN,2=GAT,3=Transformer')
    parser.add_argument('--num_epoch', type=int, default=DEFAULT_NUM_EPOCHS)
    parser.add_argument('--lr', type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument('--train_id', type=str, default="01")
    parser.add_argument('--hard_sample_mode', choices=['none','ignore','weight'],
                        default=None, help='How to handle hard samples')
    parser.add_argument('--hard_sample_weight', type=float, default=None,
                        help='Upsampling weight if hard_sample_mode=weight')
    parser.add_argument('--export_csv', action='store_true',
                        help='After training, export all predictions to CSV')
    parser.add_argument('--export_path', type=str, default=None,
                        help='Where to save the exported CSV (if --export_csv)')

    args = parser.parse_args()

    # decide hard-sample defaults
    if args.hard_sample_mode is None:
        args.hard_sample_mode = HARD_SAMPLE_MODE
    if args.hard_sample_weight is None:
        args.hard_sample_weight = HARD_SAMPLE_WEIGHT_FACTOR

    # setup export path
    if args.export_path is None:
        args.export_path = os.path.join("output", args.train_id, "all_predictions.csv")

    model_choices = {
        0: "GCNNetMultiOmics",
        1: "GINConvNetMultiOmics",
        2: "GATNetMultiOmics",
        3: "GINConvNetTransformerMultiOmics"
    }

    if args.train:
        logging.info("Building multi-omics datasets...")
        build_multiomics_dataset()

        train_data = MultiOmicsDataset(root=DATA_FOLDER, dataset="multiomics_train")
        val_data   = MultiOmicsDataset(root=DATA_FOLDER, dataset="multiomics_val")
        test_data  = MultiOmicsDataset(root=DATA_FOLDER, dataset="multiomics_test")

        train_loader = DataLoader(train_data, batch_size=DEFAULT_TRAIN_BATCH,
                                  shuffle=True,  collate_fn=custom_collate)
        val_loader   = DataLoader(val_data,   batch_size=DEFAULT_VAL_BATCH,
                                  shuffle=False, collate_fn=custom_collate)
        test_loader  = DataLoader(test_data,  batch_size=DEFAULT_TEST_BATCH,
                                  shuffle=False, collate_fn=custom_collate)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logging.info("Using device: %s", device)

        out_base = os.path.join("output", args.train_id)
        os.makedirs(out_base, exist_ok=True)

        from models.drug_gnn import (
            GCNNetMultiOmics, GINConvNetMultiOmics,
            GATNetMultiOmics, GINConvNetTransformerMultiOmics
        )
        cls_map = {
            0: GCNNetMultiOmics,
            1: GINConvNetMultiOmics,
            2: GATNetMultiOmics,
            3: GINConvNetTransformerMultiOmics
        }

        to_iter = cls_map.items() if args.train_all else [(args.model, cls_map[args.model])]

        results = []
        for idx, ModelCls in to_iter:
            model_dir = os.path.join(out_base, ModelCls.__name__)
            os.makedirs(model_dir, exist_ok=True)

            logging.info("Training %s → %s", ModelCls.__name__, model_dir)
            model = ModelCls(EXP_DIM, MUT_DIM, METH_DIM, PATH_DIM).to(device)

            trainer = TrainerMultiOmics(
                model, train_loader, val_loader, test_loader,
                device, lr=args.lr,
                hard_sample_mode=args.hard_sample_mode,
                hard_sample_weight=args.hard_sample_weight,
                output_dir=model_dir
            )

            history, test_metrics = trainer.run(epochs=args.num_epoch)

            # record results...
            best = min(history, key=lambda x: x[2])  # (epoch, train_loss, val_mse,...)
            results.append({
                'Model':       ModelCls.__name__,
                'BestEpoch':   best[0],
                'TrainLoss':   best[1],
                'ValMSE':      best[2],
                'ValRMSE':     best[3],
                'ValMAE':      best[4],
                'ValR2':       best[5],
                'ValPCC':      best[6],
                'ValSCC':      best[7],
                'TestMSE':     test_metrics[0],
                'TestRMSE':    test_metrics[1],
                'TestMAE':     test_metrics[2],
                'TestR2':      test_metrics[3],
                'TestPCC':     test_metrics[4],
                'TestSCC':     test_metrics[5]
            })

            # plots
            loss_vals    = [h[1] for h in history]
            val_mse_vals = [h[2] for h in history]
            pcc_vals     = [h[6] for h in history]
            draw_loss(loss_vals, val_mse_vals, os.path.join(model_dir, "loss.png"))
            draw_pearson(pcc_vals, os.path.join(model_dir, "pcc.png"))

        # pretty-print table
        table = PrettyTable()
        cols = ["Model","BestEpoch","TrainLoss","ValMSE","ValRMSE","ValMAE","ValR2","ValPCC","ValSCC",
                "TestMSE","TestRMSE","TestMAE","TestR2","TestPCC","TestSCC"]
        table.field_names = cols
        for r in results:
            table.add_row([r[c] if isinstance(r[c], str) else f"{r[c]:.4f}" for c in cols])
        logging.info("\n%s", table)

        # export if desired: use the LAST model trained
        if args.export_csv:
            export_all_predictions(model, device, args.export_path)

    else:
        logging.info("No --train flag; exiting.")

if __name__ == "__main__":
    main()