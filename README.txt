# Drug Response Prediction (DRP)

A multimodal deep learning framework integrating graph-based drug representations and multi-omics cellular profiles for drug response prediction.  
This project supports various GNN architectures (GCN, GIN, GAT, Transformer) and includes an optional ensemble step using XGBoost for performance boosting.

---

## Directory Structure

project_root/
├── config.py                     # Configuration: paths, hyperparameters, constants.
├── main.py                       # Main entry point; handles argument parsing and training.
├── trainer.py                    # Trainer class with training, evaluation, and early stopping.
├── ensemble_preprocess.py        # Converts model predictions to tabular data for ensemble training.
├── ensemble_model.py             # Trains an XGBoost ensemble model using fusion outputs.
│
├── models/
│   ├── __init__.py               # (Optional) Makes 'models' a package.
│   ├── cell_branch.py            # MultiOmicsCellLineBranch definition for cell omics.
│   ├── mlp.py                    # MLP class for use in fusion modules.
│   ├── fusion.py                 # Fusion components (BANLayer, FCNet, BilinearFusionClassifier).
│   └── drug_gnn.py               # Drug branch GNN models (GCN, GIN, GAT, Transformer).
│
├── data/
│   ├── __init__.py               # (Optional) Makes 'data' a package.
│   ├── dataset.py                # Dataset classes (MultiOmicsData, MultiOmicsDataset).
│   └── preprocessing.py          # Functions to load CSVs, build SMILES graphs, and create datasets.
│
├── utils/
│   ├── __init__.py               # (Optional) Makes 'utils' a package.
│   ├── metrics.py                # Evaluation metrics (RMSE, MSE, Pearson, etc.).
│   └── plotting.py               # Plotting functions for loss and correlation charts.
│
└── input/                        # Folder containing input CSV files.
    ├── geo_expression_cosmic.csv
    ├── geo_mutation_cosmic.csv
    ├── geo_methylation_cosmic.csv
    ├── pathway_cosmic.csv
    ├── GDSC2_IC50.csv
    └── filtered_drug_info.csv

---

## Training Instructions

### 1. Setup Environment
- Create a Python virtual environment.  
- Install all required dependencies (e.g., `torch`, `torch-geometric`, `rdkit`, `pandas`, `networkx`, `matplotlib`, `prettytable`, `xgboost`).
- Ensure your `input/` folder contains all required CSV files as specified in `config.py`.

---

### 2. Configure Settings
- Open `config.py` to modify paths, hyperparameters (learning rate, batch size, epochs), and omics dimensions if necessary.

---

### 3. Preprocess Data
- The preprocessing pipeline is handled automatically by functions in `data/preprocessing.py`.  
- These functions load CSVs, convert SMILES strings into molecular graph representations, and generate train/validation/test splits.
- To run the project with the independent dataset, first extract the dataset and place the unzipped folder inside the input directory.
---

### 4. Run Training
Open a terminal in the project root and execute:

```bash
!python main.py --num_epoch 200 --train --train_id 03

