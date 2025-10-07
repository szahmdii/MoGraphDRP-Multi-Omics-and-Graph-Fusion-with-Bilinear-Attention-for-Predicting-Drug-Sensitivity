# config.py

import os

# ----------------------------
# Data Paths
# ----------------------------
DATA_FOLDER = "input"

CELL_EXP_CSV = os.path.join(DATA_FOLDER, "geo_expression_cosmic.csv")
CELL_MUT_CSV = os.path.join(DATA_FOLDER, "geo_mutation_cosmic.csv")
CELL_METH_CSV = os.path.join(DATA_FOLDER, "geo_methylation_cosmic.csv")
CELL_PATH_CSV = os.path.join(DATA_FOLDER, "pathway_cosmic.csv")
GDSC2_IC50_CSV = os.path.join(DATA_FOLDER, "GDSC2_IC50.csv")
DRUG_SMILE_CSV = os.path.join(DATA_FOLDER, "filtered_drug_info.csv")

PREPROCESSED_DIR = os.path.join(DATA_FOLDER, "processed")
DRUG_FINGERPRINT_MORGAN = os.path.join(DATA_FOLDER, "morgan_encoding.pkl")
DRUG_FINGERPRINT_ESPF   = os.path.join(DATA_FOLDER, "espf_encoding.pkl")
DRUG_FINGERPRINT_PUBCHEM= os.path.join(DATA_FOLDER, "pubchem_encoding.pkl")

# ----------------------------
# Hyperparameters
# ----------------------------
DEFAULT_NUM_FEATURES_XD = 78
DEFAULT_OUTPUT_DIM     = 128
DEFAULT_DROPOUT        = 0.4
DEFAULT_LEARNING_RATE  = 1e-4
DEFAULT_NUM_EPOCHS     = 200
DEFAULT_TRAIN_BATCH    = 128
DEFAULT_VAL_BATCH      = 128
DEFAULT_TEST_BATCH     = 128
DEFAULT_LOG_INTERVAL   = 20
DEFAULT_PATIENCE       = 200

# AE (not yet used)
AE_RECON_WEIGHT = 0.1
AE_LATENT_DIM   = 128

# ----------------------------
# Fingerprint settings
# ----------------------------
FINGERPRINT_TYPE = "all"
FINGERPRINT_WEIGHTS = {
    "morgan":   1.0, #0.3568,
    "espf":     1.0, #0.3253,
    "pubchem":  1.0, #0.3179
}

# ----------------------------
# Omics Dimensions
# ----------------------------
EXP_DIM  = 714
MUT_DIM  = 715
METH_DIM = 603
PATH_DIM = 1283

# ----------------------------
# Fusion Attention Settings
# ----------------------------
# Options: "simple" or "cross"
FUSION_ATTENTION_TYPE = "simple"
CROSS_ATT_HEADS       = 4
CROSS_ATT_DROPOUT     = 0.1

# ----------------------------
# Hard-Sample Handling
# ----------------------------
# Modes: "none", "ignore", "weight"
HARD_SAMPLE_MODE         = "none"
HARD_SAMPLE_STD_FACTOR   = 2.0
HARD_SAMPLE_WEIGHT_FACTOR= 2.0