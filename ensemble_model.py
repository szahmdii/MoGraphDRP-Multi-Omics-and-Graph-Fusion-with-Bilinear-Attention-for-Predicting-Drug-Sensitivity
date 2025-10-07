# import pandas as pd
# import xgboost as xgb
# from sklearn.model_selection import train_test_split, GridSearchCV
# from sklearn.metrics import mean_squared_error, r2_score


# def run(train_id):
#     # Load your merged dataset

#     df = pd.read_csv(f"./output/{train_id}/ensemble_training_data.csv")

#     feature_cols = ['predicted_ic50'] + [f"f{i}" for i in range(128)]
#     X = df[feature_cols]
#     y = df['true_ic50']

#     X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
#     X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.1765, random_state=42)

#     dtrain = xgb.DMatrix(X_train, label=y_train)
#     dval = xgb.DMatrix(X_val, label=y_val)
#     dtest = xgb.DMatrix(X_test, label=y_test)

#     params = {
#         'objective': 'reg:squarederror',
#         'max_depth': 6,
#         'eta': 0.05,
#         'subsample': 0.8,
#         'colsample_bytree': 0.8,
#         'eval_metric': 'rmse',
#         'seed': 42
#     }

#     evallist = [(dtrain, 'train'), (dval, 'eval')]

#     bst = xgb.train(
#         params,
#         dtrain,
#         num_boost_round=500,
#         evals=evallist,
#         early_stopping_rounds=20,
#         verbose_eval=True
#     )

#     # Predict and evaluate on test set
#     y_pred = bst.predict(dtest)
#     test_mse = mean_squared_error(y_test, y_pred)
#     test_r2 = r2_score(y_test, y_pred)

#     print(f"Test MSE: {test_mse:.4f}")
#     print(f"Test R2: {test_r2:.4f}")

#     # Save the trained ensemble model for future use
#     bst.save_model(f"./output/{train_id}/xgb_ensemble_model.json")

# # To load later:
# # loaded_model = xgb.XGBRegressor()
# # loaded_model.load_model(f"./output/{train_id}/xgb_ensemble_model.json")








import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr, spearmanr
import numpy as np


def run(train_id):
    # Load your merged dataset
    df = pd.read_csv(f"./output/{train_id}/ensemble_training_data.csv")

    feature_cols = ['predicted_ic50'] + [f"f{i}" for i in range(128)]
    X = df[feature_cols]
    y = df['true_ic50']

    X_trainval, X_test, y_trainval, y_test = train_test_split(X, y, test_size=0.15, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_trainval, y_trainval, test_size=0.1765, random_state=42)

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)
    dtest = xgb.DMatrix(X_test, label=y_test)

    params = {
        'objective': 'reg:squarederror',
        'max_depth': 6,
        'eta': 0.05,
        'subsample': 0.8,
        'colsample_bytree': 0.8,
        'eval_metric': 'rmse',
        'seed': 42
    }

    evallist = [(dtrain, 'train'), (dval, 'eval')]

    bst = xgb.train(
        params,
        dtrain,
        num_boost_round=500,
        evals=evallist,
        early_stopping_rounds=20,
        verbose_eval=True
    )

    # Predict for train, validation, and test sets
    y_train_pred = bst.predict(dtrain)
    y_val_pred = bst.predict(dval)
    y_test_pred = bst.predict(dtest)

    # Function to calculate metrics
    def calculate_metrics(y_true, y_pred, dataset_name):
        mse = mean_squared_error(y_true, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_true, y_pred)
        r2 = r2_score(y_true, y_pred)
        pcc, _ = pearsonr(y_true, y_pred)
        scc, _ = spearmanr(y_true, y_pred)
        print(f"{dataset_name} Metrics:")
        print(f"  MSE: {mse:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  R2: {r2:.4f}")
        print(f"  PCC: {pcc:.4f}")
        print(f"  SCC: {scc:.4f}")
        print()

    # Calculate and print metrics for all sets
    calculate_metrics(y_train, y_train_pred, "Train")
    calculate_metrics(y_val, y_val_pred, "Validation")
    calculate_metrics(y_test, y_test_pred, "Test")

    # Save the trained ensemble model for future use
    bst.save_model(f"./output/{train_id}/xgb_ensemble_model.json")



# To load later:
# loaded_model = xgb.XGBRegressor()
# loaded_model.load_model(f"./output/{train_id}/xgb_ensemble_model.json")
