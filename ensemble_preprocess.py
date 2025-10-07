import pandas as pd
import numpy as np

print("ensemble_preprocess.py loaded")

def preprocess(train_id):

    # Load files
    ic50_df = pd.read_csv("./input/GDSC2_IC50_new.csv")  # columns: cell, drug, IC50
    pred_df = pd.read_csv(f"./output/{train_id}/all_predictions.csv") # columns: cell, drug, predicted_ic50, fusion_vector

    # Check columns
    # print("IC50 columns:", ic50_df.columns.tolist())
    # print("Predicted columns:", pred_df.columns.tolist())

    # Merge on cell and drug
    merged_df = pd.merge(ic50_df, pred_df, on=["cell", "drug"], how="inner")

    print(f"Merged dataset shape: {merged_df.shape}")

    # Parse fusion_vector from string to list of floats
    # Assuming fusion_vector looks like "[0.12, -0.03, ..., 0.87]" as string

    def parse_fusion_vector(fv_str):
        # Remove brackets and split by comma
        fv_str = fv_str.strip("[]")
        return [float(x) for x in fv_str.split(",")]

    fusion_vectors = merged_df['fusion_vector'].apply(parse_fusion_vector)

    # Convert list of lists into a DataFrame of columns f0,f1,...f127
    fusion_df = pd.DataFrame(fusion_vectors.tolist(), columns=[f"f{i}" for i in range(len(fusion_vectors.iloc[0]))])

    # Concatenate with merged_df without fusion_vector column
    final_df = pd.concat([
        merged_df.drop(columns=["fusion_vector"]),
        fusion_df
    ], axis=1)

    # Rename IC50 column to true_ic50 for clarity
    final_df.rename(columns={"IC50": "true_ic50"}, inplace=True)

    # Save to CSV
    final_df.to_csv(f"./output/{train_id}/ensemble_training_data.csv", index=False)

    print("Saved ensemble training data to ensemble_training_data.csv")