

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

train_id = "GCN"
csv_path = f"./output/GCN/ensemble_training_data.csv"
df = pd.read_csv(csv_path)
y_true = df["true_ic50"]
y_pred = df["predicted_ic50"]

r, p_val = stats.pearsonr(y_true, y_pred)

sns.set(style="whitegrid", font_scale=1.3, rc={
    "figure.dpi": 200,     
    "savefig.dpi": 800,    
    "axes.linewidth": 1.2,
    "lines.linewidth": 1.5
})


plt.figure(figsize=(7,7))
sns.kdeplot(
    x=y_true, y=y_pred,
    fill=True, cmap="Blues", thresh=0.05, levels=40, alpha=0.8
)
sns.scatterplot(
    x=y_true, y=y_pred,
    color="darkblue", alpha=0.25, s=20, edgecolor=None
)
plt.plot([-10,10], [-10,10], 'r--', lw=1.5, label="y = x")
plt.xlabel("True IC50", fontsize=13)
plt.ylabel("Predicted IC50", fontsize=13)
plt.title(f"True vs Predicted IC50\nr = {r:.3f}, p < 0.001", fontsize=14)
plt.legend(frameon=False, fontsize=11)
plt.tight_layout()
plt.savefig("Figure_corr_highres.png", dpi=800, bbox_inches="tight")
plt.show()

residuals = y_true - y_pred
plt.figure(figsize=(7,4.5))
sns.scatterplot(x=y_pred, y=residuals, color="#1f77b4", alpha=0.3, s=20)
plt.axhline(0, color="red", linestyle="--", lw=1.2)
plt.xlabel("Predicted IC50", fontsize=13)
plt.ylabel("Residual (True - Predicted)", fontsize=13)
plt.title("Residual Plot", fontsize=14)
plt.tight_layout()
plt.savefig("Figure_residual_highres.png", dpi=800, bbox_inches="tight")
plt.show()
