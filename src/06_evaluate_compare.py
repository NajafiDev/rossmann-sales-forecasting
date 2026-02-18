# src/06_evaluate_compare.py
"""
STEP 6: Compare all models side by side.
Generates final comparison table and charts.
Models: Naive, SARIMA, XGBoost, LightGBM
"""
import sys
sys.path.append(".")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.metrics import mean_absolute_error, mean_squared_error
from utils import ensure_dirs, rmspe, smape, save_figure

ensure_dirs()

print("=" * 60)
print("MODEL COMPARISON")
print("=" * 60)

# ─────────────────────────────────────────────
# LOAD ALL PREDICTIONS
# ─────────────────────────────────────────────
naive  = pd.read_parquet("models/naive_predictions.parquet")
sarima = pd.read_parquet("models/sarima_predictions.parquet")
xgb    = pd.read_parquet("models/xgboost_predictions.parquet")
lgb    = pd.read_parquet("models/lightgbm_predictions.parquet")

def get_metrics(y_true, y_pred, model_name):
    return {
        "Model" : model_name,
        "MAE"   : mean_absolute_error(y_true, y_pred),
        "RMSE"  : np.sqrt(mean_squared_error(y_true, y_pred)),
        "RMSPE" : rmspe(y_true, y_pred),
        "SMAPE" : smape(y_true, y_pred)
    }

results = []
results.append(get_metrics(naive["Sales"],  naive["Naive_Pred"],   "Naive (lag-7)"))
results.append(get_metrics(sarima["Sales"], sarima["SARIMA_Pred"], "SARIMA"))
results.append(get_metrics(xgb["Sales"],    xgb["XGB_Pred"],       "XGBoost"))
results.append(get_metrics(lgb["Sales"],    lgb["LGB_Pred"],        "LightGBM"))

comparison = pd.DataFrame(results).set_index("Model")
comparison["RMSPE %"] = (comparison["RMSPE"] * 100).round(2)
comparison["MAE"]     = comparison["MAE"].round(0).astype(int)
comparison["RMSE"]    = comparison["RMSE"].round(0).astype(int)
comparison["SMAPE"]   = comparison["SMAPE"].round(2)

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)
print(comparison[["MAE", "RMSE", "RMSPE %", "SMAPE"]].to_string())

# ─────────────────────────────────────────────
# COMPREHENSIVE COMPARISON CHART
# ─────────────────────────────────────────────
colors = ["#95a5a6", "#e67e22", "#2980b9", "#27ae60"]
models = comparison.index.tolist()
metrics = ["MAE", "RMSE", "RMSPE %", "SMAPE"]
titles  = ["MAE (€)", "RMSE (€)", "RMSPE (%)", "SMAPE (%)"]

fig, axes = plt.subplots(2, 2, figsize=(14, 9))
fig.suptitle("Rossmann Sales Forecasting — Model Comparison", fontsize=15, fontweight="bold", y=1.01)

for ax, metric, title in zip(axes.flat, metrics, titles):
    bars = ax.bar(models, comparison[metric], color=colors, edgecolor="white", linewidth=0.8)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.set_ylabel(title)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(models, rotation=15, ha="right")
    # Annotate bars
    for bar, val in zip(bars, comparison[metric]):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + ax.get_ylim()[1] * 0.01,
                f"{val:,.0f}" if metric in ["MAE", "RMSE"] else f"{val:.2f}",
                ha="center", va="bottom", fontsize=9, fontweight="bold")
    # Highlight best model
    best_idx = comparison[metric].idxmin()
    best_pos = models.index(best_idx)
    axes_flat_bar = bars[best_pos]
    axes_flat_bar.set_edgecolor("gold")
    axes_flat_bar.set_linewidth(2.5)

plt.tight_layout()
save_figure(fig, "model_comparison.png")
plt.close(fig)

# ─────────────────────────────────────────────
# IMPROVEMENT OVER BASELINE TABLE
# ─────────────────────────────────────────────
baseline_smape = comparison.loc["Naive (lag-7)", "SMAPE"]
baseline_rmspe = comparison.loc["Naive (lag-7)", "RMSPE %"]

print("\n--- Improvement over Naive Baseline ---")
for model in ["SARIMA", "XGBoost", "LightGBM"]:
    smape_imp = (baseline_smape - comparison.loc[model, "SMAPE"]) / baseline_smape * 100 # type: ignore
    rmspe_imp = (baseline_rmspe - comparison.loc[model, "RMSPE %"]) / baseline_rmspe * 100 # type: ignore
    print(f"{model:12s} → SMAPE improved {smape_imp:.1f}%  |  RMSPE improved {rmspe_imp:.1f}%")

print("\n[SAVED] → reports/figures/model_comparison.png")
print("✅ Evaluation complete! Check reports/figures/ for all plots.")