# src/utils.py
import os
import matplotlib.pyplot as plt

PROCESSED_DATA_PATH = "data/processed/final_dataset.parquet"
FEATURES_DATA_PATH  = "data/processed/features_dataset.parquet"
MODELS_PATH         = "models/"
FIGURES_PATH        = "reports/figures/"

def ensure_dirs():
    """Create all required project directories."""
    for d in ["data/raw", "data/processed", "models", "reports/figures", "src"]:
        os.makedirs(d, exist_ok=True)

def save_figure(fig, name):
    """Save a matplotlib figure to reports/figures/."""
    os.makedirs(FIGURES_PATH, exist_ok=True)
    path = os.path.join(FIGURES_PATH, name)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"[SAVED] Figure → {path}")

def smape(y_true, y_pred):
    """Symmetric Mean Absolute Percentage Error — used in Rossmann competition."""
    import numpy as np
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return 100 * np.mean(2 * np.abs(y_pred[mask] - y_true[mask]) /
                         (np.abs(y_true[mask]) + np.abs(y_pred[mask])))

def rmspe(y_true, y_pred):
    """Root Mean Squared Percentage Error — official Rossmann metric."""
    import numpy as np
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return np.sqrt(np.mean(((y_true[mask] - y_pred[mask]) / y_true[mask]) ** 2))