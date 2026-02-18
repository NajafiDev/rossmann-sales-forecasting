# src/05_model_xgboost.py
"""
STEP 5: XGBoost Model — main production model.
Trains on all stores simultaneously using engineered features.
Input : data/processed/features_dataset.parquet
Output: models/xgboost_model.json, models/xgboost_predictions.parquet
"""
import sys
sys.path.append(".")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from utils import ensure_dirs, FEATURES_DATA_PATH, rmspe, smape, save_figure

ensure_dirs()

print("=" * 60)
print("XGBOOST MODEL")
print("=" * 60)

df = pd.read_parquet(FEATURES_DATA_PATH)
df = df.sort_values(["Store", "Date"])

# ─────────────────────────────────────────────
# FEATURE COLUMNS
# ─────────────────────────────────────────────
FEATURES = [
    "Store", "DayOfWeek", "Promo", "StateHoliday", "SchoolHoliday",
    "StoreType", "Assortment", "CompetitionDistance", "CompetitionOpen",
    "Promo2", "Promo2Active",
    "Year", "Month", "Day", "WeekOfYear", "Quarter",
    "IsWeekend", "IsMonthStart", "IsMonthEnd",
    "Sales_lag_7", "Sales_lag_14", "Sales_lag_30",
    "Sales_roll_mean_7", "Sales_roll_mean_30",
    "Sales_roll_std_7", "Sales_roll_std_30",
    "Store_mean_sales", "Store_median_sales", "Store_std_sales"
]

TARGET = "Sales"

# ─────────────────────────────────────────────
# TRAIN / VALIDATION SPLIT (time-based)
# ─────────────────────────────────────────────
cutoff = df["Date"].max() - pd.Timedelta(weeks=6)
train  = df[df["Date"] <= cutoff]
val    = df[df["Date"] >  cutoff]

X_train = train[FEATURES]
y_train = train[TARGET]
X_val   = val[FEATURES]
y_val   = val[TARGET]

print(f"Train: {X_train.shape}  |  Val: {X_val.shape}")

# ─────────────────────────────────────────────
# TRAIN XGBOOST
# ─────────────────────────────────────────────
print("\nTraining XGBoost...")

model = xgb.XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=5,
    reg_alpha=0.1,
    reg_lambda=1.0,
    random_state=42,
    n_jobs=-1,
    early_stopping_rounds=50,
    eval_metric="rmse"
)

model.fit(
    X_train, y_train,
    eval_set=[(X_val, y_val)],
    verbose=100
)

print(f"\nBest iteration: {model.best_iteration}")

# ─────────────────────────────────────────────
# PREDICT & METRICS
# ─────────────────────────────────────────────
val = val.copy()
val["XGB_Pred"] = model.predict(X_val).clip(min=0)

mae       = mean_absolute_error(val[TARGET], val["XGB_Pred"])
rmse      = np.sqrt(mean_squared_error(val[TARGET], val["XGB_Pred"]))
rmspe_val = rmspe(val[TARGET], val["XGB_Pred"])
smape_val = smape(val[TARGET], val["XGB_Pred"])

print("\n--- XGBoost Metrics (Validation) ---")
print(f"MAE   : {mae:,.0f}")
print(f"RMSE  : {rmse:,.0f}")
print(f"RMSPE : {rmspe_val:.4f}  ({rmspe_val*100:.2f}%)")
print(f"SMAPE : {smape_val:.2f}%")

# ─────────────────────────────────────────────
# FEATURE IMPORTANCE
# ─────────────────────────────────────────────
importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()

fig, ax = plt.subplots(figsize=(8, 10))
importance.plot(kind="barh", ax=ax, color="steelblue", edgecolor="white")
ax.set_title("XGBoost Feature Importance")
ax.set_xlabel("F-score")
save_figure(fig, "xgb_feature_importance.png")
plt.close(fig)

# ─────────────────────────────────────────────
# PLOT: Actual vs Predicted (sample store)
# ─────────────────────────────────────────────
sample_store = val["Store"].value_counts().index[0]
sample = val[val["Store"] == sample_store].sort_values("Date")

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(sample["Date"], sample[TARGET],    label="Actual",   color="steelblue")
ax.plot(sample["Date"], sample["XGB_Pred"],label="XGBoost",  color="coral",
        linestyle="--")
ax.set_title(f"XGBoost — Store {sample_store} (Validation Period)")
ax.set_ylabel("Sales (€)")
ax.legend()
save_figure(fig, "xgb_vs_actual.png")
plt.close(fig)

# ─────────────────────────────────────────────
# SAVE MODEL & PREDICTIONS
# ─────────────────────────────────────────────
model.save_model("models/xgboost_model.json")
print(f"\n[SAVED] → models/xgboost_model.json")

results = val[["Store", "Date", TARGET, "XGB_Pred"]].copy()
results.to_parquet("models/xgboost_predictions.parquet", index=False)
print(f"[SAVED] → models/xgboost_predictions.parquet")
print("✅ XGBoost model complete.")