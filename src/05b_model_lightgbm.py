# src/05b_model_lightgbm.py
"""
STEP 5b: LightGBM Model — fast gradient boosting, industry standard for tabular forecasting.
Trains on all stores simultaneously using engineered features.
Input : data/processed/features_dataset.parquet
Output: models/lightgbm_model.pkl, models/lightgbm_predictions.parquet
"""
import sys
sys.path.append(".")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error
from utils import ensure_dirs, FEATURES_DATA_PATH, rmspe, smape, save_figure

ensure_dirs()

print("=" * 60)
print("LIGHTGBM MODEL")
print("=" * 60)

df = pd.read_parquet(FEATURES_DATA_PATH)
df = df.sort_values(["Store", "Date"])

# ─────────────────────────────────────────────
# FEATURE COLUMNS (same as XGBoost for fair comparison)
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
# TRAIN / VALIDATION SPLIT (time-based — same cutoff as XGBoost)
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
# LIGHTGBM DATASET FORMAT
# ─────────────────────────────────────────────
dtrain = lgb.Dataset(X_train, label=y_train)
dval   = lgb.Dataset(X_val,   label=y_val,   reference=dtrain)

# ─────────────────────────────────────────────
# HYPERPARAMETERS
# ─────────────────────────────────────────────
params = {
    "objective"        : "regression",
    "metric"           : "rmse",
    "learning_rate"    : 0.05,
    "num_leaves"       : 63,
    "max_depth"        : -1,
    "min_child_samples": 20,
    "feature_fraction" : 0.8,
    "bagging_fraction" : 0.8,
    "bagging_freq"     : 5,
    "reg_alpha"        : 0.1,
    "reg_lambda"       : 1.0,
    "verbose"          : -1,
    "n_jobs"           : -1,
    "seed"             : 42
}

print("\nTraining LightGBM...")

callbacks = [
    lgb.early_stopping(stopping_rounds=50, verbose=True),
    lgb.log_evaluation(period=100)
]

model = lgb.train(
    params,
    dtrain,
    num_boost_round=1000,
    valid_sets=[dtrain, dval],
    valid_names=["train", "val"],
    callbacks=callbacks
)

print(f"\nBest iteration: {model.best_iteration}")

# ─────────────────────────────────────────────
# PREDICT & METRICS
# ─────────────────────────────────────────────
val = val.copy()
val["LGB_Pred"] = model.predict(X_val, num_iteration=model.best_iteration).clip(min=0) # type: ignore

mae       = mean_absolute_error(val[TARGET], val["LGB_Pred"])
rmse      = np.sqrt(mean_squared_error(val[TARGET], val["LGB_Pred"]))
rmspe_val = rmspe(val[TARGET], val["LGB_Pred"])
smape_val = smape(val[TARGET], val["LGB_Pred"])

print("\n--- LightGBM Metrics (Validation) ---")
print(f"MAE   : {mae:,.0f}")
print(f"RMSE  : {rmse:,.0f}")
print(f"RMSPE : {rmspe_val:.4f}  ({rmspe_val*100:.2f}%)")
print(f"SMAPE : {smape_val:.2f}%")

# ─────────────────────────────────────────────
# FEATURE IMPORTANCE
# ─────────────────────────────────────────────
importance = pd.DataFrame({
    "feature"   : model.feature_name(),
    "importance": model.feature_importance(importance_type="gain")
}).sort_values("importance")

fig, ax = plt.subplots(figsize=(8, 10))
ax.barh(importance["feature"], importance["importance"],
        color="mediumseagreen", edgecolor="white")
ax.set_title("LightGBM Feature Importance (Gain)")
ax.set_xlabel("Gain")
save_figure(fig, "lgb_feature_importance.png")
plt.close(fig)

# ─────────────────────────────────────────────
# PLOT: Actual vs Predicted (sample store)
# ─────────────────────────────────────────────
sample_store = val["Store"].value_counts().index[0]
sample = val[val["Store"] == sample_store].sort_values("Date")

fig, ax = plt.subplots(figsize=(14, 4))
ax.plot(sample["Date"], sample[TARGET],    label="Actual",    color="steelblue")
ax.plot(sample["Date"], sample["LGB_Pred"],label="LightGBM",  color="mediumseagreen",
        linestyle="--")
ax.set_title(f"LightGBM — Store {sample_store} (Validation Period)")
ax.set_ylabel("Sales (€)")
ax.legend()
save_figure(fig, "lgb_vs_actual.png")
plt.close(fig)

# ─────────────────────────────────────────────
# SAVE MODEL & PREDICTIONS
# ─────────────────────────────────────────────
joblib.dump(model, "models/lightgbm_model.pkl")
print(f"\n[SAVED] → models/lightgbm_model.pkl")

results = val[["Store", "Date", TARGET, "LGB_Pred"]].copy()
results.to_parquet("models/lightgbm_predictions.parquet", index=False)
print(f"[SAVED] → models/lightgbm_predictions.parquet")
print("✅ LightGBM model complete.")