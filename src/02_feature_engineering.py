# src/02_feature_engineering.py
"""
STEP 2: Feature engineering on cleaned dataset.
Input : data/processed/final_dataset.parquet
Output: data/processed/features_dataset.parquet
"""
import sys
sys.path.append(".")

import pandas as pd
import numpy as np
from utils import ensure_dirs, PROCESSED_DATA_PATH, FEATURES_DATA_PATH

ensure_dirs()

print("=" * 60)
print("FEATURE ENGINEERING")
print("=" * 60)

df = pd.read_parquet(PROCESSED_DATA_PATH)
print(f"Loaded: {df.shape}")

# ─────────────────────────────────────────────
# DATE FEATURES
# ─────────────────────────────────────────────
df["Year"]       = df["Date"].dt.year # type: ignore
df["Month"]      = df["Date"].dt.month # type: ignore
df["Day"]        = df["Date"].dt.day # type: ignore
df["DayOfYear"]  = df["Date"].dt.dayofyear # type: ignore
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int) # type: ignore
df["Quarter"]    = df["Date"].dt.quarter # type: ignore
df["IsWeekend"]  = (df["DayOfWeek"] >= 6).astype(int)
df["IsMonthStart"] = df["Date"].dt.is_month_start.astype(int) # type: ignore
df["IsMonthEnd"]   = df["Date"].dt.is_month_end.astype(int) # type: ignore

# ─────────────────────────────────────────────
# COMPETITION FEATURES
# ─────────────────────────────────────────────
df["CompetitionOpen"] = (
    (df["Year"] - df["CompetitionOpenSinceYear"]) * 12
    + (df["Month"] - df["CompetitionOpenSinceMonth"])
).clip(lower=0)

# ─────────────────────────────────────────────
# PROMO2 ACTIVE THIS MONTH
# ─────────────────────────────────────────────
month_map = {
    "Jan": 1, "Feb": 2, "Mar": 3, "Apr": 4,
    "May": 5, "Jun": 6, "Jul": 7, "Aug": 8,
    "Sep": 9, "Sept": 9, "Oct": 10, "Nov": 11, "Dec": 12
}

def promo2_active(row):
    if row["Promo2"] == 0:
        return 0
    if row["PromoInterval"] == "None":
        return 0
    months = [month_map[m] for m in row["PromoInterval"].split(",")]
    return int(row["Month"] in months)

df["Promo2Active"] = df.apply(promo2_active, axis=1)

# ─────────────────────────────────────────────
# ENCODE CATEGORICALS
# ─────────────────────────────────────────────
df["StoreType"]   = df["StoreType"].map({"a":0,"b":1,"c":2,"d":3})
df["Assortment"]  = df["Assortment"].map({"a":0,"b":1,"c":2})

# StateHoliday: 0=none, a=public, b=Easter, c=Christmas
df["StateHoliday"] = df["StateHoliday"].map({"0":0, 0:0, "a":1, "b":2, "c":3})

# ─────────────────────────────────────────────
# LAG & ROLLING FEATURES (per store)
# ─────────────────────────────────────────────
print("Computing lag features per store (this takes ~30 seconds)...")

df = df.sort_values(["Store", "Date"])

# Lag features — what was sales 7 days ago, 14 days ago, etc.
for lag in [7, 14, 30]:
    df[f"Sales_lag_{lag}"] = (
        df.groupby("Store")["Sales"]
          .shift(lag)
    )

# Rolling averages
for window in [7, 30]:
    df[f"Sales_roll_mean_{window}"] = (
        df.groupby("Store")["Sales"]
          .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
    )
    df[f"Sales_roll_std_{window}"] = (
        df.groupby("Store")["Sales"]
          .transform(lambda x: x.shift(1).rolling(window, min_periods=1).std())
    )

# Store-level stats (global, not leaking)
store_stats = df.groupby("Store")["Sales"].agg(
    Store_mean_sales="mean",
    Store_median_sales="median",
    Store_std_sales="std"
).reset_index()
df = df.merge(store_stats, on="Store", how="left")

# Drop rows with NaN lags (first 30 days per store)
before = len(df)
df.dropna(subset=[f"Sales_lag_{lag}" for lag in [7,14,30]], inplace=True)
print(f"Dropped {before - len(df)} rows with NaN lags")

print(f"\nFinal feature set shape: {df.shape}")
print(f"Features created: {df.shape[1]} columns")

df.to_parquet(FEATURES_DATA_PATH, index=False)
print(f"\n[SAVED] Features dataset → {FEATURES_DATA_PATH}")
print("✅ Step 2 complete. Run model scripts next.")