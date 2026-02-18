# src/01_load_and_eda.py
"""
STEP 1: Load raw data, clean, EDA, and save final dataset.
Output: data/processed/final_dataset.parquet
"""
import sys
sys.path.append(".")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from utils import ensure_dirs, save_figure, PROCESSED_DATA_PATH

ensure_dirs()

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("LOADING DATA")
print("=" * 60)

train = pd.read_csv("data/raw/train.csv", low_memory=False,
                    parse_dates=["Date"])
store = pd.read_csv("data/raw/store.csv")
test  = pd.read_csv("data/raw/test.csv",  low_memory=False,
                    parse_dates=["Date"])

print(f"Train shape : {train.shape}")
print(f"Store shape : {store.shape}")
print(f"Test  shape : {test.shape}")

# ─────────────────────────────────────────────
# 2. MERGE
# ─────────────────────────────────────────────
train = train.merge(store, on="Store", how="left")
test  = test.merge(store,  on="Store", how="left")

print(f"\nTrain after merge : {train.shape}")

# ─────────────────────────────────────────────
# 3. BASIC INFO
# ─────────────────────────────────────────────
print("\n--- Train dtypes ---")
print(train.dtypes)

print("\n--- Missing values (train) ---")
print(train.isnull().sum()[train.isnull().sum() > 0])

print("\n--- Missing values (store) ---")
print(store.isnull().sum()[store.isnull().sum() > 0])

# ─────────────────────────────────────────────
# 4. CLEAN
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("CLEANING")
print("=" * 60)

# Remove rows where store is closed (Sales=0 and Open=0) — not useful for forecasting
before = len(train)
train = train[(train["Open"] == 1) & (train["Sales"] > 0)]
print(f"Removed {before - len(train)} rows where store closed or Sales=0")

# Fill numerical NAs in store columns
train["CompetitionDistance"].fillna(train["CompetitionDistance"].median(), inplace=True)
train["CompetitionOpenSinceMonth"].fillna(0, inplace=True)
train["CompetitionOpenSinceYear"].fillna(0, inplace=True)
train["Promo2SinceWeek"].fillna(0, inplace=True)
train["Promo2SinceYear"].fillna(0, inplace=True)
train["PromoInterval"].fillna("None", inplace=True)

# Same for test
test["CompetitionDistance"].fillna(test["CompetitionDistance"].median(), inplace=True)
test["CompetitionOpenSinceMonth"].fillna(0, inplace=True)
test["CompetitionOpenSinceYear"].fillna(0, inplace=True)
test["Promo2SinceWeek"].fillna(0, inplace=True)
test["Promo2SinceYear"].fillna(0, inplace=True)
test["PromoInterval"].fillna("None", inplace=True)
test["Open"].fillna(1, inplace=True)  # 1 NaN in test, assume open

print(f"Train after cleaning : {train.shape}")
print(f"Remaining NAs        : {train.isnull().sum().sum()}")

# ─────────────────────────────────────────────
# 5. EDA — VISUALIZATIONS
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("EDA — GENERATING PLOTS")
print("=" * 60)

sns.set_theme(style="whitegrid")

# --- 5.1 Sales distribution ---
fig, ax = plt.subplots(figsize=(10, 4))
ax.hist(train["Sales"], bins=80, color="steelblue", edgecolor="white")
ax.set_title("Sales Distribution (open days only)")
ax.set_xlabel("Sales (€)")
ax.set_ylabel("Count")
save_figure(fig, "01_sales_distribution.png")
plt.close(fig)

# --- 5.2 Average daily sales over time ---
daily = train.groupby("Date")["Sales"].mean()
fig, ax = plt.subplots(figsize=(14, 4))
daily.plot(ax=ax, color="steelblue", linewidth=0.8)
ax.set_title("Average Daily Sales Across All Stores")
ax.set_ylabel("Avg Sales (€)")
save_figure(fig, "02_avg_daily_sales.png")
plt.close(fig)

# --- 5.3 Sales by DayOfWeek ---
fig, ax = plt.subplots(figsize=(8, 4))
train.groupby("DayOfWeek")["Sales"].mean().plot(kind="bar", ax=ax,
    color="steelblue", edgecolor="white")
ax.set_title("Average Sales by Day of Week (1=Mon, 7=Sun)")
ax.set_ylabel("Avg Sales (€)")
ax.set_xticklabels(["Mon","Tue","Wed","Thu","Fri","Sat","Sun"], rotation=0)
save_figure(fig, "03_sales_by_dayofweek.png")
plt.close(fig)

# --- 5.4 Promo vs No Promo ---
fig, ax = plt.subplots(figsize=(6, 4))
train.groupby("Promo")["Sales"].mean().plot(kind="bar", ax=ax,
    color=["steelblue","coral"], edgecolor="white")
ax.set_title("Average Sales: Promo vs No Promo")
ax.set_ylabel("Avg Sales (€)")
ax.set_xticklabels(["No Promo","Promo"], rotation=0)
save_figure(fig, "04_promo_impact.png")
plt.close(fig)

# --- 5.5 Sales by Store Type ---
fig, ax = plt.subplots(figsize=(6, 4))
train.groupby("StoreType")["Sales"].mean().plot(kind="bar", ax=ax,
    color="steelblue", edgecolor="white")
ax.set_title("Average Sales by Store Type")
ax.set_ylabel("Avg Sales (€)")
ax.set_xticklabels(["a","b","c","d"], rotation=0)
save_figure(fig, "05_sales_by_storetype.png")
plt.close(fig)

# --- 5.6 Correlation heatmap ---
numeric_cols = ["Sales","Customers","Promo","CompetitionDistance",
                "Promo2","SchoolHoliday"]
fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(train[numeric_cols].corr(), annot=True, fmt=".2f",
            cmap="coolwarm", ax=ax)
ax.set_title("Correlation Heatmap")
save_figure(fig, "06_correlation_heatmap.png")
plt.close(fig)

# --- 5.7 Monthly seasonality ---
train["Month"] = train["Date"].dt.month # type: ignore
fig, ax = plt.subplots(figsize=(10, 4))
train.groupby("Month")["Sales"].mean().plot(kind="bar", ax=ax,
    color="steelblue", edgecolor="white")
ax.set_title("Average Sales by Month")
ax.set_ylabel("Avg Sales (€)")
ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                     "Jul","Aug","Sep","Oct","Nov","Dec"], rotation=45)
save_figure(fig, "07_monthly_seasonality.png")
plt.close(fig)

# ─────────────────────────────────────────────
# 6. PRINT SUMMARY STATS
# ─────────────────────────────────────────────
print("\n--- Key Statistics ---")
print(f"Date range     : {train['Date'].min()} → {train['Date'].max()}")
print(f"Unique stores  : {train['Store'].nunique()}")
print(f"Total records  : {len(train):,}")
print(f"Avg Sales/day  : €{train['Sales'].mean():,.0f}")
print(f"Median Sales   : €{train['Sales'].median():,.0f}")
promo_lift = (train[train['Promo']==1]['Sales'].mean() /
              train[train['Promo']==0]['Sales'].mean() - 1) * 100
print(f"Promo lift     : +{promo_lift:.1f}%")

# ─────────────────────────────────────────────
# 7. SAVE FINAL DATASET
# ─────────────────────────────────────────────
train.to_parquet(PROCESSED_DATA_PATH, index=False)
print(f"\n[SAVED] Final dataset → {PROCESSED_DATA_PATH}")
print("✅ Step 1 complete. Run 02_feature_engineering.py next.")