# 🛒 Rossmann Store Sales Forecasting

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-2.0-orange?logo=xgboost" />
  <img src="https://img.shields.io/badge/LightGBM-4.x-green" />
  <img src="https://img.shields.io/badge/Status-Complete-brightgreen" />
  <img src="https://img.shields.io/badge/Domain-Retail%20Forecasting-blueviolet" />
</p>

> **End-to-end time series forecasting pipeline** for 1,115 German drug stores.  
> Covers the full data science lifecycle: EDA → feature engineering → multiple models → evaluation.

---

## 🗂️ Table of Contents
- [Business Problem](#-business-problem)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Methodology](#-methodology)
- [Results](#-results)
- [Key Business Insights](#-key-business-insights)
- [How to Run](#-how-to-run)
- [Future Improvements](#-future-improvements)

---

## 💼 Business Problem

Rossmann operates over 3,000 drug stores across 7 European countries. Store managers currently forecast sales based on intuition and local knowledge — leading to inconsistent inventory management and staffing decisions.

**Goal:** Build a data-driven pipeline that forecasts daily sales for 1,115 German stores 6 weeks into the future, outperforming human-level intuition and enabling smarter operational decisions.

**Key questions answered:**
- What drives sales differences across stores and days?
- How much does a promotional campaign actually lift sales?
- Which model architecture best captures the complex seasonality in retail data?

---

## 📦 Dataset

[Rossmann Store Sales — Kaggle Competition](https://www.kaggle.com/c/rossmann-store-sales)

| File | Rows | Description |
|------|------|-------------|
| `train.csv` | 1,017,209 | Historical daily sales per store (Jan 2013 – Jul 2015) |
| `store.csv` | 1,115 | Store metadata (type, assortment, competition info) |
| `test.csv` | 41,088 | 48-day forecast window |

**Key columns:** `Store`, `Date`, `Sales`, `Customers`, `Open`, `Promo`, `StateHoliday`, `SchoolHoliday`, `StoreType`, `Assortment`, `CompetitionDistance`, `Promo2`

---

## 📁 Project Structure
```
rossmann-sales-forecasting/
│
├── data/
│   ├── raw/                        ← original CSV files (not tracked in git)
│   └── processed/
│       ├── final_dataset.parquet   ← cleaned merged dataset
│       └── features_dataset.parquet← engineered features
│
├── notebooks/
│   └── rossmann_analysis.ipynb     ← full EDA + model results showcase
│
├── src/
│   ├── utils.py                    ← shared helpers (metrics, paths, save_figure)
│   ├── 01_load_and_eda.py          ← data loading, cleaning, EDA plots
│   ├── 02_feature_engineering.py   ← feature creation, lag/rolling features
│   ├── 03_model_naive.py           ← naive lag-7 baseline
│   ├── 04_model_sarima.py          ← SARIMA(1,1,1)(1,1,1,7)
│   ├── 05_model_xgboost.py         ← XGBoost with early stopping
│   ├── 05b_model_lightgbm.py       ← LightGBM with early stopping
│   └── 06_evaluate_compare.py      ← side-by-side model comparison
│
├── models/                         ← saved model artifacts (.json, .pkl, .parquet)
├── reports/
│   └── figures/                    ← all saved plots
├── run_pipeline.py                 ← 🚀 run the full pipeline from here
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🔬 Methodology

### Data Cleaning
- Removed 172,871 rows where stores were closed or sales = 0 (not forecastable)
- Imputed `CompetitionDistance` with median; filled competition timing fields with 0
- Fixed inconsistent month abbreviation (`Sept` vs `Sep`) in `PromoInterval`

### Feature Engineering (28 features total)

| Category | Features |
|----------|----------|
| **Date** | Year, Month, Day, DayOfYear, WeekOfYear, Quarter, IsWeekend, IsMonthStart, IsMonthEnd |
| **Lag** | Sales_lag_7, Sales_lag_14, Sales_lag_30 |
| **Rolling** | Sales_roll_mean_7/30, Sales_roll_std_7/30 |
| **Competition** | CompetitionDistance, CompetitionOpen (months since opened) |
| **Promo** | Promo, Promo2, Promo2Active (is promo2 running this month?) |
| **Store** | StoreType, Assortment, Store_mean/median/std_sales |

### Train / Validation Split
- **Time-based split** — last 6 weeks held out as validation
- No data leakage: lag/rolling features only look backward from each row's date

### Models

| Model | Approach | Scope |
|-------|----------|-------|
| **Naive (lag-7)** | Predict today's sales = same weekday last week | All stores |
| **SARIMA(1,1,1)(1,1,1,7)** | Classical stats model with weekly seasonality | Store 2 (demo) |
| **XGBoost** | Gradient boosting, 1000 estimators, early stopping | All stores |
| **LightGBM** | Gradient boosting, leaf-wise growth, early stopping | All stores |

---

## 📊 Results

### Validation Metrics (last 6 weeks of data)

| Model | MAE (€) | RMSE (€) | RMSPE (%) | SMAPE (%) | vs Baseline |
|-------|---------|---------|-----------|-----------|-------------|
| Naive (lag-7) | 2,418 | 3,063 | 48.95% | 34.77% | — |
| SARIMA | 831 | 1,098 | 22.08% | 17.41% | −50% SMAPE |
| XGBoost | 618 | 890 | 13.27% | 9.24% | −73% SMAPE |
| **LightGBM** | **591** | **852** | **12.57%** | **8.78%** | **−74% SMAPE** |

> **RMSPE** is the official Kaggle competition metric for this dataset.  
> LightGBM at **12.57% RMSPE** is competitive with top-tier Kaggle solutions (~10%).

### Key Findings
- **lag-7** is the single most predictive feature — confirming strong weekly seasonality
- **Promo** is the strongest business lever: +~20% average sales lift on promotional days
- **Store_mean_sales** captures store-level baseline differences effectively
- LightGBM trains ~3x faster than XGBoost with comparable accuracy

---

## 💡 Key Business Insights

1. **Promotional days drive ~20% sales uplift** — scheduling promotions on high-traffic days compounds the effect
2. **Monday is peak sales day** — counterintuitive but consistent across store types
3. **December spikes are predictable** — the model captures Christmas seasonality from lag + month features alone
4. **Store type b significantly outperforms** a, c, d — suggests format matters more than location
5. **Stores near competitors are in high-traffic areas** — competition distance has a non-linear relationship with sales
6. **6-week lag features are more useful than raw dates** — the model learns patterns from historical sales rather than calendar alone

---

## ▶️ How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Add data files
Place `train.csv`, `store.csv`, `test.csv` in `data/raw/`

### 3. Run the full pipeline
```bash
python run_pipeline.py
```

### Useful options
```bash
# See all steps and which ones are already complete
python run_pipeline.py --list

# Resume after a shutdown (e.g. resume from step 3)
python run_pipeline.py --from 3

# Run only specific steps
python run_pipeline.py --steps 5 6 7
```

> **Resuming after shutdown:** Each script saves its output to disk. If you stop mid-pipeline, run `python run_pipeline.py --list` to see where you left off, then use `--from N` to continue from that step.

### Manual execution (alternative)
If you prefer to run steps individually:
```bash
python src/01_load_and_eda.py
python src/02_feature_engineering.py
python src/03_model_naive.py
python src/04_model_sarima.py
python src/05_model_xgboost.py
python src/05b_model_lightgbm.py
python src/06_evaluate_compare.py
```

### 4. View the notebook
```bash
jupyter notebook notebooks/rossmann_analysis.ipynb

```

---

## 🚀 Future Improvements

These are planned enhancements that would push this project toward production-grade:

- [ ] **Hyperparameter tuning** — Optuna/Bayesian optimization for XGBoost/LightGBM to push RMSPE below 10%
- [ ] **Per-store SARIMA** — scale SARIMA to all 1,115 stores using parallel processing
- [ ] **Ensemble model** — weighted average of XGBoost + LightGBM predictions typically improves ~1-2% RMSPE
- [ ] **Neural network baseline** — LSTM or N-BEATS for sequence-aware forecasting
- [ ] **Prediction intervals** — quantile regression to give upper/lower bounds, not just point forecasts
- [ ] **MLflow tracking** — experiment tracking for reproducible model comparisons
- [ ] **FastAPI serving** — REST endpoint to serve forecasts for a given store and date range
- [ ] **Automated retraining** — schedule weekly retraining as new sales data arrives (Airflow/Prefect)
- [ ] **Store clustering** — group similar stores and build segment-level models

---

## 👤 Author

**NajafiDev** — [github.com/NajafiDev](https://github.com/NajafiDev)

---

## 📄 License

This project is open source under the [MIT License](LICENSE).