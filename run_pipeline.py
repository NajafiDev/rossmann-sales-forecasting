"""
run_pipeline.py
═══════════════════════════════════════════════════════════
Rossmann Sales Forecasting — Full Pipeline Runner
Author: NajafiDev (https://github.com/NajafiDev)

Usage:
  python run_pipeline.py              → run all steps
  python run_pipeline.py --steps 1 2  → run only steps 1 and 2
  python run_pipeline.py --from 3     → run from step 3 onward
  python run_pipeline.py --list       → show all steps
═══════════════════════════════════════════════════════════
"""

import subprocess
import sys
import time
import argparse
from pathlib import Path
from datetime import datetime

# ─────────────────────────────────────────────
# PIPELINE STEPS DEFINITION
# ─────────────────────────────────────────────
STEPS = [
    {
        "id"         : 1,
        "name"       : "Load, Clean & EDA",
        "script"     : "src/01_load_and_eda.py",
        "output"     : "data/processed/final_dataset.parquet",
        "description": "Merges train + store data, cleans nulls, generates EDA plots",
        "est_time"   : "~30 sec",
    },
    {
        "id"         : 2,
        "name"       : "Feature Engineering",
        "script"     : "src/02_feature_engineering.py",
        "output"     : "data/processed/features_dataset.parquet",
        "description": "Creates lag, rolling, date, and store-level features (28 total)",
        "est_time"   : "~2 min",
    },
    {
        "id"         : 3,
        "name"       : "Naive Baseline Model",
        "script"     : "src/03_model_naive.py",
        "output"     : "models/naive_predictions.parquet",
        "description": "Lag-7 baseline (same weekday last week)",
        "est_time"   : "~10 sec",
    },
    {
        "id"         : 4,
        "name"       : "SARIMA Model",
        "script"     : "src/04_model_sarima.py",
        "output"     : "models/sarima_predictions.parquet",
        "description": "SARIMA(1,1,1)(1,1,1,7) on Store 1 — captures weekly seasonality",
        "est_time"   : "~3 min",
    },
    {
        "id"         : 5,
        "name"       : "XGBoost Model",
        "script"     : "src/05_model_xgboost.py",
        "output"     : "models/xgboost_model.json",
        "description": "Gradient boosting across all 1,115 stores with early stopping",
        "est_time"   : "~5 min",
    },
    {
        "id"         : 6,
        "name"       : "LightGBM Model",
        "script"     : "src/05b_model_lightgbm.py",
        "output"     : "models/lightgbm_model.pkl",
        "description": "Leaf-wise gradient boosting — faster and slightly more accurate",
        "est_time"   : "~3 min",
    },
    {
        "id"         : 7,
        "name"       : "Model Evaluation & Comparison",
        "script"     : "src/06_evaluate_compare.py",
        "output"     : "reports/figures/model_comparison.png",
        "description": "Side-by-side metrics table and comparison charts for all models",
        "est_time"   : "~5 sec",
    },
]

# ─────────────────────────────────────────────
# FORMATTING HELPERS
# ─────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
BLUE   = "\033[94m"
BOLD   = "\033[1m"
RESET  = "\033[0m"
CYAN   = "\033[96m"

def bold(text):    return f"{BOLD}{text}{RESET}"
def green(text):   return f"{GREEN}{text}{RESET}"
def red(text):     return f"{RED}{text}{RESET}"
def yellow(text):  return f"{YELLOW}{text}{RESET}"
def cyan(text):    return f"{CYAN}{text}{RESET}"

def print_header():
    print()
    print(bold("═" * 62))
    print(bold("  🛒  ROSSMANN SALES FORECASTING — PIPELINE RUNNER"))
    print(bold("═" * 62))
    print(f"  Started : {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
    print(f"  Python  : {sys.executable}")
    print(bold("═" * 62))
    print()

def print_step_list():
    print(bold("\n  Available pipeline steps:\n"))
    for s in STEPS:
        output_exists = Path(s["output"]).exists()
        status = green("✓ done") if output_exists else yellow("○ pending")
        print(f"  [{s['id']}] {bold(s['name']):<30}  {status}  ({s['est_time']})")
        print(f"       {s['description']}")
        print(f"       Output → {s['output']}")
        print()

def check_prerequisites():
    """Warn if raw data files are missing."""
    missing = []
    for f in ["data/raw/train.csv", "data/raw/store.csv", "data/raw/test.csv"]:
        if not Path(f).exists():
            missing.append(f)
    if missing:
        print(red("  ⚠️  Missing raw data files:"))
        for f in missing:
            print(red(f"       {f}"))
        print(yellow("  → Place train.csv, store.csv, test.csv in data/raw/\n"))
        sys.exit(1)

def run_step(step):
    """Run a single pipeline step. Returns (success, elapsed_seconds)."""
    print()
    print(bold(f"  ┌─ Step {step['id']}/7 — {step['name']}"))
    print(f"  │  {step['description']}")
    print(f"  │  Estimated time: {step['est_time']}")
    print(f"  │  Script: {step['script']}")
    print(bold("  │"))

    # Check if output already exists — offer to skip
    output_path = Path(step["output"])

    start = time.time()

    result = subprocess.run(
        [sys.executable, step["script"]],
        capture_output=False,   # print output live
        text=True
    )

    elapsed = time.time() - start
    elapsed_str = f"{elapsed:.1f}s" if elapsed < 60 else f"{elapsed/60:.1f}min"

    if result.returncode == 0:
        print()
        print(green(f"  └─ ✅  Step {step['id']} complete  ({elapsed_str})"))
    else:
        print()
        print(red(f"  └─ ❌  Step {step['id']} FAILED  ({elapsed_str})"))

    return result.returncode == 0, elapsed

# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Rossmann Sales Forecasting — Pipeline Runner",
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--steps", nargs="+", type=int, metavar="N",
        help="Run specific steps only. E.g. --steps 1 2 3"
    )
    parser.add_argument(
        "--from", dest="from_step", type=int, metavar="N",
        help="Run from step N onward. E.g. --from 3"
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all steps and their current status, then exit"
    )
    args = parser.parse_args()

    print_header()

    # --list
    if args.list:
        print_step_list()
        return

    # Check raw data exists before doing anything
    check_prerequisites()

    # Determine which steps to run
    if args.steps:
        steps_to_run = [s for s in STEPS if s["id"] in args.steps]
        if not steps_to_run:
            print(red(f"  No valid steps found for: {args.steps}"))
            sys.exit(1)
    elif args.from_step:
        steps_to_run = [s for s in STEPS if s["id"] >= args.from_step]
        if not steps_to_run:
            print(red(f"  No steps found from step {args.from_step}"))
            sys.exit(1)
    else:
        steps_to_run = STEPS

    print(f"  Running {bold(str(len(steps_to_run)))} step(s):")
    for s in steps_to_run:
        print(f"    [{s['id']}] {s['name']}  ({s['est_time']})")

    total_est = len(steps_to_run) * 2  # rough fallback
    print()

    # ── RUN ──
    results = []
    pipeline_start = time.time()

    for step in steps_to_run:
        success, elapsed = run_step(step)
        results.append({"step": step, "success": success, "elapsed": elapsed})

        if not success:
            print()
            print(red(bold("  ╔══════════════════════════════════════════╗")))
            print(red(bold("  ║  Pipeline stopped due to error above.   ║")))
            print(red(bold("  ║  Fix the issue and re-run with:          ║")))
            print(red(bold(f"  ║    python run_pipeline.py --from {step['id']}      ║")))
            print(red(bold("  ╚══════════════════════════════════════════╝")))
            print()
            sys.exit(1)

    # ── SUMMARY ──
    total_elapsed = time.time() - pipeline_start
    total_str = f"{total_elapsed:.0f}s" if total_elapsed < 60 else f"{total_elapsed/60:.1f}min"

    print()
    print(bold("═" * 62))
    print(green(bold("  🎉  ALL STEPS COMPLETE")))
    print(bold("═" * 62))
    print(f"  Total time : {total_str}")
    print(f"  Finished   : {datetime.now().strftime('%Y-%m-%d  %H:%M:%S')}")
    print()
    print(bold("  Step summary:"))
    for r in results:
        elapsed_str = f"{r['elapsed']:.1f}s" if r['elapsed'] < 60 else f"{r['elapsed']/60:.1f}min"
        status = green("✅") if r["success"] else red("❌")
        print(f"    {status}  [{r['step']['id']}] {r['step']['name']:<35} {elapsed_str}")

    print()
    print(bold("  Output locations:"))
    print(f"    📁 Cleaned data    → data/processed/")
    print(f"    🤖 Saved models    → models/")
    print(f"    📊 Plots           → reports/figures/")
    print(f"    📓 Notebook        → notebooks/rossmann_analysis.ipynb")
    print()
    print(cyan("  Next step: open the notebook for full visual analysis"))
    print(cyan("    jupyter notebook notebooks/rossmann_analysis.ipynb"))
    print()

if __name__ == "__main__":
    main()