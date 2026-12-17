"""Project settings: paths, file names and every "magic number" in one place.

The README points here, so any choice that changes a result (test window,
service levels, holiday weight, cost assumptions) should live in this file,
not inside the scripts.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = ROOT / "figures"

# Kaggle input files (not committed; see data/README.md)
TRAIN_CSV = RAW_DIR / "train.csv"
FEATURES_CSV = RAW_DIR / "features.csv"
STORES_CSV = RAW_DIR / "stores.csv"
TEST_CSV = RAW_DIR / "test.csv"  # hidden-answer weeks: not used for scoring

# Processed data (written by 01_build_dataset.py)
WEEKLY_CSV = PROCESSED_DIR / "weekly.csv"

# Part 1 tables (written by 02_explore.py; all aggregated, safe to publish)
EXPLORE_WEEK_OF_YEAR_CSV = OUTPUTS_DIR / "explore_week_of_year.csv"
EXPLORE_HOLIDAY_LIFT_CSV = OUTPUTS_DIR / "explore_holiday_lift.csv"
EXPLORE_DEPT_PARETO_CSV = OUTPUTS_DIR / "explore_dept_pareto.csv"
EXPLORE_STORE_TYPE_CSV = OUTPUTS_DIR / "explore_store_type.csv"
EXPLORE_STORES_CSV = OUTPUTS_DIR / "explore_stores.csv"
EXPLORE_DEPT_VOLATILITY_CSV = OUTPUTS_DIR / "explore_dept_volatility.csv"

# Results (written by 05, 06 and 07)
BACKTEST_SCORECARD_CSV = OUTPUTS_DIR / "backtest_scorecard.csv"
FORECAST_ERRORS_CSV = OUTPUTS_DIR / "forecast_errors.csv"
SAFETY_STOCK_CSV = OUTPUTS_DIR / "safety_stock.csv"
HOLIDAY_TRADEOFF_CSV = OUTPUTS_DIR / "holiday_tradeoff.csv"
MARKDOWN_EFFECT_CSV = OUTPUTS_DIR / "markdown_effect.csv"


def ensure_dirs() -> None:
    """Create the folders the scripts write to, if they are missing."""
    for d in (PROCESSED_DIR, OUTPUTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
# Holiday weeks as listed in the Kaggle data description (week-ending Fridays).
# 01_build_dataset.py should check these against the IsHoliday flag.
HOLIDAY_WEEKS = {
    "Super Bowl":   ["2010-02-12", "2011-02-11", "2012-02-10", "2013-02-08"],
    "Labor Day":    ["2010-09-10", "2011-09-09", "2012-09-07", "2013-09-06"],
    "Thanksgiving": ["2010-11-26", "2011-11-25", "2012-11-23", "2013-11-29"],
    "Christmas":    ["2010-12-31", "2011-12-30", "2012-12-28", "2013-12-27"],
}

MARKDOWN_COLS = [f"MarkDown{i}" for i in range(1, 6)]

# ---------------------------------------------------------------------------
# Exploration (Part 1)
# ---------------------------------------------------------------------------
PARETO_TOP_SHARE = 0.10          # "share of sales from the top 10% of departments"
VOLATILITY_MIN_WEEKS = 52        # a series needs a year of data to get a coefficient of variation

# ---------------------------------------------------------------------------
# Forecasting and backtest
# ---------------------------------------------------------------------------
SEASON_LENGTH = 52          # weeks in a yearly cycle

# Error measure: holiday weeks count this many times more (as in the competition's WMAE)
HOLIDAY_WEIGHT = 5

# Holdout: last N weeks of train.csv. Note: train.csv ends in late Oct 2012,
# so a window shorter than ~48 weeks contains no Thanksgiving or Christmas.
TEST_WEEKS = 39
FORECAST_HORIZON = 4        # weeks ahead forecast from each origin
ORIGIN_STEP = 4             # weeks between rolling forecast origins

# Baselines
RECENT_AVG_WINDOWS = [4, 8]  # "average of the last N weeks"

# Global gradient-boosting model features
LAGS = [1, 2, 52]            # sales N weeks before the target week
ROLLING_WINDOWS = [4, 8]     # rolling-mean lengths (weeks)

# Holt-Winters / ETS is run on the largest series only (all ~3,000 is slow)
ETS_TOP_N_SERIES = 100

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Inventory (Part 3)
# ---------------------------------------------------------------------------
SERVICE_LEVELS = [0.90, 0.95, 0.99]

# Assumption (to be set and labeled in the README): cost of one dollar of lost
# sales relative to one dollar of leftover stock. Several values are tested to
# show the trade-off rather than one "right" answer.
UNDERSTOCK_TO_OVERSTOCK_COST_RATIOS = [1, 3, 5]
