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
FORECAST_ERRORS_CSV = OUTPUTS_DIR / "forecast_errors.csv"  # row level: git-ignored
BACKTEST_WEEKLY_CSV = OUTPUTS_DIR / "backtest_weekly.csv"   # chain totals per week and method
BACKTEST_BY_HORIZON_CSV = OUTPUTS_DIR / "backtest_by_horizon.csv"
SAFETY_STOCK_CSV = OUTPUTS_DIR / "safety_stock.csv"
HOLIDAY_TRADEOFF_CSV = OUTPUTS_DIR / "holiday_tradeoff.csv"
SAFETY_STOCK_CHECK_CSV = OUTPUTS_DIR / "safety_stock_out_of_sample.csv"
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

# Holdout: last N weeks of train.csv (2011-11-04 to 2012-10-26 with 52).
# train.csv ends in late Oct 2012, so a window shorter than ~48 weeks would
# contain no Thanksgiving or Christmas; 52 holds one of each of the 4 holidays.
TEST_WEEKS = 52
FORECAST_HORIZON = 4        # weeks ahead forecast from each origin
ORIGIN_STEP = 4             # weeks between rolling forecast origins
# With 52 / 4 / 4: 13 origins, each forecasting the next 4 weeks, so every
# test week is forecast exactly once (at horizon 1, 2, 3 or 4).

# Baselines
RECENT_AVG_WINDOWS = [4, 8]  # "average of the last N weeks"

# Global gradient-boosting model features. A forecast made at the origin for
# h weeks ahead can only use weeks up to the origin, so "lag 1 and 2" means the
# last two weeks known at the origin (lag h and h+1 from the target week).
LAST_WEEKS = [1, 2]          # 1 = the origin week itself, 2 = the week before
ROLLING_WINDOWS = [4, 8]     # rolling means ending at the origin (weeks)
# The seasonal lag (52 weeks before the target) is SEASON_LENGTH.

# Markdowns in features.csv are reported per week, and nothing says whether they
# were planned in advance or recorded after the fact. Off by default so the
# model cannot learn from same-week information that might not be known at the
# origin; the backtest can compare a version with them switched on.
GBM_USE_MARKDOWNS = False

GBM_PARAMS = dict(
    loss="absolute_error",   # the competition scores absolute errors
    max_iter=300,
    learning_rate=0.1,
    max_leaf_nodes=63,
    min_samples_leaf=50,
    early_stopping=False,    # a random validation split would mix weeks in time
)
GBM_TRAIN_ORIGIN_STEP = 2    # weeks between training origins; 2 was as accurate as 1 and ~40% faster (2 test origins)
# ...but target weeks this close to a holiday keep every origin, so each holiday
# is seen at every horizon (with a stride of 2 it was seen at only half of them)
GBM_FULL_ORIGINS_NEAR_HOLIDAY = 1

# Holt-Winters / ETS is run on the largest series only (all ~3,000 is slow).
# It needs two full seasons (104 weeks) of history before the origin.
ETS_TOP_N_SERIES = 100

RANDOM_SEED = 42

# ---------------------------------------------------------------------------
# Inventory (Part 3)
# ---------------------------------------------------------------------------
SERVICE_LEVELS = [0.90, 0.95, 0.99]

# Safety stock is sized from this method's backtest errors; the other method is
# shown once alongside for comparison (it did better in holiday weeks).
INVENTORY_METHOD = "gradient_boosting"
INVENTORY_COMPARE_METHOD = "seasonal_naive"

# Kaggle's "Christmas" week is the week AFTER Christmas; the real peak is the
# week before. Part 3 adds that week as its own group (forecasts and the
# backtest score keep Kaggle's flag).
PRE_CHRISTMAS = "Pre-Christmas"

# Relative errors (error / forecast) are estimated only on rows forecast at or
# above this many dollars a week: below it the ratio explodes. These rows hold
# ~99.6% of sales. Every row is still used when stock levels are evaluated.
MIN_FORECAST_FOR_RATIO = 1000

# Assumption (to be set and labeled in the README): cost of one dollar of lost
# sales relative to one dollar of leftover stock. Several values are tested to
# show the trade-off rather than one "right" answer.
UNDERSTOCK_TO_OVERSTOCK_COST_RATIOS = [1, 3, 5]
