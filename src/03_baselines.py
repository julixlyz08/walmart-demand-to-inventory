"""Simple forecasts to beat: seasonal naive and recent averages.

Every forecaster in this project (here and in 04_models.py) has the same shape,
so 05_backtest.py can call them all the same way:

    forecast(history, targets) -> pd.Series

* history: rows of data/processed/weekly.csv with Date <= the forecast origin.
  The origin is history["Date"].max(); nothing after it may be used.
* targets: the rows to forecast (at least Store, Dept, Date; all Date > origin).
  It may carry columns known in advance (calendar, holiday flags) but never
  Weekly_Sales.
* returns: forecast of Weekly_Sales, one value per target row, same index.

A store-department pair with no history at all is forecast as 0.

The file name starts with a number, so other scripts load it with
importlib.import_module("03_baselines") rather than a plain import.
"""

import numpy as np
import pandas as pd

import config

KEY = ["Store", "Dept"]
WEEK = pd.Timedelta(weeks=1)


def _check(history: pd.DataFrame, targets: pd.DataFrame) -> pd.Timestamp:
    origin = history["Date"].max()
    assert (targets["Date"] > origin).all(), "targets must be after the last history week"
    return origin


def recent_average(history: pd.DataFrame, targets: pd.DataFrame, window: int) -> pd.Series:
    """Mean sales of the pair over the last `window` calendar weeks up to the origin.

    Weeks with no record are skipped (mean of what was observed). If the pair
    has no record in that window, the forecast is 0. The same value is used
    for every horizon.
    """
    origin = _check(history, targets)
    recent = history[history["Date"] > origin - window * WEEK]
    level = recent.groupby(KEY)["Weekly_Sales"].mean().rename("forecast")
    out = targets[KEY].join(level, on=KEY)["forecast"].fillna(0.0)
    return out


def seasonal_naive(history: pd.DataFrame, targets: pd.DataFrame,
                   fallback_window: int = config.RECENT_AVG_WINDOWS[0]) -> pd.Series:
    """Sales of the same pair 52 weeks earlier (364 days: same weekday, and in
    this data the same holiday week every year).

    If that week is missing for the pair, fall back to the recent average over
    `fallback_window` weeks.
    """
    _check(history, targets)
    lag = config.SEASON_LENGTH * WEEK
    last_year = history[KEY + ["Date", "Weekly_Sales"]].assign(Date=lambda d: d["Date"] + lag)
    assert (targets["Date"] - lag <= history["Date"].max()).all(), "horizon longer than a season"

    out = targets[KEY + ["Date"]].merge(last_year, on=KEY + ["Date"], how="left")["Weekly_Sales"]
    out.index = targets.index
    missing = out.isna()
    if missing.any():
        out[missing] = recent_average(history, targets[missing], fallback_window)
    return out.rename("forecast")


def seasonal_naive_fallback_share(history: pd.DataFrame, targets: pd.DataFrame) -> float:
    """Share of target rows where seasonal_naive had to use its fallback."""
    lag = config.SEASON_LENGTH * WEEK
    have = set(zip(history["Store"], history["Dept"], history["Date"] + lag))
    return float(np.mean([k not in have for k in zip(targets["Store"], targets["Dept"], targets["Date"])]))


# Name -> forecaster, all with the (history, targets) signature
BASELINES = {
    "seasonal_naive": seasonal_naive,
    **{f"recent_avg_{w}": (lambda h, t, w=w: recent_average(h, t, w)) for w in config.RECENT_AVG_WINDOWS},
}


def _smoke_test() -> None:
    """Forecast the last FORECAST_HORIZON weeks from one origin, to check the
    functions run and give sensible numbers. Not the real evaluation (05_backtest.py)."""
    df = pd.read_csv(config.WEEKLY_CSV, parse_dates=["Date"])
    h = config.FORECAST_HORIZON
    origin = df["Date"].max() - h * WEEK
    history, targets = df[df["Date"] <= origin], df[df["Date"] > origin]
    actual = targets["Weekly_Sales"]
    weight = np.where(targets["IsHoliday"], config.HOLIDAY_WEIGHT, 1)

    print(f"Smoke test: origin {origin:%Y-%m-%d}, {h} weeks ahead, {len(targets):,} target rows")
    print(f"Seasonal naive fallback used for {seasonal_naive_fallback_share(history, targets):.1%} of rows")
    for name, f in BASELINES.items():
        pred = f(history, targets)
        assert pred.index.equals(targets.index) and pred.notna().all()
        wmae = np.sum(weight * np.abs(actual - pred)) / weight.sum()
        print(f"  {name:<16} WMAE {wmae:>9,.0f}")


if __name__ == "__main__":
    _smoke_test()
