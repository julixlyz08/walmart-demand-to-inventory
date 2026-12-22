"""Rolling-origin backtest on the last weeks of train.csv; scorecard and errors.

Design (settings in config.py):
* The test window is the last TEST_WEEKS weeks of train.csv.
* Origins start at the week before the window and move ORIGIN_STEP weeks at a
  time. From each origin every method sees only the weeks up to it and
  forecasts the next FORECAST_HORIZON weeks for every store-department row
  that has a sales record in those weeks.
* Models are refitted at every origin.

Metrics (per method):
* WMAE: mean absolute error with holiday weeks weighted HOLIDAY_WEIGHT times,
  as in the Kaggle competition.
* WAPE: sum of absolute errors / sum of absolute sales. A percentage that,
  unlike MAPE, does not blow up on weeks with sales near 0 (many here).
* Bias: sum(forecast - actual) / sum(actual). Negative = under-forecast,
  which in Part 3 means empty shelves.
* MAE in holiday weeks only, and in normal weeks only.

Holt-Winters covers only part of the rows (see 04_models.py), so the scorecard
has two parts: every method on all of its own rows, and every method on the
rows Holt-Winters covers (a like-for-like comparison).

Outputs:
* outputs/backtest_scorecard.csv  method x metric (aggregated: published)
* outputs/backtest_by_horizon.csv method x horizon (aggregated: published)
* outputs/backtest_weekly.csv     chain-wide actual and forecast per week (published)
* outputs/forecast_errors.csv     every row and method (row level: git-ignored)

Run with --quick to try 2 origins only.
"""

import sys
import time
from importlib import import_module

import numpy as np
import pandas as pd

import config

WEEK = pd.Timedelta(weeks=1)
ROW_COLS = ["Store", "Dept", "Date", "Type", "IsHoliday", "holiday_name", "Weekly_Sales"]


def all_methods() -> dict:
    return {**import_module("03_baselines").BASELINES, **import_module("04_models").MODELS}


def origins(df: pd.DataFrame) -> list[pd.Timestamp]:
    last = df["Date"].max()
    first_origin = last - config.TEST_WEEKS * WEEK
    out = []
    o = first_origin
    while o < last:
        out.append(o)
        o += config.ORIGIN_STEP * WEEK
    return out


def run(df: pd.DataFrame, origin_list: list[pd.Timestamp], methods: dict) -> pd.DataFrame:
    """Forecast every target row from every origin with every method."""
    results = []
    for i, origin in enumerate(origin_list, 1):
        end = min(origin + config.FORECAST_HORIZON * WEEK, df["Date"].max())
        history = df[df["Date"] <= origin]
        targets = df[(df["Date"] > origin) & (df["Date"] <= end)]
        # Methods get the target rows without their sales (belt and braces: none of them reads it)
        blind = targets.drop(columns="Weekly_Sales")
        base = targets[ROW_COLS].assign(origin=origin,
                                        horizon=((targets["Date"] - origin) / WEEK).round().astype(int))
        line = f"[{i:>2}/{len(origin_list)}] origin {origin:%Y-%m-%d}, {len(targets):>6,} rows:"
        for name, f in methods.items():
            t0 = time.time()
            pred = f(history, blind)
            assert pred.index.equals(targets.index)
            results.append(base.assign(method=name, forecast=pred.to_numpy()))
            line += f" {name} {time.time() - t0:.0f}s"
        print(line, flush=True)
    out = pd.concat(results, ignore_index=True)
    out = out.rename(columns={"Weekly_Sales": "actual"})
    out["error"] = out["actual"] - out["forecast"]  # positive = under-forecast (demand above forecast)
    return out


def score(rows: pd.DataFrame) -> pd.Series:
    w = np.where(rows["IsHoliday"], config.HOLIDAY_WEIGHT, 1)
    ae = rows["error"].abs()
    hol = rows["IsHoliday"]
    return pd.Series({
        "n_rows": len(rows),
        "WMAE": np.sum(w * ae) / w.sum(),
        "WAPE_pct": 100 * ae.sum() / rows["actual"].abs().sum(),
        "bias_pct": 100 * (rows["forecast"].sum() - rows["actual"].sum()) / rows["actual"].sum(),
        "MAE_holiday": ae[hol].mean(),
        "MAE_normal": ae[~hol].mean(),
    })


def scorecard(errors: pd.DataFrame) -> pd.DataFrame:
    covered = errors.dropna(subset=["forecast"])
    parts = [covered.groupby("method").apply(score, include_groups=False).assign(rows="own rows")]

    if "holt_winters" in errors["method"].unique():
        key = ["Store", "Dept", "Date"]
        hw_rows = covered.loc[covered["method"] == "holt_winters", key]
        common = covered.merge(hw_rows, on=key)
        parts.append(common.groupby("method").apply(score, include_groups=False).assign(rows="Holt-Winters rows"))

    card = pd.concat(parts).reset_index()
    best_baseline = card[(card["rows"] == "own rows") & card["method"].isin(import_module("03_baselines").BASELINES)]
    best = best_baseline["WMAE"].min()
    card["WMAE_vs_best_baseline_pct"] = np.where(card["rows"] == "own rows", 100 * (card["WMAE"] / best - 1), np.nan)
    return card[["rows", "method", "n_rows", "WMAE", "WMAE_vs_best_baseline_pct", "WAPE_pct", "bias_pct",
                 "MAE_holiday", "MAE_normal"]]


def by_horizon(errors: pd.DataFrame) -> pd.DataFrame:
    e = errors.dropna(subset=["forecast"])
    return (e.groupby(["method", "horizon"]).apply(score, include_groups=False)
             .reset_index()[["method", "horizon", "n_rows", "WMAE", "WAPE_pct", "bias_pct"]])


def weekly(errors: pd.DataFrame) -> pd.DataFrame:
    """Chain-wide totals per week (only methods that cover every row)."""
    full = errors.groupby("method")["forecast"].apply(lambda s: s.notna().all())
    e = errors[errors["method"].isin(full[full].index)]
    w = e.groupby(["Date", "holiday_name", "method"]).agg(actual=("actual", "sum"), forecast=("forecast", "sum"))
    w["error_pct"] = 100 * (w["forecast"] / w["actual"] - 1)
    return w.reset_index()


def main() -> None:
    quick = "--quick" in sys.argv
    config.ensure_dirs()
    df = pd.read_csv(config.WEEKLY_CSV, parse_dates=["Date"])
    origin_list = origins(df)
    if quick:
        origin_list = origin_list[:1] + origin_list[-1:]  # one with Thanksgiving, one recent
    print(f"Backtest: {len(origin_list)} origins from {origin_list[0]:%Y-%m-%d}, "
          f"{config.FORECAST_HORIZON} weeks ahead, test window {config.TEST_WEEKS} weeks"
          + (" (QUICK: not saved)" if quick else ""))

    t0 = time.time()
    errors = run(df, origin_list, all_methods())
    print(f"Done in {(time.time() - t0) / 60:.1f} min")

    card = scorecard(errors)
    pd.set_option("display.width", 160)
    print("\nScorecard (lower is better; bias < 0 = under-forecast):")
    print(card.round(1).to_string(index=False))
    print("\nHoliday weeks in the test window:",
          ", ".join(sorted(errors.loc[errors["IsHoliday"], "Date"].dt.strftime("%Y-%m-%d").unique())))
    if quick:
        return

    card.to_csv(config.BACKTEST_SCORECARD_CSV, index=False)
    by_horizon(errors).to_csv(config.BACKTEST_BY_HORIZON_CSV, index=False)
    weekly(errors).to_csv(config.BACKTEST_WEEKLY_CSV, index=False, date_format="%Y-%m-%d")
    errors.to_csv(config.FORECAST_ERRORS_CSV, index=False, date_format="%Y-%m-%d")
    print(f"\nSaved scorecard, by-horizon and weekly tables, and {len(errors):,} error rows "
          f"to {config.OUTPUTS_DIR.relative_to(config.ROOT)}/")


if __name__ == "__main__":
    main()
