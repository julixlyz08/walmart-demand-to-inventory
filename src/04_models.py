"""Models that should beat the baselines: Holt-Winters per series and one
global gradient-boosting model across all series.

Same shape as the baselines in 03_baselines.py:

    forecast(history, targets) -> pd.Series   (one value per target row)

with one addition: a forecaster may return NaN for rows it does not cover.
Only Holt-Winters does this (it runs on the largest series, and only once two
full years of history exist). 05_backtest.py compares methods on the rows
every method covers, and also scores each method on all of its own rows.

No leakage: every feature for a target week is computed from weeks up to the
origin (the last week in `history`), plus calendar facts about the target week
(week of year, holiday flag) that are known in advance. Store and department
identity, store type and size are fixed. See check_no_leakage() below.
"""

import time
import warnings
from importlib import import_module

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing

import config

KEY = ["Store", "Dept"]
WEEK = pd.Timedelta(weeks=1)
HOLIDAY_CODES = {"Normal week": 0, **{name: i + 1 for i, name in enumerate(config.HOLIDAY_WEEKS)}}
TYPE_CODES = {"A": 0, "B": 1, "C": 2}
CATEGORICAL = ["Store", "Dept", "store_type", "holiday_code"]


# ---------------------------------------------------------------------------
# Holt-Winters (exponential smoothing with trend and yearly seasonality)
# ---------------------------------------------------------------------------
def holt_winters(history: pd.DataFrame, targets: pd.DataFrame,
                 top_n: int = config.ETS_TOP_N_SERIES) -> pd.Series:
    """Additive Holt-Winters with a damped trend and a 52-week season, fitted
    separately to each of the `top_n` largest store-department series.

    A series qualifies if it has a record in every week of the history and the
    history holds at least two full seasons (104 weeks). Other rows get NaN.
    """
    origin = history["Date"].max()
    out = pd.Series(np.nan, index=targets.index, name="forecast")
    wide = history.pivot_table(index="Date", columns=KEY, values="Weekly_Sales")
    wide = wide.reindex(pd.date_range(history["Date"].min(), origin, freq="7D"))
    if len(wide) < 2 * config.SEASON_LENGTH:
        return out

    complete = wide.columns[wide.notna().all()]
    top = wide[complete].sum().nlargest(top_n).index
    wanted = set(map(tuple, targets[KEY].drop_duplicates().to_numpy()))
    horizon = ((targets["Date"] - origin) / WEEK).round().astype(int)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence warnings on a few series
        for pair in top:
            if pair not in wanted:
                continue
            rows = (targets["Store"] == pair[0]) & (targets["Dept"] == pair[1])
            fit = ExponentialSmoothing(
                wide[pair].to_numpy(), trend="add", damped_trend=True, seasonal="add",
                seasonal_periods=config.SEASON_LENGTH, initialization_method="estimated",
            ).fit()
            path = fit.forecast(horizon[rows].max())
            out[rows] = path[horizon[rows].to_numpy() - 1]
    return out


# ---------------------------------------------------------------------------
# Global gradient-boosting model
# ---------------------------------------------------------------------------
class _Panel:
    """All series on one weekly grid: Y[pair, week] = sales (NaN if no record).

    Only history fills Y, so nothing after the origin can enter a feature.
    Calendar arrays cover history and target weeks (known in advance).
    """

    def __init__(self, history: pd.DataFrame, targets: pd.DataFrame):
        rows = pd.concat([history, targets.drop(columns="Weekly_Sales", errors="ignore")], ignore_index=True)
        self.start = history["Date"].min()
        self.origin_t = int(self.t_of(history["Date"].max()))
        n_weeks = int(self.t_of(rows["Date"].max())) + 1

        pairs = rows.groupby(KEY).agg(store_type=("Type", "first"), Size=("Size", "first")).reset_index()
        self.pairs = pairs.assign(store_type=pairs["store_type"].map(TYPE_CODES))
        self.pair_index = pd.Series(np.arange(len(pairs)), index=pd.MultiIndex.from_frame(pairs[KEY]))

        self.Y = np.full((len(pairs), n_weeks), np.nan)
        self.Y[self.p_of(history), self.t_of(history["Date"])] = history["Weekly_Sales"].to_numpy()

        # Running sums for rolling means: sum and count of observed weeks up to t
        filled = np.nan_to_num(self.Y)
        seen = ~np.isnan(self.Y)
        self.csum = np.concatenate([np.zeros((len(pairs), 1)), filled.cumsum(axis=1)], axis=1)
        self.ccnt = np.concatenate([np.zeros((len(pairs), 1)), seen.cumsum(axis=1)], axis=1)

        cal = rows.groupby("Date").agg(woy=("week_of_year", "first"), hol=("holiday_name", "first"))
        cal = cal.reindex(pd.date_range(self.start, periods=n_weeks, freq="7D"))
        self.week_of_year = cal["woy"].to_numpy(dtype=float)
        self.holiday_code = cal["hol"].map(HOLIDAY_CODES).to_numpy(dtype=float)

        self.markdown = np.full_like(self.Y, np.nan)
        if config.GBM_USE_MARKDOWNS:
            md = rows.dropna(subset=["markdown_total"])
            self.markdown[self.p_of(md), self.t_of(md["Date"])] = md["markdown_total"].to_numpy()

    def t_of(self, dates):
        return np.asarray(np.round((dates - self.start) / WEEK)).astype(int)

    def p_of(self, df: pd.DataFrame) -> np.ndarray:
        return self.pair_index.loc[pd.MultiIndex.from_frame(df[KEY])].to_numpy()

    def _at(self, p, t):
        """Y[p, t], NaN where t < 0."""
        return np.where(t >= 0, self.Y[p, np.clip(t, 0, None)], np.nan)

    def _rolling_mean(self, p, end, window):
        """Mean of observed weeks in (end - window, end]; NaN if none or end < 0."""
        hi = np.clip(end + 1, 0, None)
        lo = np.clip(end + 1 - window, 0, None)
        n = self.ccnt[p, hi] - self.ccnt[p, lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where((end >= 0) & (n > 0), (self.csum[p, hi] - self.csum[p, lo]) / n, np.nan)

    def features(self, p: np.ndarray, o: np.ndarray, h: np.ndarray) -> pd.DataFrame:
        """Features for pair p, forecast made at week o, for target week o + h.
        Sales are read only at weeks <= o."""
        t = o + h
        s = config.SEASON_LENGTH
        f = {"horizon": h}
        for k in config.LAST_WEEKS:
            f[f"last_week_{k}"] = self._at(p, o - (k - 1))
        for w in config.ROLLING_WINDOWS:
            f[f"rolling_mean_{w}"] = self._rolling_mean(p, o, w)
        # Same week last year (known when h <= 52), and the level a year before the origin,
        # so the model can compare this year's level with last year's
        f["same_week_last_year"] = np.where(t - s <= o, self._at(p, t - s), np.nan)
        f["rolling_mean_4_last_year"] = self._rolling_mean(p, o - s, 4)
        f["week_of_year"] = self.week_of_year[t]
        f["holiday_code"] = self.holiday_code[t]
        f["Store"] = self.pairs["Store"].to_numpy()[p]
        f["Dept"] = self.pairs["Dept"].to_numpy()[p]
        f["store_type"] = self.pairs["store_type"].to_numpy()[p]
        f["Size"] = self.pairs["Size"].to_numpy()[p]
        if config.GBM_USE_MARKDOWNS:
            f["markdown_total_target_week"] = self.markdown[p, t]
        return pd.DataFrame(f)

    def training_set(self, max_h: int):
        """(pair, past origin, horizon) examples whose target week is inside the history.

        To save time, only every GBM_TRAIN_ORIGIN_STEP-th origin is used, except
        for target weeks within GBM_FULL_ORIGINS_NEAR_HOLIDAY weeks of a holiday,
        which keep every origin. Otherwise a stride of 2 would show each holiday
        only at odd or only at even horizons.
        """
        first_o = max(config.ROLLING_WINDOWS) - 1
        origins = np.arange(first_o, self.origin_t)
        P = len(self.pairs)
        p, o, h = (a.ravel() for a in np.meshgrid(np.arange(P), origins, np.arange(1, max_h + 1), indexing="ij"))
        t = o + h
        is_holiday = self.holiday_code > 0
        near_holiday = is_holiday.copy()
        for k in range(1, config.GBM_FULL_ORIGINS_NEAR_HOLIDAY + 1):
            near_holiday[:-k] |= is_holiday[k:]   # k weeks before a holiday
            near_holiday[k:] |= is_holiday[:-k]   # k weeks after a holiday
        on_stride = (o - first_o) % config.GBM_TRAIN_ORIGIN_STEP == 0
        keep = (t <= self.origin_t) & (on_stride | near_holiday[np.clip(t, 0, len(near_holiday) - 1)])
        p, o, h, t = p[keep], o[keep], h[keep], t[keep]
        y = self.Y[p, t]
        keep = ~np.isnan(y)
        p, o, h, t, y = p[keep], o[keep], h[keep], t[keep], y[keep]
        weight = np.where(self.holiday_code[t] > 0, config.HOLIDAY_WEIGHT, 1.0)
        return self.features(p, o, h), y, weight


def gradient_boosting(history: pd.DataFrame, targets: pd.DataFrame, return_model: bool = False):
    """One HistGradientBoostingRegressor for all store-department series.

    Trained on every past origin inside the history (direct multi-horizon: the
    horizon is a feature), with holiday weeks weighted HOLIDAY_WEIGHT times as
    in the error measure. Retrained from scratch at every call.
    """
    panel = _Panel(history, targets)
    p = panel.p_of(targets)
    t = panel.t_of(targets["Date"])
    h = t - panel.origin_t
    assert (h >= 1).all()

    X, y, w = panel.training_set(max_h=int(h.max()))
    model = HistGradientBoostingRegressor(**config.GBM_PARAMS, categorical_features=CATEGORICAL,
                                          random_state=config.RANDOM_SEED)
    model.fit(X, y, sample_weight=w)

    X_target = panel.features(p, np.full_like(p, panel.origin_t), h)
    out = pd.Series(model.predict(X_target), index=targets.index, name="forecast")
    return (out, model, X) if return_model else out


MODELS = {
    "holt_winters": holt_winters,
    "gradient_boosting": gradient_boosting,
}


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
def check_no_leakage(df: pd.DataFrame, origin: pd.Timestamp, h: int) -> None:
    """Two checks that the model cannot see past the origin:
    1. Scrambling every sales value after the origin does not change the forecasts.
    2. Every training target week, and every week a feature reads, is <= origin.
    """
    history, targets = df[df["Date"] <= origin], df[(df["Date"] > origin) & (df["Date"] <= origin + h * WEEK)]
    a = gradient_boosting(history, targets)

    scrambled = targets.assign(Weekly_Sales=np.random.default_rng(0).permutation(targets["Weekly_Sales"].to_numpy()))
    b = gradient_boosting(history, scrambled)
    assert np.allclose(a, b), "forecasts change when future sales change"

    panel = _Panel(history, targets)
    assert np.isnan(panel.Y[:, panel.origin_t + 1:]).all(), "sales after the origin are in the panel"
    print("Leakage checks passed: future sales are never read.")


def _smoke_test() -> None:
    """Forecast the last FORECAST_HORIZON weeks from one origin and compare with
    the baselines. Not the real evaluation (05_backtest.py)."""
    baselines = import_module("03_baselines").BASELINES
    df = pd.read_csv(config.WEEKLY_CSV, parse_dates=["Date"])
    h = config.FORECAST_HORIZON
    origin = df["Date"].max() - h * WEEK
    history, targets = df[df["Date"] <= origin], df[df["Date"] > origin]
    weight = np.where(targets["IsHoliday"], config.HOLIDAY_WEIGHT, 1)

    check_no_leakage(df, origin, h)

    preds = {}
    for name, f in {**baselines, **MODELS}.items():
        t0 = time.time()
        preds[name] = f(history, targets)
        print(f"  {name:<18} {time.time() - t0:5.1f} s")

    def wmae(pred, mask):
        return np.sum(weight[mask] * np.abs(targets["Weekly_Sales"][mask] - pred[mask])) / weight[mask].sum()

    covered = preds["holt_winters"].notna().to_numpy()
    print(f"\nSmoke test: origin {origin:%Y-%m-%d}, {h} weeks ahead")
    print(f"{'method':<18} {'WMAE all rows':>14} {'WMAE HW rows':>14}   (HW rows: {covered.sum():,} of {len(targets):,})")
    for name, pred in preds.items():
        everywhere = pred.notna().all()
        print(f"{name:<18} {wmae(pred, np.ones_like(covered)) if everywhere else float('nan'):>14,.0f} "
              f"{wmae(pred, covered):>14,.0f}")


if __name__ == "__main__":
    _smoke_test()
