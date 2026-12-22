"""Part 3 — from forecast errors to safety stock and the holiday trade-off.

Input: outputs/forecast_errors.csv from 05_backtest.py (actual, forecast and
error = actual - forecast for every store-department-week of the test window).

Set-up and assumptions (settings in config.py):
* Sales data are dollars, not units, so stock is measured in dollars of sales.
* A store-department stocks forecast x (1 + k) for the week; k is the safety
  stock as a share of the forecast. Negative forecasts or sales (returns)
  count as 0 when stock is compared with demand.
* Service level = share of store-department-weeks in which demand is at or
  below the stock (no empty shelf that week).
* k for service level s is set two ways from the relative errors
  r = error / forecast (rows forecast >= MIN_FORECAST_FOR_RATIO):
    - normal formula:   k = z(s) x std(r)        (the textbook rule)
    - empirical:        k = s-th percentile of r (no bell-curve assumption)
* Week groups: Normal week, Kaggle's four holidays, and the week before
  Christmas (PRE_CHRISTMAS), which Kaggle does not flag but is the busiest
  week of the year. In the test window each holiday group is a single week.

Outputs:
* outputs/safety_stock.csv              k by service level: overall, by week
  group, by store type, by department; plus the comparison method
* outputs/safety_stock_out_of_sample.csv  k set on the first half of the
  normal weeks, checked on the second half
* outputs/holiday_tradeoff.csv          lost sales vs leftover stock in each
  holiday week, for stocking at the forecast or with normal-week safety stock
"""

import numpy as np
import pandas as pd
from scipy.stats import norm

import config

WEEK = pd.Timedelta(weeks=1)
HOLIDAY_GROUPS = [*config.HOLIDAY_WEEKS, config.PRE_CHRISTMAS]


def load() -> pd.DataFrame:
    e = pd.read_csv(config.FORECAST_ERRORS_CSV, parse_dates=["Date"])
    pre_christmas = {pd.Timestamp(d) - WEEK for d in config.HOLIDAY_WEEKS["Christmas"]}
    e["week_group"] = np.where(e["Date"].isin(pre_christmas), config.PRE_CHRISTMAS, e["holiday_name"])
    return e


# ---------------------------------------------------------------------------
# Safety stock factors
# ---------------------------------------------------------------------------
def ratios(e: pd.DataFrame) -> pd.Series:
    ok = e["forecast"] >= config.MIN_FORECAST_FOR_RATIO
    return (e.loc[ok, "error"] / e.loc[ok, "forecast"])


def safety_factors(e: pd.DataFrame) -> dict:
    """k for every service level, by both rules, from the rows in e."""
    r = ratios(e)
    out = {"n_rows": len(r), "rel_error_std": r.std(), "rel_error_median": r.median()}
    for s in config.SERVICE_LEVELS:
        out[f"k_normal_{s:.0%}"] = norm.ppf(s) * r.std()
        out[f"k_empirical_{s:.0%}"] = r.quantile(s)
    return out


def stock_levels(e: pd.DataFrame, k) -> pd.DataFrame:
    """Lost sales and leftover stock when every row stocks forecast x (1 + k)."""
    stock = e["forecast"].clip(lower=0) * (1 + k)
    demand = e["actual"].clip(lower=0)
    return pd.DataFrame({
        "stock": stock,
        "lost_sales": (demand - stock).clip(lower=0),
        "leftover": (stock - demand).clip(lower=0),
        "in_stock": demand <= stock,
    })


def safety_stock_table(e: pd.DataFrame, compare: pd.DataFrame) -> pd.DataFrame:
    rows = []

    def add(level, group, part, method=config.INVENTORY_METHOD):
        f = safety_factors(part)
        # Achieved service and chain-wide extra stock per week, using the empirical k on these same rows
        for s in config.SERVICE_LEVELS:
            k = f[f"k_empirical_{s:.0%}"]
            f[f"extra_stock_per_week_$M_{s:.0%}"] = (part["forecast"].clip(lower=0) * k).sum() / part["Date"].nunique() / 1e6
            f[f"in_stock_normal_rule_{s:.0%}"] = stock_levels(part, f[f"k_normal_{s:.0%}"])["in_stock"].mean()
        rows.append({"level": level, "group": group, "method": method, **f})

    add("overall", "all weeks", e)
    for g in ["Normal week", *HOLIDAY_GROUPS]:
        add("week group", g, e[e["week_group"] == g])
    add("week group", "all holiday weeks (incl. pre-Christmas)", e[e["week_group"] != "Normal week"])
    for t, part in e.groupby("Type"):
        add("store type, normal weeks", t, part[part["week_group"] == "Normal week"])
        add("store type, holiday weeks", t, part[part["week_group"] != "Normal week"])
    for d, part in e[e["week_group"] == "Normal week"].groupby("Dept"):
        if (part["forecast"] >= config.MIN_FORECAST_FOR_RATIO).sum() >= 100:
            add("department, normal weeks", d, part)

    add("overall", "all weeks", compare, config.INVENTORY_COMPARE_METHOD)
    add("week group", "Normal week", compare[compare["week_group"] == "Normal week"], config.INVENTORY_COMPARE_METHOD)
    add("week group", "all holiday weeks (incl. pre-Christmas)",
        compare[compare["week_group"] != "Normal week"], config.INVENTORY_COMPARE_METHOD)
    return pd.DataFrame(rows)


def out_of_sample_check(e: pd.DataFrame) -> pd.DataFrame:
    """Set k on the first half of the normal weeks, then see what service it
    actually delivers on the second half (the rules above are in-sample)."""
    normal = e[e["week_group"] == "Normal week"]
    split = normal["Date"].sort_values().unique()[normal["Date"].nunique() // 2]
    first, second = normal[normal["Date"] < split], normal[normal["Date"] >= split]
    f = safety_factors(first)
    rows = []
    for s in config.SERVICE_LEVELS:
        for rule in ["normal", "empirical"]:
            k = f[f"k_{rule}_{s:.0%}"]
            res = stock_levels(second, k)
            rows.append({"target_service": s, "rule": rule, "k": k,
                         "achieved_service": res["in_stock"].mean(),
                         "calibration_weeks": f"{first['Date'].min():%Y-%m-%d} to {first['Date'].max():%Y-%m-%d}",
                         "test_weeks": f"{second['Date'].min():%Y-%m-%d} to {second['Date'].max():%Y-%m-%d}"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Holiday trade-off
# ---------------------------------------------------------------------------
def holiday_tradeoff(e: pd.DataFrame) -> pd.DataFrame:
    """In each holiday week, compare stocking policies whose safety stock was
    set on NORMAL weeks only (what a planner would carry if holidays were
    treated like any other week). Costs are in relative units: one dollar of
    leftover stock costs 1, one dollar of lost sales costs `ratio`."""
    f = safety_factors(e[e["week_group"] == "Normal week"])
    policies = {"forecast only": 0.0,
                **{f"+ safety stock {s:.0%}": f[f"k_empirical_{s:.0%}"] for s in config.SERVICE_LEVELS}}
    rows = []
    for g in HOLIDAY_GROUPS:
        part = e[e["week_group"] == g]
        if part.empty:
            continue
        sales = part["actual"].clip(lower=0).sum()
        for name, k in policies.items():
            res = stock_levels(part, k)
            row = {"week_group": g, "Date": part["Date"].iloc[0], "policy": name, "k": k,
                   "in_stock_share": res["in_stock"].mean(),
                   "lost_sales_pct_of_sales": 100 * res["lost_sales"].sum() / sales,
                   "leftover_pct_of_sales": 100 * res["leftover"].sum() / sales}
            for ratio in config.UNDERSTOCK_TO_OVERSTOCK_COST_RATIOS:
                row[f"cost_ratio_{ratio}"] = ratio * row["lost_sales_pct_of_sales"] + row["leftover_pct_of_sales"]
            rows.append(row)
    out = pd.DataFrame(rows)
    for ratio in config.UNDERSTOCK_TO_OVERSTOCK_COST_RATIOS:
        col = f"cost_ratio_{ratio}"
        out[f"cheapest_at_ratio_{ratio}"] = out[col] == out.groupby("week_group")[col].transform("min")
    return out


# ---------------------------------------------------------------------------
def main() -> None:
    config.ensure_dirs()
    pd.set_option("display.width", 200)
    errors = load()
    e = errors[errors["method"] == config.INVENTORY_METHOD]
    compare = errors[errors["method"] == config.INVENTORY_COMPARE_METHOD]

    table = safety_stock_table(e, compare)
    table.to_csv(config.SAFETY_STOCK_CSV, index=False)
    pct = [c for c in table.columns if c.startswith("k_")]

    print("SAFETY STOCK as % of forecast, by week group (gradient boosting errors)")
    wg = table[(table["level"].isin(["overall", "week group"])) & (table["method"] == config.INVENTORY_METHOD)]
    print((wg.set_index("group")[pct] * 100).round(1).to_string())

    print("\nWith the normal formula, share of store-dept-weeks actually in stock (target 90 / 95 / 99%):")
    cols = [f"in_stock_normal_rule_{s:.0%}" for s in config.SERVICE_LEVELS]
    print((wg.set_index("group")[cols] * 100).round(1).to_string())

    print("\nExtra stock carried, chain-wide $M per week (empirical rule):")
    cols = [f"extra_stock_per_week_$M_{s:.0%}" for s in config.SERVICE_LEVELS]
    print(wg.set_index("group")[cols].round(1).to_string())

    print("\nBy store type (empirical k, % of forecast):")
    st = table[table["level"].str.startswith("store type")]
    print((st.set_index(["level", "group"])[[c for c in pct if "empirical" in c]] * 100).round(1).to_string())

    dept = table[table["level"] == "department, normal weeks"].sort_values("k_empirical_95%", ascending=False)
    print(f"\nDepartments, normal weeks: 95% safety stock ranges from {dept['k_empirical_95%'].min():.0%} "
          f"to {dept['k_empirical_95%'].max():.0%} of forecast ({len(dept)} departments). Highest 5:")
    print((dept.head(5).set_index("group")[[c for c in pct if "empirical" in c]] * 100).round(1).to_string())

    print(f"\nCompared with {config.INVENTORY_COMPARE_METHOD} errors (empirical k, % of forecast):")
    cmp_ = table[table["group"].isin(["all weeks", "Normal week", "all holiday weeks (incl. pre-Christmas)"])
                 & table["level"].isin(["overall", "week group"])]
    print((cmp_.set_index(["group", "method"])[[c for c in pct if "empirical" in c]] * 100).round(1).to_string())

    check = out_of_sample_check(e)
    check.to_csv(config.SAFETY_STOCK_CHECK_CSV, index=False)
    print("\nOUT-OF-SAMPLE CHECK (normal weeks): k set on the first half, service achieved on the second half")
    print(check[["target_service", "rule", "k", "achieved_service"]].round(3).to_string(index=False))

    trade = holiday_tradeoff(e)
    trade.to_csv(config.HOLIDAY_TRADEOFF_CSV, index=False, date_format="%Y-%m-%d")
    print("\nHOLIDAY TRADE-OFF: safety stock set on normal weeks, applied in each holiday week")
    print("(lost sales and leftover stock as % of that week's sales; cost = ratio x lost + leftover)")
    show = ["week_group", "policy", "in_stock_share", "lost_sales_pct_of_sales", "leftover_pct_of_sales",
            *[f"cost_ratio_{r}" for r in config.UNDERSTOCK_TO_OVERSTOCK_COST_RATIOS]]
    print(trade[show].round(2).to_string(index=False))
    print(f"\nSaved {', '.join(p.name for p in [config.SAFETY_STOCK_CSV, config.SAFETY_STOCK_CHECK_CSV, config.HOLIDAY_TRADEOFF_CSV])}")


if __name__ == "__main__":
    main()
