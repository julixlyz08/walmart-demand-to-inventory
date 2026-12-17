"""Part 1 — what drives weekly sales: seasonality, concentration, store type, volatility.

Reads data/processed/weekly.csv (from 01_build_dataset.py) and writes one
aggregated table per question to outputs/. Charts are drawn in charts.py.

1. How seasonal is demand?  -> week-of-year pattern and each holiday's lift
2. How concentrated is it?  -> Pareto of departments
3. Does it differ by store type and size?
4. Which departments are the most volatile? (inputs to Part 3)

All sales figures are in dollars of Weekly_Sales, summed over every store and
department unless a table says otherwise.
"""

import numpy as np
import pandas as pd

import config

pd.set_option("display.width", 140)


def load() -> pd.DataFrame:
    return pd.read_csv(config.WEEKLY_CSV, parse_dates=["Date"])


def weekly_totals(df: pd.DataFrame) -> pd.DataFrame:
    """Chain-wide sales per week, with its calendar columns."""
    return (df.groupby("Date")
              .agg(sales=("Weekly_Sales", "sum"), year=("year", "first"),
                   week_of_year=("week_of_year", "first"), holiday_name=("holiday_name", "first"))
              .reset_index())


# ---------------------------------------------------------------------------
# 1. Seasonality
# ---------------------------------------------------------------------------
def week_of_year_pattern(weeks: pd.DataFrame) -> pd.DataFrame:
    """Sales by week of year for each year, the average over years, and an index (100 = average week)."""
    table = weeks.pivot_table(index="week_of_year", columns="year", values="sales")
    table.columns = [f"sales_{c}" for c in table.columns]
    table["sales_avg"] = table.mean(axis=1)
    table["n_years"] = table.filter(like="sales_20").notna().sum(axis=1)
    table["index_vs_avg_week"] = 100 * table["sales_avg"] / weeks["sales"].mean()
    holiday = weeks[weeks["holiday_name"] != "Normal week"].groupby("week_of_year")["holiday_name"].first()
    table["holiday_name"] = holiday.reindex(table.index).fillna("")
    return table.reset_index()


def holiday_lift(weeks: pd.DataFrame) -> pd.DataFrame:
    """Each holiday week's sales compared with two baselines:
    - the average normal (non-holiday) week of the same year,
    - the average of the 4 normal weeks just before it (fewer at the start of the data).
    """
    normal = weeks[weeks["holiday_name"] == "Normal week"]
    year_avg = normal.groupby("year")["sales"].mean()
    rows = []
    for _, w in weeks[weeks["holiday_name"] != "Normal week"].iterrows():
        before = normal[normal["Date"] < w["Date"]].tail(4)
        rows.append({
            "holiday_name": w["holiday_name"], "Date": w["Date"], "sales": w["sales"],
            "lift_vs_year_avg_pct": 100 * (w["sales"] / year_avg[w["year"]] - 1),
            "lift_vs_prev_4_weeks_pct": 100 * (w["sales"] / before["sales"].mean() - 1),
            "n_prev_weeks": len(before),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Concentration
# ---------------------------------------------------------------------------
def dept_pareto(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    dept = (df.groupby("Dept")
              .agg(sales=("Weekly_Sales", "sum"), n_stores=("Store", "nunique"))
              .sort_values("sales", ascending=False).reset_index())
    dept["share_pct"] = 100 * dept["sales"] / dept["sales"].sum()
    dept["cum_share_pct"] = dept["share_pct"].cumsum()
    dept["rank"] = np.arange(1, len(dept) + 1)

    n_top = int(np.ceil(config.PARETO_TOP_SHARE * len(dept)))
    summary = {
        "n_depts": len(dept),
        "n_top": n_top,
        "top_share_pct": dept["share_pct"].head(n_top).sum(),
        "depts_for_50pct": int((dept["cum_share_pct"] < 50).sum() + 1),
        "depts_for_80pct": int((dept["cum_share_pct"] < 80).sum() + 1),
    }
    return dept, summary


# ---------------------------------------------------------------------------
# 3. Store type and size
# ---------------------------------------------------------------------------
def store_table(df: pd.DataFrame) -> pd.DataFrame:
    weeks = df["Date"].nunique()
    stores = (df.groupby("Store")
                .agg(Type=("Type", "first"), Size=("Size", "first"), sales=("Weekly_Sales", "sum"),
                     n_depts=("Dept", "nunique"))
                .reset_index())
    stores["avg_weekly_sales"] = stores["sales"] / weeks
    stores["weekly_sales_per_sqft"] = stores["avg_weekly_sales"] / stores["Size"]
    return stores.drop(columns="sales").sort_values("avg_weekly_sales", ascending=False)


def store_type_table(stores: pd.DataFrame, df: pd.DataFrame) -> pd.DataFrame:
    by_type = (stores.groupby("Type")
                     .agg(n_stores=("Store", "size"),
                          size_median=("Size", "median"), size_min=("Size", "min"), size_max=("Size", "max"),
                          avg_weekly_sales_per_store=("avg_weekly_sales", "mean"),
                          weekly_sales_per_sqft=("weekly_sales_per_sqft", "median"),
                          n_depts_median=("n_depts", "median")))
    by_type["share_of_sales_pct"] = 100 * df.groupby("Type")["Weekly_Sales"].sum() / df["Weekly_Sales"].sum()

    # Is the holiday lift the same for every store type? (Thanksgiving, the clearest spike)
    t = df.groupby(["Type", "Date", "holiday_name"])["Weekly_Sales"].sum().reset_index()
    normal = t[t["holiday_name"] == "Normal week"].groupby("Type")["Weekly_Sales"].mean()
    thanks = t[t["holiday_name"] == "Thanksgiving"].groupby("Type")["Weekly_Sales"].mean()
    by_type["thanksgiving_lift_pct"] = 100 * (thanks / normal - 1)
    return by_type.reset_index()


# ---------------------------------------------------------------------------
# 4. Volatility
# ---------------------------------------------------------------------------
def dept_volatility(df: pd.DataFrame) -> pd.DataFrame:
    """Two coefficients of variation (std / mean of weekly sales) per department:
    - cv_chain: the department's chain-wide weekly total (what a central buyer sees),
    - cv_series_median: median over its store-department series (what one store sees).
    Only series with at least VOLATILITY_MIN_WEEKS weeks and positive mean sales count.
    CV mixes predictable seasonality with noise; Part 3 uses forecast errors instead.
    """
    chain = df.groupby(["Dept", "Date"])["Weekly_Sales"].sum().groupby("Dept")
    out = pd.DataFrame({
        "n_weeks": chain.size(),
        "mean_weekly_sales": chain.mean(),
        "cv_chain": chain.std() / chain.mean(),
    })

    s = df.groupby(["Store", "Dept"])["Weekly_Sales"].agg(["size", "mean", "std"])
    s = s[(s["size"] >= config.VOLATILITY_MIN_WEEKS) & (s["mean"] > 0)]
    s["cv"] = s["std"] / s["mean"]
    out["cv_series_median"] = s.groupby("Dept")["cv"].median()
    out["n_series"] = s.groupby("Dept").size()
    out["n_series"] = out["n_series"].fillna(0).astype(int)

    # Size of the department, so small departments can be filtered out of the ranking
    total = df.groupby("Dept")["Weekly_Sales"].sum()
    out["share_of_chain_sales_pct"] = 100 * total / df["Weekly_Sales"].sum()

    out = out[(out["n_weeks"] >= config.VOLATILITY_MIN_WEEKS) & (out["mean_weekly_sales"] > 0)]
    return out.sort_values("cv_chain", ascending=False).reset_index()


# ---------------------------------------------------------------------------
def main() -> None:
    config.ensure_dirs()
    df = load()
    weeks = weekly_totals(df)

    print("=" * 70, "\n1. SEASONALITY\n")
    woy = week_of_year_pattern(weeks)
    woy.to_csv(config.EXPLORE_WEEK_OF_YEAR_CSV, index=False)
    print("Top 8 weeks of the year (average over years, 100 = average week):")
    print(woy.nlargest(8, "index_vs_avg_week")[["week_of_year", "n_years", "index_vs_avg_week", "holiday_name"]]
          .round(1).to_string(index=False))
    print("\nBottom 5 weeks:")
    print(woy.nsmallest(5, "index_vs_avg_week")[["week_of_year", "n_years", "index_vs_avg_week", "holiday_name"]]
          .round(1).to_string(index=False))

    lift = holiday_lift(weeks)
    lift.to_csv(config.EXPLORE_HOLIDAY_LIFT_CSV, index=False, date_format="%Y-%m-%d")
    print("\nHoliday weeks vs normal weeks (%):")
    print(lift.assign(sales=lambda d: (d["sales"] / 1e6).round(1)).rename(columns={"sales": "sales_$M"})
          .round(1).to_string(index=False))

    print("\n" + "=" * 70, "\n2. CONCENTRATION\n")
    pareto, ps = dept_pareto(df)
    pareto.to_csv(config.EXPLORE_DEPT_PARETO_CSV, index=False)
    print(f"Top {ps['n_top']} of {ps['n_depts']} departments ({config.PARETO_TOP_SHARE:.0%}) = "
          f"{ps['top_share_pct']:.1f}% of sales")
    print(f"Departments needed for 50% of sales: {ps['depts_for_50pct']}; for 80%: {ps['depts_for_80pct']}")
    print(pareto.head(10)[["rank", "Dept", "share_pct", "cum_share_pct", "n_stores"]].round(1).to_string(index=False))

    print("\n" + "=" * 70, "\n3. STORE TYPE AND SIZE\n")
    stores = store_table(df)
    stores.to_csv(config.EXPLORE_STORES_CSV, index=False)
    by_type = store_type_table(stores, df)
    by_type.to_csv(config.EXPLORE_STORE_TYPE_CSV, index=False)
    print(by_type.round({"avg_weekly_sales_per_store": 0, "weekly_sales_per_sqft": 2,
                         "share_of_sales_pct": 1, "thanksgiving_lift_pct": 1}).to_string(index=False))
    r = np.corrcoef(stores["Size"], stores["avg_weekly_sales"])[0, 1]
    print(f"\nCorrelation of store size with average weekly sales: {r:.2f}")
    odd = stores[((stores["Type"] == "A") & (stores["Size"] < 100_000)) |
                 ((stores["Type"] != "A") & (stores["Size"] > 200_000))]
    if len(odd):
        print("Stores whose size does not fit their type:")
        print(odd[["Store", "Type", "Size", "avg_weekly_sales"]].round(0).to_string(index=False))

    print("\n" + "=" * 70, "\n4. VOLATILITY\n")
    vol = dept_volatility(df)
    vol.to_csv(config.EXPLORE_DEPT_VOLATILITY_CSV, index=False)
    big = vol[vol["share_of_chain_sales_pct"] >= 1]
    print(f"{len(vol)} departments with ≥ {config.VOLATILITY_MIN_WEEKS} weeks. "
          f"Most volatile of the {len(big)} with ≥ 1% of sales:")
    print(big.head(10)[["Dept", "share_of_chain_sales_pct", "cv_chain", "cv_series_median", "n_series"]]
          .round(2).to_string(index=False))
    print("\nMost stable of those:")
    print(big.tail(5)[["Dept", "share_of_chain_sales_pct", "cv_chain", "cv_series_median", "n_series"]]
          .round(2).to_string(index=False))
    print(f"\nTables saved to {config.OUTPUTS_DIR.relative_to(config.ROOT)}/explore_*.csv")


if __name__ == "__main__":
    main()
