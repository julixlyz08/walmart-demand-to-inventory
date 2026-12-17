"""Build one clean weekly table from train, features and stores (PLAN.md §2).

Output: data/processed/weekly.csv, one row per Store x Dept x week that has a
sales record in train.csv.

Cleaning choices (each one is a column or a comment, so the README can cite it):

* Negative sales are KEPT as reported (returns and adjustments) and flagged in
  `is_negative_sales`. They are a tiny share of the total; models can clip them
  later if needed.
* Markdowns: features.csv reports none before MARKDOWN_START (the first week
  with any markdown data). Before that date the five columns stay empty
  ("not reported", `markdowns_reported` = False). From that date, an empty cell
  is read as "no markdown" and set to 0. `markdown_total` sums the five columns.
* Store-department pairs with missing weeks are NOT filled in here. Missing
  rows are left missing; `n_weeks_observed` says how complete each pair is, so
  the forecasting scripts can decide what to do with short series.
* IsHoliday comes from train.csv (it matches features.csv on every row; checked
  below) and is named after one of the four holidays in `holiday_name`.
"""

import pandas as pd

import config

KEYS = ["Store", "Dept", "Date"]


def load_raw() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(config.TRAIN_CSV, parse_dates=["Date"])
    features = pd.read_csv(config.FEATURES_CSV, parse_dates=["Date"])
    stores = pd.read_csv(config.STORES_CSV)  # this file uses old Mac (\r) line endings; pandas reads it fine
    return train, features, stores


def check_inputs(train: pd.DataFrame, features: pd.DataFrame, stores: pd.DataFrame) -> None:
    assert not train.duplicated(KEYS).any(), "duplicate Store/Dept/Date rows in train.csv"
    assert (train["Date"].dt.dayofweek == 4).all(), "expected every date to be a Friday (week ending)"
    assert stores["Store"].is_unique

    # Holiday weeks in the data must match the list in config.py
    flagged = set(train.loc[train["IsHoliday"], "Date"].dt.strftime("%Y-%m-%d"))
    listed = {d for dates in config.HOLIDAY_WEEKS.values() for d in dates}
    in_range = {d for d in listed if train["Date"].min() <= pd.Timestamp(d) <= train["Date"].max()}
    assert flagged == in_range, f"IsHoliday weeks differ from config: {sorted(flagged ^ in_range)}"


def build(train: pd.DataFrame, features: pd.DataFrame, stores: pd.DataFrame) -> tuple[pd.DataFrame, pd.Timestamp]:
    df = train.merge(features, on=["Store", "Date"], how="left", suffixes=("", "_features"), validate="many_to_one")
    assert df["Temperature"].notna().all(), "some train rows have no features row"
    assert (df["IsHoliday"] == df["IsHoliday_features"]).all(), "IsHoliday differs between train and features"
    df = df.drop(columns="IsHoliday_features")

    df = df.merge(stores, on="Store", how="left", validate="many_to_one")
    assert df["Type"].notna().all()

    # Calendar
    df["year"] = df["Date"].dt.year
    df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)
    holiday_of = {pd.Timestamp(d): name for name, dates in config.HOLIDAY_WEEKS.items() for d in dates}
    df["holiday_name"] = df["Date"].map(holiday_of).fillna("Normal week")

    # Sales
    df["is_negative_sales"] = df["Weekly_Sales"] < 0

    # Markdowns
    markdown_start = features.loc[features[config.MARKDOWN_COLS].notna().any(axis=1), "Date"].min()
    df["markdowns_reported"] = df["Date"] >= markdown_start
    df.loc[df["markdowns_reported"], config.MARKDOWN_COLS] = df.loc[df["markdowns_reported"], config.MARKDOWN_COLS].fillna(0)
    df["markdown_total"] = df[config.MARKDOWN_COLS].sum(axis=1, min_count=5)  # stays empty before markdown_start

    # Series completeness
    df["n_weeks_observed"] = df.groupby(["Store", "Dept"])["Date"].transform("size")

    cols = [
        "Store", "Dept", "Date", "year", "week_of_year", "IsHoliday", "holiday_name",
        "Weekly_Sales", "is_negative_sales",
        "Type", "Size",
        "Temperature", "Fuel_Price", "CPI", "Unemployment",
        *config.MARKDOWN_COLS, "markdown_total", "markdowns_reported",
        "n_weeks_observed",
    ]
    return df[cols].sort_values(KEYS).reset_index(drop=True), markdown_start


def report(df: pd.DataFrame, markdown_start: pd.Timestamp) -> None:
    n_weeks = df["Date"].nunique()
    pairs = df.groupby(["Store", "Dept"])["n_weeks_observed"].first()
    neg = df["is_negative_sales"]

    print(f"Rows:                 {len(df):,}")
    print(f"Stores:               {df['Store'].nunique()}  (types: {df.groupby('Type')['Store'].nunique().to_dict()})")
    print(f"Departments:          {df['Dept'].nunique()}")
    print(f"Weeks:                {n_weeks}  ({df['Date'].min():%Y-%m-%d} to {df['Date'].max():%Y-%m-%d})")
    print(f"Store-dept pairs:     {len(pairs):,}  (all {n_weeks} weeks: {(pairs == n_weeks).sum():,}; "
          f"under 52 weeks: {(pairs < 52).sum()}; under 10 weeks: {(pairs < 10).sum()})")
    print(f"Negative sales rows:  {neg.sum():,} ({neg.mean():.2%} of rows), "
          f"{df.loc[neg, 'Weekly_Sales'].sum() / df['Weekly_Sales'].sum():.4%} of total sales")
    print(f"Markdowns reported from {markdown_start:%Y-%m-%d}: {df['markdowns_reported'].mean():.1%} of rows")
    print(f"CPI / unemployment missing: {df['CPI'].isna().sum()} / {df['Unemployment'].isna().sum()} rows")

    print("\nSales by year ($M; 2010 and 2012 are partial years):")
    by_year = df.groupby("year").agg(weeks=("Date", "nunique"), sales=("Weekly_Sales", "sum"))
    by_year["sales"] = (by_year["sales"] / 1e6).round(1)
    by_year["sales_per_week"] = (by_year["sales"] / by_year["weeks"]).round(1)
    print(by_year.to_string())

    print("\nHoliday weeks in the data:")
    print(df[df["IsHoliday"]].groupby(["holiday_name"])["Date"].unique().apply(
        lambda d: ", ".join(sorted(x.strftime("%Y-%m-%d") for x in d))).to_string())


def main() -> None:
    config.ensure_dirs()
    train, features, stores = load_raw()
    check_inputs(train, features, stores)
    df, markdown_start = build(train, features, stores)
    report(df, markdown_start)
    df.to_csv(config.WEEKLY_CSV, index=False, date_format="%Y-%m-%d")
    print(f"\nSaved {config.WEEKLY_CSV.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
