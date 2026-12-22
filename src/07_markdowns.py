"""Part 4 — association between markdowns and sales, with store and week controls.

Markdowns are reported per store and week (not per department), so the unit is
a store-week: total sales of the store that week, and its markdowns.

Data (see 01_build_dataset.py): markdowns are reported from 2011-11-11 on.
From then, every store-week has some markdown, so "markdown vs none" cannot be
compared. The question becomes: in weeks when a store runs MORE markdown than
usual, does it sell more than it usually does, compared with other stores that
same week?

Models (OLS, statsmodels; standard errors clustered by store):
1. raw:         log(sales) ~ log(markdown)                        no controls
2. store:       + store fixed effects                               (each store vs its own average)
3. store+week:  + week fixed effects                                (main model: also removes
                                                                     chain-wide seasonality and holidays)
4. bins:        quartiles of markdown relative to the store's mean, with store+week effects
5. by type:     the five MarkDown columns separately, with store+week effects
6. lead/lag:    + next week's and last week's markdown. If NEXT week's markdown
                "predicts" this week's sales, markdowns follow busy periods
                rather than cause them (a warning sign for reading model 3 causally).

Week fixed effects replace the planned week-of-year controls: the reported
period is under a year, so each week of the year appears once and the two are
the same thing.

This is an association, not proof: markdowns are planned, and planners may
put more markdown on weeks and stores they expect to be busy.

Output: outputs/markdown_effect.csv (one row per model and term).
"""

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

import config


def store_weeks() -> pd.DataFrame:
    """One row per store-week with sales, markdowns, and last/next week's markdowns."""
    weekly = pd.read_csv(config.WEEKLY_CSV, parse_dates=["Date"])
    sales = (weekly.groupby(["Store", "Date"])
                   .agg(sales=("Weekly_Sales", "sum"), Type=("Type", "first"), Size=("Size", "first"),
                        holiday_name=("holiday_name", "first"))
                   .reset_index())

    # Markdowns from features.csv (it runs past the end of train.csv, so next week's is known
    # for every sales week). Same rule as 01_build_dataset.py: empty = 0 once reporting starts.
    feats = pd.read_csv(config.FEATURES_CSV, parse_dates=["Date"])[["Store", "Date", *config.MARKDOWN_COLS]]
    start = feats.loc[feats[config.MARKDOWN_COLS].notna().any(axis=1), "Date"].min()
    feats = feats[feats["Date"] >= start].fillna(0)
    feats[config.MARKDOWN_COLS] = feats[config.MARKDOWN_COLS].clip(lower=0)  # a few small negatives
    feats["markdown"] = feats[config.MARKDOWN_COLS].sum(axis=1)
    feats = feats.sort_values(["Store", "Date"])
    g = feats.groupby("Store")["markdown"]
    feats["markdown_next_week"] = g.shift(-1)
    feats["markdown_last_week"] = g.shift(1)

    df = sales.merge(feats, on=["Store", "Date"], how="inner")
    df["log_sales"] = np.log(df["sales"])
    for c in ["markdown", "markdown_next_week", "markdown_last_week", *config.MARKDOWN_COLS]:
        df[f"log_{c}"] = np.log1p(df[c])
    df["relative_markdown"] = df["markdown"] / df.groupby("Store")["markdown"].transform("mean")
    df["markdown_quartile"] = pd.qcut(df["relative_markdown"], 4, labels=["Q1 (least)", "Q2", "Q3", "Q4 (most)"])
    df["date"] = df["Date"].dt.strftime("%Y-%m-%d")  # for week fixed effects
    return df


def fit(df: pd.DataFrame, formula: str):
    return smf.ols(formula, data=df).fit(cov_type="cluster", cov_kwds={"groups": df["Store"]})


def tidy(model, name: str, terms: list[str], note: str = "") -> pd.DataFrame:
    ci = model.conf_int()
    rows = []
    for t in terms:
        rows.append({"model": name, "term": t, "coef": model.params[t], "std_err": model.bse[t],
                     "p_value": model.pvalues[t], "ci_low": ci.loc[t, 0], "ci_high": ci.loc[t, 1],
                     "n_store_weeks": int(model.nobs), "r2": model.rsquared, "note": note})
    return pd.DataFrame(rows)


def main() -> None:
    config.ensure_dirs()
    pd.set_option("display.width", 200)
    df = store_weeks()
    print(f"{len(df):,} store-weeks, {df['Store'].nunique()} stores, {df['Date'].nunique()} weeks "
          f"({df['Date'].min():%Y-%m-%d} to {df['Date'].max():%Y-%m-%d})")
    print(f"Markdown as % of the store's sales that week: median {100 * (df['markdown'] / df['sales']).median():.1f}%, "
          f"90th percentile {100 * (df['markdown'] / df['sales']).quantile(0.9):.1f}%")
    print(f"Within a store, markdown in a week vs its own average: 10th-90th percentile "
          f"{df['relative_markdown'].quantile(0.1):.2f}x to {df['relative_markdown'].quantile(0.9):.2f}x")

    fe = "C(Store) + C(date)"
    results = [
        tidy(fit(df, "log_sales ~ log_markdown"), "1 raw", ["log_markdown"], "no controls"),
        tidy(fit(df, "log_sales ~ log_markdown + C(Store)"), "2 store", ["log_markdown"], "store effects"),
        tidy(fit(df, f"log_sales ~ log_markdown + {fe}"), "3 store+week", ["log_markdown"],
             "main model: store and week effects"),
    ]
    m4 = fit(df, f"log_sales ~ C(markdown_quartile) + {fe}")
    q_terms = [t for t in m4.params.index if t.startswith("C(markdown_quartile)")]
    results.append(tidy(m4, "4 quartiles", q_terms, "vs Q1 (least markdown relative to the store's mean)"))

    md_terms = [f"log_{c}" for c in config.MARKDOWN_COLS]
    results.append(tidy(fit(df, f"log_sales ~ {' + '.join(md_terms)} + {fe}"), "5 by type", md_terms,
                        "five markdown columns together"))

    lead_lag = df.dropna(subset=["markdown_last_week", "markdown_next_week"])
    ll_terms = ["log_markdown", "log_markdown_next_week", "log_markdown_last_week"]
    results.append(tidy(fit(lead_lag, f"log_sales ~ {' + '.join(ll_terms)} + {fe}"), "6 lead/lag", ll_terms,
                        "next week's markdown should not matter if markdowns drive sales"))

    out = pd.concat(results, ignore_index=True)
    # Readable effect sizes: % change in sales for doubling markdown (log terms) or vs Q1 (quartiles)
    is_log = out["term"].str.startswith("log_")
    out["effect_pct"] = np.where(is_log, 100 * (2 ** out["coef"] - 1), 100 * (np.exp(out["coef"]) - 1))
    out["effect_ci_low_pct"] = np.where(is_log, 100 * (2 ** out["ci_low"] - 1), 100 * (np.exp(out["ci_low"]) - 1))
    out["effect_ci_high_pct"] = np.where(is_log, 100 * (2 ** out["ci_high"] - 1), 100 * (np.exp(out["ci_high"]) - 1))
    out["effect_meaning"] = np.where(is_log, "% change in sales when this markdown doubles",
                                     "% difference in sales vs Q1 week")
    out.to_csv(config.MARKDOWN_EFFECT_CSV, index=False)

    print("\nEffect on the store's sales that week (95% confidence interval; SE clustered by store):")
    show = out[["model", "term", "effect_pct", "effect_ci_low_pct", "effect_ci_high_pct", "p_value", "r2"]]
    print(show.round({"effect_pct": 2, "effect_ci_low_pct": 2, "effect_ci_high_pct": 2, "p_value": 3, "r2": 3})
              .to_string(index=False))
    print(f"\nSaved {config.MARKDOWN_EFFECT_CSV.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
