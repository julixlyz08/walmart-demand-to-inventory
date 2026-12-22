"""All README figures, saved to figures/.

Every chart reads only the aggregated tables in outputs/ (never the raw or
row-level data), so the figures are safe to publish.

Static PNGs, light background. Colors: one validated categorical palette, used
in fixed order (blue, orange, aqua); text always in gray inks, never in a
series color; thin marks, hairline grid, one y-axis per chart.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, PercentFormatter

import config

# Palette (categorical slots 1-3 validate as a set; text uses the inks, not these)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK_2 = "#191919", "#666666"
GRID, AXIS = "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 10, "text.color": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 1, "axes.labelcolor": INK_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "xtick.color": INK_2, "ytick.color": INK_2, "xtick.major.size": 0, "ytick.major.size": 0,
    "legend.frameon": False, "legend.labelcolor": INK_2,
    "lines.linewidth": 2, "lines.solid_capstyle": "round",
})

MILLIONS = FuncFormatter(lambda v, _: f"${v / 1e6:,.0f}M")


def _title(fig, title: str, subtitle: str) -> None:
    fig.text(0.01, 0.97, title, fontsize=13, fontweight="semibold", color=INK, va="top")
    fig.text(0.01, 0.905, subtitle, fontsize=10, color=INK_2, va="top")


def _save(fig, name: str) -> None:
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  {path.relative_to(config.ROOT)}")


# ---------------------------------------------------------------------------
def seasonality() -> None:
    woy = pd.read_csv(config.EXPLORE_WEEK_OF_YEAR_CSV)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(top=0.80)
    for year, color in zip([2010, 2011, 2012], [BLUE, ORANGE, AQUA]):
        s = woy.set_index("week_of_year")[f"sales_{year}"].dropna()
        ax.plot(s.index, s.values, color=color, label=str(year))
    ax.yaxis.set_major_formatter(MILLIONS)
    ax.set_xlim(1, 52.5)
    ax.set_ylim(33e6, 85e6)
    ax.set_xlabel("Week of the year")

    peak = woy.set_index("week_of_year")
    labels = [(47, "Thanksgiving", (39, 70e6)),
              (51, "Week before Christmas", (37.5, 80e6)),
              (52, "Kaggle's \"Christmas\" week (the week after)", (30, 36.5e6))]
    for week, text, (tx, ty) in labels:
        y = peak.loc[week, ["sales_2010", "sales_2011"]]
        y = y.max() if week != 52 else y.min()
        ax.annotate(text, xy=(week, y), xytext=(tx, ty), fontsize=9, color=INK_2, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=AXIS, lw=1, shrinkA=2, shrinkB=3))
    ax.legend(loc="upper left", ncol=3, bbox_to_anchor=(0, 1.02))
    _title(fig, "Demand is flat most of the year, then spikes twice",
           "Weekly sales across the 45 stores, by week of the year. Super Bowl and Labor Day barely register.")
    _save(fig, "seasonality.png")


def pareto() -> None:
    d = pd.read_csv(config.EXPLORE_DEPT_PARETO_CSV)
    n_top = int(np.ceil(config.PARETO_TOP_SHARE * len(d)))
    top_share = d["cum_share_pct"].iloc[n_top - 1]
    n80 = int((d["cum_share_pct"] < 80).sum() + 1)

    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(top=0.80)
    ax.plot(d["rank"], d["cum_share_pct"], color=BLUE)
    for x, y, text in [(n_top, top_share, f"Top {n_top} departments: {top_share:.0f}% of sales"),
                       (n80, d["cum_share_pct"].iloc[n80 - 1], f"{n80} departments: 80%")]:
        ax.plot([x], [y], "o", ms=8, color=BLUE, mec="white", mew=2, zorder=3)
        ax.annotate(text, xy=(x, y), xytext=(x + 3, y - 9), fontsize=9, color=INK_2)
    ax.set_xlim(0, len(d) + 1)
    ax.set_ylim(0, 102)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_xlabel(f"Departments, largest first (of {len(d)})")
    ax.set_ylabel("Cumulative share of sales")
    _title(fig, "Sales are only moderately concentrated",
           "Cumulative share of total sales, Feb 2010 – Oct 2012")
    _save(fig, "dept_pareto.png")


def scorecard() -> None:
    card = pd.read_csv(config.BACKTEST_SCORECARD_CSV)
    card = card[(card["rows"] == "own rows") & (card["method"] != "holt_winters")].sort_values("WMAE")
    names = {"gradient_boosting": "Gradient boosting", "seasonal_naive": "Seasonal naive (same week last year)",
             "recent_avg_4": "Average of last 4 weeks", "recent_avg_8": "Average of last 8 weeks"}
    labels = [f"{names[m]}\nWMAE {w:,.0f}" for m, w in zip(card["method"], card["WMAE"])]

    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(top=0.78)
    y = np.arange(len(card))[::-1]
    h = 0.32
    for offset, col, color, name in [(h / 2 + 0.02, "MAE_normal", BLUE, "Normal weeks"),
                                     (-h / 2 - 0.02, "MAE_holiday", ORANGE, "Holiday weeks")]:
        ax.barh(y + offset, card[col], height=h, color=color, label=name)
        for yi, v in zip(y + offset, card[col]):
            ax.text(v + 50, yi, f"${v:,.0f}", va="center", fontsize=9, color=INK_2)
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.set_xlim(0, card[["MAE_normal", "MAE_holiday"]].max().max() * 1.15)
    ax.set_xlabel("Average absolute error per store-department-week")
    ax.legend(loc="upper right")
    _title(fig, "Gradient boosting wins overall; last year's sales win in holiday weeks",
           f"Rolling backtest: {config.TEST_WEEKS} weeks (Nov 2011 – Oct 2012), forecasts 1–{config.FORECAST_HORIZON} "
           "weeks ahead. WMAE weights holidays 5x.")
    _save(fig, "backtest_scorecard.png")


def safety_stock() -> None:
    t = pd.read_csv(config.SAFETY_STOCK_CSV)
    t = t[(t["method"] == config.INVENTORY_METHOD) & (t["level"] == "week group")]
    groups = [("Normal week", "Normal weeks", BLUE),
              ("all holiday weeks (incl. pre-Christmas)", "Holiday weeks (incl. week before Christmas)", ORANGE)]
    levels = config.SERVICE_LEVELS

    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(top=0.80)
    x = np.arange(len(levels))
    w = 0.3
    for i, (g, name, color) in enumerate(groups):
        vals = [100 * t.loc[t["group"] == g, f"k_empirical_{s:.0%}"].iloc[0] for s in levels]
        xs = x + (i - 0.5) * (w + 0.03)
        ax.bar(xs, vals, width=w, color=color, label=name)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 2, f"{v:.0f}%", ha="center", fontsize=9, color=INK_2)
    ax.set_xticks(x, [f"{s:.0%} of weeks\nin stock" for s in levels])
    ax.tick_params(axis="x", labelcolor=INK)
    ax.grid(axis="x", visible=False)
    ax.yaxis.set_major_formatter(PercentFormatter())
    ax.set_ylabel("Safety stock, % of forecast")
    ax.legend(loc="upper left")
    _title(fig, "The last few points of service are the expensive ones",
           "Extra stock above the forecast needed to cover demand in 90 / 95 / 99% of store-department-weeks "
           "(from backtest errors)")
    _save(fig, "safety_stock.png")


def service_check() -> None:
    c = pd.read_csv(config.SAFETY_STOCK_CHECK_CSV)
    fig, ax = plt.subplots(figsize=(9, 4.6))
    fig.subplots_adjust(top=0.80)
    lo, hi = 85, 100
    ax.plot([lo, hi], [lo, hi], ls=(0, (6, 4)), lw=1.5, color=INK_2, zorder=1)
    ax.text(86.2, 90.4, "achieved = target", ha="left", fontsize=9, color=INK_2)
    for rule, name, color in [("normal", "Textbook formula (z × std. dev.)", BLUE),
                              ("empirical", "Percentile of past errors", ORANGE)]:
        part = c[c["rule"] == rule]
        ax.plot(100 * part["target_service"], 100 * part["achieved_service"], "-o", color=color, ms=8,
                mec="white", mew=2, label=name, zorder=3)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xticks([90, 95, 99])
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Target service level")
    ax.set_ylabel("Service actually achieved")
    ax.legend(loc="upper left")
    w = c.iloc[0]
    _title(fig, "Neither rule delivers 99% on new weeks",
           f"Safety stock set on normal weeks {w['calibration_weeks']}, tested on {w['test_weeks']}")
    _save(fig, "service_check.png")


def markdown_effect() -> None:
    m = pd.read_csv(config.MARKDOWN_EFFECT_CSV)
    pick = [("1 raw", "log_markdown", "No controls"),
            ("2 store", "log_markdown", "Store effects"),
            ("3 store+week", "log_markdown", "Store + week effects (main)"),
            ("6 lead/lag", "log_markdown_next_week", "Next week's markdown (check)")]
    rows = pd.DataFrame([m[(m["model"] == a) & (m["term"] == b)].iloc[0].to_dict() | {"label": lab}
                         for a, b, lab in pick])

    fig, ax = plt.subplots(figsize=(9, 4.0))
    fig.subplots_adjust(top=0.76)
    y = np.arange(len(rows))[::-1]
    ax.axvline(0, color=AXIS, lw=1, zorder=1)
    ax.hlines(y, rows["effect_ci_low_pct"], rows["effect_ci_high_pct"], color=BLUE, lw=2, zorder=2)
    ax.plot(rows["effect_pct"], y, "o", ms=8, color=BLUE, mec="white", mew=2, zorder=3)
    for yi, (_, r) in zip(y, rows.iterrows()):
        ax.text(r["effect_ci_high_pct"] + 0.8, yi, f"{r['effect_pct']:+.1f}%", va="center", fontsize=9, color=INK_2)
    ax.set_yticks(y, rows["label"])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(-3, 37)
    ax.xaxis.set_major_formatter(PercentFormatter(decimals=0))
    ax.set_xlabel("Change in a store's weekly sales when its markdowns double (95% interval)")
    _title(fig, "Markdowns look powerful until you compare like with like",
           "2,295 store-weeks, Nov 2011 – Oct 2012. An association, not proof of cause.")
    _save(fig, "markdown_effect.png")


def main() -> None:
    config.ensure_dirs()
    print("Saving figures:")
    for f in [seasonality, pareto, scorecard, safety_stock, service_check, markdown_effect]:
        f()


if __name__ == "__main__":
    main()
