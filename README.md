# Walmart: From Demand Forecast to Inventory Decision

**Question:** How well can Walmart's weekly sales be forecast by store and department, and what does that forecast mean for how much stock to hold, especially around holidays?

**Answer:** A single gradient-boosting model across all 3,331 store-department series cut forecast error by 7% compared with the best simple method ("same week last year") in a 52-week rolling backtest. It did **not** beat that simple method in holiday weeks: it under-forecast Thanksgiving by 10%, while last year's sales were within 1%. Turning the forecast errors into stock shows where the money is. Covering 95% of store-department-weeks takes about 32% extra stock in a normal week and 50% in holiday weeks. Going from 95% to 99% more than doubles that buffer, and on new weeks neither of the two sizing rules I tested actually reached 99%. Markdowns look like they lift sales by 27% when doubled, but almost all of that disappears once stores are compared with themselves in the same week.

Most projects on this dataset stop at the forecast. This one carries the forecast and its errors through to an inventory decision.

---

## Summary of findings

- **Demand is flat most of the year, then spikes twice.** Weeks 1–46 stay between 84% and 104% of an average week. Thanksgiving week runs at 141% and the week before Christmas at 168%. Super Bowl and Labor Day move sales by less than 8% against an average week.
- **Kaggle's "Christmas" holiday week is the week *after* Christmas.** It sells less than a normal week (−15% in 2010, −1% in 2011), so the competition's 5× holiday weight lands on a quiet week, while the real peak goes unflagged.
- **Gradient boosting wins overall, but not in holiday weeks.** Weighted error (WMAE) 1,797 vs 1,930 for seasonal naive (−7%). In holiday weeks, seasonal naive is better (average error $2,160 vs $2,310), almost entirely because of Thanksgiving.
- **The last few points of service are the expensive ones.** Safety stock as a share of the forecast, in normal weeks: 21% for 90% service, 32% for 95%, 75% for 99%. Across the 45 stores, that is about $10M, $15M and $35M of extra stock per week.
- **The textbook safety stock formula doesn't fit these errors.** Errors are heavy-tailed, so z × standard deviation over-stocks at 90% and under-stocks at 99%. On weeks it hadn't seen, no rule delivered 99% (best: 96.8%).
- **At holidays, the right buffer depends on what a lost sale costs.** If a lost sale costs 3× a leftover dollar, a 90% buffer is cheapest at Super Bowl, Thanksgiving and Christmas. At 5×, a 95% buffer wins at Thanksgiving and Christmas.
- **Markdowns: +27% without controls, +0.6% with them.** Within the same store and week, doubling markdowns goes with 0.6% more sales (95% interval −0.1% to +1.4%).

---

## Data and cleaning

Source: Kaggle competition [Walmart Recruiting — Store Sales Forecasting](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data). The competition rules treat the data as confidential, so it is not in this repository (see [data/README.md](data/README.md)). Only aggregated results are published.

After merging `train.csv`, `features.csv` and `stores.csv` ([src/01_build_dataset.py](src/01_build_dataset.py)):

| | |
|---|---|
| Rows (store × department × week) | 421,570 |
| Stores / departments / weeks | 45 / 81 / 143 (5 Feb 2010 – 26 Oct 2012) |
| Store-department series | 3,331, of which 2,660 have every week |

Traps I handled:

| Issue | What I did |
|---|---|
| 1,285 rows (0.3%) with negative sales (returns) | Kept as reported and flagged; they are 0.001% of total sales. |
| Markdowns are empty before 11 Nov 2011 | Before that date: "not reported". From it: an empty cell means no markdown (0). |
| Some series have missing weeks | Left missing; each series carries its number of observed weeks. |
| Kaggle's "Christmas" week is the week after Christmas | Kept Kaggle's flag for scoring; added the week before Christmas as its own group in Part 3. |
| Stores 33 and 36 are labeled type A but are the size of C stores and sell like them | Noted; left as labeled. |

---

## Part 1 — What drives demand

![Weekly sales by week of the year](figures/seasonality.png)

**Seasonality.** Two weeks matter: Thanksgiving (+39% in 2010 and +43% in 2011 against the average normal week of the year) and the week before Christmas. The other two flagged holidays barely move sales: Super Bowl +1% to +8%, Labor Day −4% to +4%.

**Concentration.** The top 9 of 81 departments (10%) bring in 43% of sales; 29 are needed for 80%.

![Cumulative share of sales by department](figures/dept_pareto.png)

**Store type.** Type mostly reflects size, and size tracks sales closely (correlation 0.85). The holiday response differs a lot: at Thanksgiving, B stores rise 56%, A stores 38%, and C stores 1%.

**Volatility.** Among the 33 departments with at least 1% of sales, the coefficient of variation of weekly sales ranges from 0.04 (department 40) to 0.74 (department 7). Department 72 is both large (4.5% of sales) and volatile (0.54). Department names are anonymized in the data.

---

## Part 2 — Forecast and backtest

**Set-up** ([src/05_backtest.py](src/05_backtest.py)): the test window is the last 52 weeks of the data (4 Nov 2011 – 26 Oct 2012), so it holds one of each holiday. From 13 forecast dates, 4 weeks apart, each method sees only the weeks up to that date and forecasts the next 4. Every test week is forecast exactly once. Models are refitted at every date.

**Methods**

| Method | How it works |
|---|---|
| Seasonal naive | Same store-department, same week last year |
| Recent average | Average of the last 4 or 8 weeks |
| Holt-Winters | Trend + 52-week season, fitted per series, on the 100 largest series only |
| Gradient boosting | One `HistGradientBoostingRegressor` for all series. Inputs: last two weeks' sales, 4- and 8-week averages, same week last year, week of year, holiday, store, department, type, size, and how many weeks ahead. Holiday weeks weighted 5× in training. |

A leakage check confirms that scrambling every sale after the forecast date leaves the forecasts unchanged.

**Scorecard** (all 154,386 store-department-weeks; lower is better)

| Method | WMAE | vs best baseline | WAPE | Bias | Avg error, holiday weeks | Avg error, normal weeks |
|---|---|---|---|---|---|---|
| **Gradient boosting** | **1,797** | **−6.9%** | **10.1%** | −0.7% | $2,310 | **$1,582** |
| Seasonal naive | 1,930 | — | 11.5% | −2.2% | **$2,160** | $1,834 |
| Average of last 4 weeks | 3,071 | +59% | 16.1% | 0.0% | $4,562 | $2,443 |
| Average of last 8 weeks | 3,142 | +63% | 16.9% | −0.2% | $4,453 | $2,591 |

- **WMAE:** average absolute error in dollars, holiday weeks counted 5× (the competition's measure).
- **WAPE:** total absolute error as a share of total sales. I used it instead of MAPE, which explodes on the many weeks with sales near zero.
- **Bias:** negative means under-forecast.

![Backtest scorecard](figures/backtest_scorecard.png)

**Holt-Winters** needs two full years of history, so it only forecasts from February 2012, and I ran it on the 100 largest series. On those 3,600 rows it is the best method (WMAE 5,629 vs 5,886 for gradient boosting and 7,935 for seasonal naive). Long, steady, strongly seasonal series suit it.

**Holidays, across the 45 stores** (forecast vs actual total sales that week)

| Week | Gradient boosting | Seasonal naive | Average of last 4 weeks |
|---|---|---|---|
| Thanksgiving 2011 | −10.3% | **−1.1%** | −31.2% |
| Week before Christmas 2011 | **+4.0%** | +5.2% | −31.7% |
| "Christmas" 2011 (week after) | **−9.6%** | −12.1% | +31.4% |
| Super Bowl 2012 | −5.6% | **−5.3%** | −12.5% |
| Labor Day 2012 | **−1.9%** | −3.2% | −2.0% |

Recent averages, which ignore the yearly pattern, are 31% wrong around the two big holidays. Gradient boosting's error also jumps at 4 weeks ahead (WMAE 2,351 vs about 1,500–1,670 at 1–3 weeks), which is where Thanksgiving falls in this backtest.

---

## Part 3 — From forecast to safety stock

**Set-up** ([src/06_inventory.py](src/06_inventory.py)): each store-department stocks its forecast plus a safety buffer, sized from gradient boosting's backtest errors. Service level = share of store-department-weeks where demand did not exceed the stock. The data is in dollars, so stock is in dollars too.

I sized the buffer two ways: the textbook formula (z × standard deviation of the relative error) and the percentile of the actual errors.

**Safety stock as % of forecast** (percentile of errors)

| Week group | 90% | 95% | 99% |
|---|---|---|---|
| Normal weeks | 21% | 32% | 75% |
| All holiday weeks (incl. week before Christmas) | 33% | 50% | 102% |
| Thanksgiving | 29% | 46% | 86% |
| "Christmas" (week after) | 62% | 88% | 158% |
| Week before Christmas | 16% | 25% | 52% |
| Extra stock across the 45 stores, normal week | $10M | $15M | $35M |

![Safety stock by service level](figures/safety_stock.png)

- C stores need about 40% less buffer than A and B stores (19% vs 31–35% at 95% service, normal weeks).
- Across 70 departments, the 95% buffer ranges from −4% to 159% of the forecast (median 27%).
- With seasonal naive's errors instead, the buffer is larger in every row (41% vs 34% at 95% over all weeks): a better forecast means less stock.

**The textbook formula doesn't fit.** Most errors are small, but a few are very large. Using z × standard deviation, actual service is 91% at a 90% target, 93% at 95%, and 95% at 99%. In holiday weeks it is 87%, 90% and 93%.

**On new weeks, neither rule reaches 99%.** I sized the buffer on the first half of the normal weeks (Nov 2011 – May 2012) and checked it on the second half (May – Oct 2012):

| Target | Textbook formula | Percentile of errors |
|---|---|---|
| 90% | 93.0% | 86.9% |
| 95% | 94.7% | 92.0% |
| 99% | 96.4% | 96.8% |

![Target vs achieved service on new weeks](figures/service_check.png)

**Holiday trade-off.** I applied the normal-week buffers in each holiday week and compared lost sales with leftover stock (both as % of that week's sales). Cost = ratio × lost sales + leftover, for three assumed ratios of the cost of a lost sale to the cost of a leftover dollar.

| Week | Stock | Lost sales | Leftover | Cost, ratio 1 | Cost, ratio 3 | Cost, ratio 5 |
|---|---|---|---|---|---|---|
| Thanksgiving | Forecast only | 13.9% | 3.6% | **17.5** | 45.3 | 73.1 |
| | + 90% buffer | 7.2% | 15.4% | 22.6 | **37.1** | 51.6 |
| | + 95% buffer | 5.3% | 23.8% | 29.1 | 39.8 | **50.5** |
| | + 99% buffer | 1.8% | 58.8% | 60.7 | 64.3 | 68.0 |
| "Christmas" | Forecast only | 12.5% | 3.0% | **15.5** | 40.6 | 65.6 |
| | + 90% buffer | 5.5% | 14.5% | 20.0 | **31.0** | 42.0 |
| | + 95% buffer | 3.6% | 23.0% | 26.6 | 33.8 | **41.0** |
| | + 99% buffer | 1.0% | 59.3% | 60.2 | 62.1 | 64.1 |

The cheapest policy (bold) moves with the cost ratio:

| Cost of a lost sale vs a leftover dollar | Super Bowl | Labor Day | Thanksgiving | Week before Christmas | "Christmas" |
|---|---|---|---|---|---|
| 1× | Forecast only | Forecast only | Forecast only | Forecast only | Forecast only |
| 3× | 90% buffer | Forecast only | 90% buffer | Forecast only | 90% buffer |
| 5× | 90% buffer | 90% buffer | 95% buffer | 90% buffer | 95% buffer |

Thanksgiving and Christmas are where stocking only to the forecast costs most: 12.5–14% of that week's sales lost, because the model under-forecast both weeks. A 99% buffer is never the cheapest at these ratios.

---

## Part 4 — Do markdowns work?

**Set-up** ([src/07_markdowns.py](src/07_markdowns.py)): markdowns are recorded per store and week, so the unit is the store-week: 2,295 of them (45 stores, 51 weeks, Nov 2011 – Oct 2012). Every store-week has some markdown, so I compared weeks with more markdown than the store's usual against weeks with less. Regressions of log sales on log markdown, standard errors clustered by store.

| Model | Change in sales when markdowns double | 95% interval |
|---|---|---|
| No controls | +26.8% | +21.3% to +32.5% |
| Store effects (each store vs its own average) | +0.9% | +0.5% to +1.4% |
| **Store + week effects (main)** | **+0.6%** | **−0.1% to +1.4%** |
| Heaviest vs lightest quarter of a store's markdown weeks | +1.7% | +0.1% to +3.3% |
| Next week's markdown (check) | +0.1% | −0.4% to +0.7% |

![Markdown effect with and without controls](figures/markdown_effect.png)

- Without controls the effect is mostly an illusion: big stores run more markdown, and markdowns cluster in busy weeks like Thanksgiving and Christmas.
- With controls, the link is small and not clearly different from zero. The heaviest-markdown weeks show about +1.7%.
- Next week's markdown doesn't "predict" this week's sales, so there is no sign, after the controls, that markdowns are simply placed on weeks already expected to be busy. Last week's markdown has no clear effect either (no sign of sales pulled forward).
- The five markdown types differ (types 1 and 3 slightly positive, type 4 slightly negative), but with five tests and anonymous types I treat this as weak evidence.

**This is an association, not proof.** Markdowns are planned, and the amounts are anonymized, so I did not estimate whether they pay for themselves.

---

## What I got wrong, and what I'd change

- **My first explanation for the Thanksgiving miss was wrong.** To save time I trained the model on every second past week. I then noticed this meant Thanksgiving 2010 was only ever seen at 1 or 3 weeks ahead, never at 4, which is exactly where Thanksgiving 2011 fell. I fixed it so weeks near a holiday keep every training example and reran the backtest. The miss stayed at −10%, and the overall score got slightly *worse* (WMAE 1,771 → 1,797). I kept the fix anyway: it was made for a reason decided before seeing the result, and going back because the old score looked better would mean choosing the model on the test data.
- **The model still misses Thanksgiving.** With only one past Thanksgiving to learn from, and a loss that minimizes absolute error (which pulls rare spikes toward typical weeks), the model under-shoots. Seasonal naive copies last year and lands within 1%. Next time I'd try a forecast built on last year's value (predict the ratio to the same week last year), or quantile models that predict the buffer directly.
- **I almost scored the wrong Christmas.** Kaggle flags the week after Christmas, which sells less than an average week. I only caught it by looking at weekly totals. It changes Part 3: the busiest week of the year is unflagged.
- **The plan's 39-week test window would have missed the point.** The data ends in October 2012, so a 26–39 week window contains no Thanksgiving or Christmas. I moved to 52 weeks.
- **I expected the textbook safety stock formula to be close enough.** It isn't, for these heavy-tailed errors, and even the error-percentile method fell short on new weeks because errors grew in the second half of the year.

---

## Limits

- **Dollars, not units.** The data has no prices or quantities, so stock is measured in dollars of sales.
- **One of each holiday in the test window.** Holiday results rest on a single week each (about 3,000 store-department rows).
- **Leftover stock is counted as a full cost.** In reality most of it sells the next week, so it costs less than assumed here. The cost ratios (1, 3, 5) are assumptions, not Walmart figures.
- **Holt-Winters covers only the 100 largest series from February 2012**, so it cannot be compared on the 2011 holidays.
- **Markdowns:** one year of data, anonymized amounts and types, and recorded per store, not per department.
- **No external data** (weather, prices, competitors), following the competition rules. Temperature, fuel price, CPI and unemployment are in the data, but I left them out of the model because they are not known in advance.

---

## How to run

1. Download the data from Kaggle into `data/raw/` (see [data/README.md](data/README.md)).
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the scripts in order from the repository root:
   ```bash
   python src/01_build_dataset.py   # clean weekly table
   python src/02_explore.py         # Part 1 tables
   python src/03_baselines.py       # quick check of the baselines
   python src/04_models.py          # quick check of the models + leakage test (~5 min)
   python src/05_backtest.py        # full backtest (~10 min); --quick for 2 forecast dates
   python src/06_inventory.py       # Part 3
   python src/07_markdowns.py       # Part 4
   python src/charts.py             # figures
   ```

Every setting (test window, service levels, cost ratios, model parameters) is in [src/config.py](src/config.py). Results are in `outputs/`, figures in `figures/`. The row-level forecast errors (`outputs/forecast_errors.csv`) are not committed, because they would let anyone rebuild the confidential sales data.
