# Data

**Source:** Kaggle competition [Walmart Recruiting — Store Sales Forecasting](https://www.kaggle.com/competitions/walmart-recruiting-store-sales-forecasting/data).

**Terms:** the competition rules forbid sharing the data and treat it as confidential, so neither the raw files nor any table derived from them at store-department-week level is included in this repository. Only aggregated results (scorecards, summary tables, charts) are published. To reproduce the analysis, sign in to Kaggle, accept the competition rules and download the files yourself.

## How to get it

Put these four files in `data/raw/`:

| File | What it holds |
|---|---|
| `train.csv` | Weekly sales by Store, Dept and Date, with an IsHoliday flag |
| `features.csv` | By store and week: temperature, fuel price, MarkDown1–5, CPI, unemployment, IsHoliday |
| `stores.csv` | Store type (A, B, C) and size |
| `test.csv` | Later weeks without sales (not used for scoring here) |

With the [Kaggle CLI](https://github.com/Kaggle/kaggle-api) (after accepting the rules on the website):

```bash
kaggle competitions download -c walmart-recruiting-store-sales-forecasting -p data/raw
```

Then unzip the downloaded archive(s) in `data/raw/`.

## `processed/`

`src/01_build_dataset.py` writes the cleaned weekly table here. It is git-ignored because it is derived from the competition data. The same applies to `outputs/forecast_errors.csv`.
