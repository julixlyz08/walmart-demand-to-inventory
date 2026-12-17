# Walmart: From Demand Forecast to Inventory Decision

Work in progress. The full write-up will be added when the analysis is done.

**Question:** How well can Walmart's weekly sales be forecast by store and department, and what does that forecast mean for how much stock to hold, especially around holidays?

## How to run

1. Download the data (see [data/README.md](data/README.md)) into `data/raw/`.
2. `pip install -r requirements.txt`
3. Run the scripts in `src/` in order, from the repository root: `python src/01_build_dataset.py`, then `02`, `03`, …
