# investments-project

Code for the project in FIN-405

## Setup

This project uses [uv](https://docs.astral.sh/uv/) to manage Python and dependencies. You only need to do this once.

**1. Install uv** (if you don't have it):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then restart your terminal so the `uv` command is available.

**2. Clone the repo and enter the project folder:**

```bash
git clone https://github.com/philippweder/investments-project
cd investments-project
```

**3. Create the virtual environment and install dependencies:**

```bash
uv sync
```

This automatically uses Python 3.12 and installs everything listed in `pyproject.toml`.

## Data

Run once to download and cache all datasets:

```bash
uv run load_data.py            # uses cached raw_data.parquet if available
uv run load_data.py --reload   # force re-download from WRDS & FRED
```

This requires `WRDS_USERNAME`, `WRDS_PASSWORD` (or `~/.pgpass`), and `FRED_API_KEY` in your `.env` file.

The script produces three files in `data/`:

| File                               | Description                      | Period             | Rows |
| ---------------------------------- | -------------------------------- | ------------------ | ---- |
| `raw_data.parquet`               | Spot, forward, interest rates    | 1990-12 – 2024-12 | 409  |
| `excess_returns_eval.parquet`    | Evaluation sample excess returns | 1995-01 – 2024-12 | 360  |
| `excess_returns_holdout.parquet` | Holdout sample (strategy init)   | 1991-01 – 1994-12 | 48   |

Loading the datasets in your code:

```python
import pandas as pd
from pathlib import Path

DATA_DIR = Path("data")

# Evaluation sample (main working dataset)
eval_df = pd.read_parquet(DATA_DIR / "excess_returns_eval.parquet")

# Holdout sample (for strategy initialisation)
holdout_df = pd.read_parquet(DATA_DIR / "excess_returns_holdout.parquet")

# Raw panel (spot, forward, rates) if needed
raw = pd.read_parquet(DATA_DIR / "raw_data.parquet")
```

Columns in the excess return files: `excess_AUD`, `excess_CAD`, `excess_EUR`, `excess_GBP`, `excess_JPY`, `excess_NZD`. Index is a monthly `PeriodIndex`.

## Running the code

```bash
uv run main.py
```

`uv run` activates the environment for you — no need to manually activate it. Run this command from the project root whenever you want to execute the script.

`main.py` for instance runs the Table 1 summary statistics and part 4 carry analysis, for which it writes:

| File                                          | Description                                                       |
| --------------------------------------------- | ----------------------------------------------------------------- |
| `data/currency_summary_statistics.csv`      | Table 1 currency excess return summary statistics                 |
| `data/carry_returns.parquet`                | CS-CARRY and TS-CARRY monthly returns                             |
| `data/cs_carry_weights.parquet`             | CS-CARRY currency weights used for the plot                       |
| `data/carry_performance.csv`                | Table 2 columns for CS-CARRY and TS-CARRY                         |
| `data/forward_discount_correlations.csv`    | Correlations between log forward discounts and rate differentials |
| `figures/cs_carry_weights.png`              | CS-CARRY weights heatmap over time                                |
| `figures/cs_carry_weights_stacked_area.png` | CS-CARRY stacked area weights over time                           |

You can also run each section directly:

```bash
uv run summary_statistics.py
uv run carry_strategies.py
```

## Adding a new dependency

If you need to install a package (e.g. `pandas`):

```bash
uv add pandas
```

Then commit the updated `pyproject.toml` and `uv.lock` files so everyone stays in sync.
