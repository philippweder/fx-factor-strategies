# investments-project

Code for the project in FIN-405 (currency carry, momentum and dollar factors).

## Quick start (for graders)

Everything needed to reproduce the analysis is included in this folder — the
cached datasets are in `data/`, so **no database access or API keys are
required**. You only need Python 3.12+ and `pip`.

**1. Create and activate a virtual environment**, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**2. Run the entire analysis in one go:**

```bash
python main.py
```

This recomputes every table and figure from the cached data and prints all
results to the console (summary statistics, the three factors with skewness,
the factor regressions, and the in-/out-of-sample portfolios). Figures are
written to `figures/` and intermediate tables to `data/`.

> Requires Python **3.12 or newer**. `requirements.txt` installs the core
> scientific stack (numpy, pandas, matplotlib, scipy, statsmodels, pyarrow)
> plus the data-loading packages (wrds, psycopg2, fredapi, python-dotenv,
> sqlalchemy). The data-loading packages are only needed if you want to rebuild
> the datasets from scratch — running `main.py` does not require them.

## Setup with uv (used for development)

The project was developed with [uv](https://docs.astral.sh/uv/), which manages
both Python and dependencies. This is optional — the pip instructions above are
sufficient to run everything.

**1. Install uv** (if you don't have it):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Then restart your terminal so the `uv` command is available.

**2. Create the virtual environment and install dependencies:**

```bash
uv sync
```

This automatically uses Python 3.12 and installs everything listed in `pyproject.toml`.

## Data

The three source datasets are **already cached in `data/`**, so the analysis
runs out of the box. You do not need to run `load_data.py` to grade the
project.

Re-downloading the data is only needed if you want to rebuild it from scratch.
The required packages (`wrds`, `psycopg2`, `fredapi`, `python-dotenv`,
`sqlalchemy`) are installed by `requirements.txt`; you additionally need
`WRDS_USERNAME`, `WRDS_PASSWORD` (or `~/.pgpass`) and `FRED_API_KEY` in a
`.env` file (copy `.env.example` to `.env`):

```bash
uv run load_data.py            # uses cached raw_data.parquet if available
uv run load_data.py --reload   # force re-download from WRDS & FRED
```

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

`main.py` runs the **entire analysis** end to end and prints every result to
the console in order:

1. Table 1 — currency excess return summary statistics
2. Carry, momentum and dollar factor performance (incl. skewness)
3. Table 2 — the six factors side by side
4. Factor regressions (TS-CARRY on momentum, and on momentum + dollar)
5. Table 3 — in-sample portfolios and dollar-factor diagnostics
6. Table 4 — out-of-sample portfolios

With the pip setup:

```bash
python main.py
```

Or, equivalently, with uv (which activates the environment for you):

```bash
uv run main.py
```

Run it from the project root. It reads the cached source data, recomputes all
intermediate results, writes the per-table CSV/parquet files into `data/`, and
saves all figures as PDFs into `figures/`.

You can also run any single section directly, e.g.:

```bash
python summary_statistics.py
python carry_strategies.py
```

## Adding a new dependency

If you need to install a package (e.g. `pandas`):

```bash
uv add pandas
```

Then commit the updated `pyproject.toml` and `uv.lock` files so everyone stays in sync.
