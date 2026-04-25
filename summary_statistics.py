"""
summary_statistics.py
---------------------
Constructs Table 1 summary statistics for the six currency excess returns.

Inputs:
  data/raw_data.parquet
  data/excess_returns_eval.parquet

Output:
  data/currency_summary_statistics.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).parent / "data"

RAW_DATA_PATH = DATA_DIR / "raw_data.parquet"
EVAL_RETURNS_PATH = DATA_DIR / "excess_returns_eval.parquet"
CURRENCY_SUMMARY_PATH = DATA_DIR / "currency_summary_statistics.csv"

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]
MONTHS_PER_YEAR = 12
EVAL_START = pd.Period("1995-01", "M")
EVAL_END = pd.Period("2024-12", "M")


def _ensure_period_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a monthly PeriodIndex."""
    out = df.copy()
    if not isinstance(out.index, pd.PeriodIndex):
        out.index = pd.DatetimeIndex(out.index).to_period("M")
    return out


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw panel and evaluation excess returns."""
    raw = _ensure_period_index(pd.read_parquet(RAW_DATA_PATH))
    excess = _ensure_period_index(pd.read_parquet(EVAL_RETURNS_PATH))
    return raw, excess


def currency_summary_statistics(
    raw: pd.DataFrame, excess_returns: pd.DataFrame
) -> pd.DataFrame:
    """Compute the project Table 1 statistics."""
    rows: dict[str, list[float | int]] = {
        "Average excess return (%, ann.)": [],
        "t-statistic": [],
        "Standard deviation (%, ann.)": [],
        "Sharpe ratio": [],
        "Skewness": [],
        "Excess kurtosis": [],
        "Observations": [],
        "Average foreign rate (%, ann.)": [],
    }

    eval_raw = raw.loc[EVAL_START:EVAL_END]

    for ccy in CURRENCIES:
        returns = excess_returns[f"excess_{ccy}"].dropna()
        mean = returns.mean()
        std = returns.std(ddof=1)

        rows["Average excess return (%, ann.)"].append(
            mean * MONTHS_PER_YEAR * 100
        )
        rows["t-statistic"].append(mean / (std / np.sqrt(len(returns))))
        rows["Standard deviation (%, ann.)"].append(
            std * np.sqrt(MONTHS_PER_YEAR) * 100
        )
        rows["Sharpe ratio"].append(mean / std * np.sqrt(MONTHS_PER_YEAR))
        rows["Skewness"].append(returns.skew())
        rows["Excess kurtosis"].append(returns.kurt())
        rows["Observations"].append(len(returns))
        rows["Average foreign rate (%, ann.)"].append(
            eval_raw[f"rate_{ccy}"].mean() * MONTHS_PER_YEAR * 100
        )

    return pd.DataFrame(rows, index=CURRENCIES).T


def run() -> pd.DataFrame:
    """Build and save Table 1 summary statistics."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw, excess_returns = load_inputs()
    summary = currency_summary_statistics(raw, excess_returns)
    summary.to_csv(CURRENCY_SUMMARY_PATH)
    return summary


def main() -> None:
    summary = run()
    print("Currency excess return summary statistics:")
    print(summary.round(2).to_string())


if __name__ == "__main__":
    main()
