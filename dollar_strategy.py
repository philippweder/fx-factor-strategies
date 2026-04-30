"""
dollar_strategies.py
--------------------
Constructs the part 6(a): dollar strategies.

Inputs:
  data/raw_data.parquet
  data/excess_returns_eval.parquet

Outputs:
  data/dollar_returns.parquet
  data/dollar_performance.csv
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

RAW_DATA_PATH = DATA_DIR / "raw_data.parquet"
EVAL_RETURNS_PATH = DATA_DIR / "excess_returns_eval.parquet"

DOLLAR_RETURNS_PATH = DATA_DIR / "dollar_returns.parquet"
DOLLAR_PERF_PATH = DATA_DIR / "dollar_performance.csv"

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]
MONTHS_PER_YEAR = 12


def _ensure_period_index(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.PeriodIndex):
        df.index = pd.DatetimeIndex(df.index).to_period("M")
    return df


def load_inputs():
    raw = _ensure_period_index(pd.read_parquet(RAW_DATA_PATH))
    excess = _ensure_period_index(pd.read_parquet(EVAL_RETURNS_PATH))
    return raw, excess


def construct_dollar_returns(
    raw: pd.DataFrame,
    excess_returns: pd.DataFrame
) -> pd.DataFrame:

    # rename excess_X -> X
    returns = excess_returns.rename(columns=lambda c: c.replace("excess_", ""))

    # ----- DOLLAR -----
    dollar = returns.mean(axis=1)

    # ----- DOLLAR-CARRY -----
    diffs = pd.DataFrame(index=raw.index)

    for ccy in CURRENCIES:
        diffs[ccy] = raw[f"rate_{ccy}"] - raw["rate_USD"]

    avg_diff = diffs.mean(axis=1)

    # align t signal with t+1 returns
    signal = np.sign(avg_diff)
    signal = signal.reindex(returns.index - 1)
    signal.index = returns.index

    dollar_carry = signal * dollar

    out = pd.DataFrame({
        "DOLLAR": dollar,
        "DOLLAR-CARRY": dollar_carry
    })

    return out


def performance_table(returns: pd.DataFrame) -> pd.DataFrame:

    stats = pd.DataFrame(index=["Mean (%)", "t-stat", "Std. dev. (%)", "Sharpe"])

    for col in returns.columns:
        r = returns[col].dropna()

        mean = r.mean()
        std = r.std(ddof=1)

        stats[col] = [
            mean * MONTHS_PER_YEAR * 100,
            mean / (std / np.sqrt(len(r))),
            std * np.sqrt(MONTHS_PER_YEAR) * 100,
            mean / std * np.sqrt(MONTHS_PER_YEAR),
        ]

    return stats


def run():

    raw, excess = load_inputs()

    dollar_returns = construct_dollar_returns(raw, excess)

    if len(dollar_returns.dropna()) != 360:
        raise ValueError(
            f"Expected 360 observations, got {len(dollar_returns.dropna())}"
        )

    perf = performance_table(dollar_returns)

    dollar_returns.to_parquet(DOLLAR_RETURNS_PATH)
    perf.to_csv(DOLLAR_PERF_PATH)

    return perf


def main():
    perf = run()
    print("Dollar strategy performance:")
    print(perf.round(3).to_string())


if __name__ == "__main__":
    main()