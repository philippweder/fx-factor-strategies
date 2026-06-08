"""
momentum_strategies.py
----------------------
Constructs the part 5 momentum strategies.

Inputs:
  data/raw_data.parquet
  data/excess_returns_eval.parquet

Outputs:
  data/momentum_returns.parquet
  data/momentum_performance.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DATA_DIR = Path(__file__).parent / "data"

RAW_DATA_PATH = DATA_DIR / "raw_data.parquet"
EVAL_RETURNS_PATH = DATA_DIR / "excess_returns_eval.parquet"

MOM_RETURNS_PATH = DATA_DIR / "momentum_returns.parquet"
MOM_PERFORMANCE_PATH = DATA_DIR / "momentum_performance.csv"

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]
MONTHS_PER_YEAR = 12


def _ensure_period_index(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if not isinstance(out.index, pd.PeriodIndex):
        out.index = pd.DatetimeIndex(out.index).to_period("M")
    return out


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = _ensure_period_index(pd.read_parquet(RAW_DATA_PATH))
    excess = _ensure_period_index(pd.read_parquet(EVAL_RETURNS_PATH))
    return raw, excess


def momentum_signal(raw: pd.DataFrame) -> pd.DataFrame:
    """
    Compute s_{t-12,t} = S_t / S_{t-12} - 1
    """
    signal = pd.DataFrame(index=raw.index)

    for ccy in CURRENCIES:
        signal[ccy] = raw[f"spot_{ccy}"] / raw[f"spot_{ccy}"].shift(12) - 1

    return signal


def cs_momentum_weights(signal: pd.DataFrame) -> pd.DataFrame:
    ranks = signal.rank(axis=1, method="first", ascending=True)
    centered = ranks - (len(CURRENCIES) + 1) / 2
    long_sums = centered.where(centered > 0, 0).sum(axis=1)
    return centered.div(long_sums, axis=0)


def ts_momentum_weights(signal: pd.DataFrame) -> pd.DataFrame:
    return np.sign(signal) / len(CURRENCIES)


def align_formation_signals_to_returns(
    signal: pd.DataFrame, returns: pd.DataFrame
) -> pd.DataFrame:
    formation_months = returns.index - 1
    aligned = signal.reindex(formation_months)
    aligned.index = returns.index
    return aligned


def construct_momentum_returns(
    raw: pd.DataFrame, excess_returns: pd.DataFrame
) -> pd.DataFrame:

    returns = excess_returns.rename(columns=lambda c: c.replace("excess_", ""))

    signal = momentum_signal(raw)

    cs_weights = align_formation_signals_to_returns(
        cs_momentum_weights(signal), returns
    )

    ts_weights = align_formation_signals_to_returns(
        ts_momentum_weights(signal), returns
    )

    momentum_returns = pd.DataFrame(index=returns.index)

    momentum_returns["CS-MOM"] = (cs_weights * returns).sum(axis=1)
    momentum_returns["TS-MOM"] = (ts_weights * returns).sum(axis=1)

    return momentum_returns


def performance_table(returns: pd.DataFrame) -> pd.DataFrame:
    stats = pd.DataFrame(
        index=["Mean (%)", "t-stat", "Std. dev. (%)", "Sharpe", "Skewness"]
    )

    for col in returns.columns:
        series = returns[col].dropna()
        mean = series.mean()
        std = series.std(ddof=1)

        stats[col] = [
            mean * MONTHS_PER_YEAR * 100,
            mean / (std / np.sqrt(len(series))),
            std * np.sqrt(MONTHS_PER_YEAR) * 100,
            mean / std * np.sqrt(MONTHS_PER_YEAR),
            series.skew(),
        ]

    return stats


def run() -> pd.DataFrame:
    raw, excess_returns = load_inputs()

    momentum_returns = construct_momentum_returns(raw, excess_returns)

    if len(momentum_returns.dropna()) != 360:
        raise ValueError(
            f"Expected 360 observations, got {len(momentum_returns.dropna())}"
        )

    perf = performance_table(momentum_returns)

    momentum_returns.to_parquet(MOM_RETURNS_PATH)
    perf.to_csv(MOM_PERFORMANCE_PATH)

    return perf


def main() -> None:
    perf = run()
    print("Momentum strategy performance:")
    print(perf.round(3).to_string())


if __name__ == "__main__":
    main()