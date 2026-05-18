"""
in_sample_portfolio.py
---------------------
Constructs Part 7: In-sample portfolio analysis.

Inputs:
  data/excess_returns_eval.parquet
  data/carry_returns.parquet
  data/momentum_returns.parquet
  data/dollar_returns.parquet

Outputs:
  data/portfolio_returns.parquet
  data/portfolio_performance.csv
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

EXCESS_RETURNS_PATH = DATA_DIR / "excess_returns_eval.parquet"
CARRY_RETURNS_PATH = DATA_DIR / "carry_returns.parquet"
MOM_RETURNS_PATH = DATA_DIR / "momentum_returns.parquet"
DOLLAR_RETURNS_PATH = DATA_DIR / "dollar_returns.parquet"

PORT_RETURNS_PATH = DATA_DIR / "portfolio_returns.parquet"
PORT_PERF_PATH = DATA_DIR / "portfolio_performance.csv"

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]
MONTHS_PER_YEAR = 12
TARGET_VOL = 0.10  # target of 10% annualized volatility


def _ensure_period_index(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.PeriodIndex):
        df.index = pd.DatetimeIndex(df.index).to_period("M")
    return df


def _annualized_vol(r: pd.Series) -> float:
    return r.std(ddof=1) * np.sqrt(MONTHS_PER_YEAR)


def _scale_to_target_vol(r: pd.Series) -> pd.Series:
    vol = _annualized_vol(r)
    if vol == 0:
        return r
    return r * (TARGET_VOL / vol)


def load_inputs():

    excess = _ensure_period_index(pd.read_parquet(EXCESS_RETURNS_PATH))
    carry = _ensure_period_index(pd.read_parquet(CARRY_RETURNS_PATH))
    mom = _ensure_period_index(pd.read_parquet(MOM_RETURNS_PATH))
    dollar = _ensure_period_index(pd.read_parquet(DOLLAR_RETURNS_PATH))

    return excess, carry, mom, dollar


def currency_portfolios(excess: pd.DataFrame) -> pd.DataFrame:

    # rename excess_X -> X
    returns = excess.rename(columns=lambda c: c.replace("excess_", ""))

    # ----- EW -----
    ew = returns.mean(axis=1)

    # ----- RP -----
    vol = returns.std()
    w_rp = 1 / vol
    w_rp = w_rp / w_rp.sum()
    rp = returns @ w_rp

    # ----- MV -----
    mu = returns.mean()
    cov = returns.cov()

    w_mv = np.linalg.solve(cov, mu)
    w_mv = pd.Series(w_mv, index=returns.columns)
    w_mv = (
        w_mv / np.abs(w_mv).sum()
    )  # NOTE: we must normalize with absolute values to avoid sign-flipping

    mv = returns @ w_mv

    out = pd.DataFrame(
        {
            "EW-CCY": ew,
            "RP-CCY": rp,
            "MV-CCY": mv,
        }
    )

    return out


def factor_portfolios(carry, mom, dollar) -> pd.DataFrame:

    factors = pd.concat([carry, mom, dollar], axis=1)

    # ensure correct order
    factors = factors[
        ["CS-CARRY", "TS-CARRY", "CS-MOM", "TS-MOM", "DOLLAR", "DOLLAR-CARRY"]
    ]

    # ----- EW -----
    ew = factors.mean(axis=1)

    # ----- RP -----
    vol = factors.std()
    w_rp = 1 / vol
    w_rp = w_rp / w_rp.sum()
    rp = factors @ w_rp

    # ----- MV -----
    mu = factors.mean()
    cov = factors.cov()

    w_mv = np.linalg.solve(cov, mu)
    w_mv = pd.Series(w_mv, index=factors.columns)
    w_mv = (
        w_mv / np.abs(w_mv).sum()
    )  # NOTE: we must normalize by absolute values to avoid sign-flipping

    mv = factors @ w_mv

    out = pd.DataFrame(
        {
            "EW-FAC": ew,
            "RP-FAC": rp,
            "MV-FAC": mv,
        }
    )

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


def run() -> pd.DataFrame:
    excess, carry, mom, dollar = load_inputs()

    # portfolios
    ccy_ports = currency_portfolios(excess)
    fac_ports = factor_portfolios(carry, mom, dollar)

    all_ports = pd.concat([ccy_ports, fac_ports], axis=1)

    # volatility scaling
    scaled = all_ports.apply(_scale_to_target_vol)

    if len(scaled.dropna()) != 360:
        raise ValueError(f"Expected 360 observations, got {len(scaled.dropna())}")

    perf = performance_table(scaled)

    scaled.to_parquet(PORT_RETURNS_PATH)
    perf.to_csv(PORT_PERF_PATH)

    return perf


def main():
    perf = run()
    print("Portfolio performance (Table 3):")
    print(perf.round(3).to_string())


if __name__ == "__main__":
    main()
