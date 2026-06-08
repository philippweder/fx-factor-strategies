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
  figures/overnight_rates.pdf
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import (
    CURRENCY_COLORS,
    FULL_WIDTH,
    add_zlb_band,
    save_pdf,
    setup_style,
)

DATA_DIR = Path(__file__).parent / "data"
FIGURES_DIR = Path(__file__).parent / "figures"

RAW_DATA_PATH = DATA_DIR / "raw_data.parquet"
EVAL_RETURNS_PATH = DATA_DIR / "excess_returns_eval.parquet"

DOLLAR_RETURNS_PATH = DATA_DIR / "dollar_returns.parquet"
DOLLAR_PERF_PATH = DATA_DIR / "dollar_performance.csv"
OVERNIGHT_RATES_FIG_PATH = FIGURES_DIR / "overnight_rates"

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
    raw: pd.DataFrame, excess_returns: pd.DataFrame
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

    out = pd.DataFrame({"DOLLAR": dollar, "DOLLAR-CARRY": dollar_carry})

    return out


def performance_table(returns: pd.DataFrame) -> pd.DataFrame:

    stats = pd.DataFrame(
        index=["Mean (%)", "t-stat", "Std. dev. (%)", "Sharpe", "Skewness"]
    )

    for col in returns.columns:
        r = returns[col].dropna()

        mean = r.mean()
        std = r.std(ddof=1)

        stats[col] = [
            mean * MONTHS_PER_YEAR * 100,
            mean / (std / np.sqrt(len(r))),
            std * np.sqrt(MONTHS_PER_YEAR) * 100,
            mean / std * np.sqrt(MONTHS_PER_YEAR),
            r.skew(),
        ]

    return stats


def plot_overnight_rates(raw: pd.DataFrame) -> None:
    """
    Plot 3 (Section 6(a)): six foreign overnight rates + the US rate.

    Rates are converted back to annualised percent for display. The ZLB
    period (2009-2015) is shaded to highlight the cross-sectional rate
    compression that gutted the DOLLAR-CARRY signal during those years.
    """
    rates = raw[[f"rate_{c}" for c in CURRENCIES + ["USD"]]].copy()
    # Stored as monthly decimals -> annualised percent.
    rates = rates * MONTHS_PER_YEAR * 100
    rates.columns = CURRENCIES + ["USD"]
    rates.index = rates.index.to_timestamp()

    fig, (ax, legax) = plt.subplots(
        1, 2, figsize=FULL_WIDTH, gridspec_kw={"width_ratios": [9, 1]}
    )

    for ccy in CURRENCIES:
        ax.plot(
            rates.index,
            rates[ccy],
            color=CURRENCY_COLORS[ccy],
            linewidth=1.2,
            label=ccy,
        )
    ax.plot(
        rates.index,
        rates["USD"],
        color=CURRENCY_COLORS["USD"],
        linewidth=2.0,
        label="USD",
    )
    add_zlb_band(ax)

    ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.6)
    ax.set_xlabel("Year")
    ax.set_ylabel(r"Annualized rate (\% per year)")
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    h, l = ax.get_legend_handles_labels()
    legax.axis("off")
    legax.legend(
        h,
        l,
        loc="center",
        ncol=1,
        frameon=False,
    )
    save_pdf(fig, OVERNIGHT_RATES_FIG_PATH)


def run():

    setup_style()

    raw, excess = load_inputs()

    dollar_returns = construct_dollar_returns(raw, excess)

    if len(dollar_returns.dropna()) != 360:
        raise ValueError(
            f"Expected 360 observations, got {len(dollar_returns.dropna())}"
        )

    perf = performance_table(dollar_returns)

    dollar_returns.to_parquet(DOLLAR_RETURNS_PATH)
    perf.to_csv(DOLLAR_PERF_PATH)

    plot_overnight_rates(raw)

    return perf


def main():
    perf = run()
    print("Dollar strategy performance:")
    print(perf.round(3).to_string())


if __name__ == "__main__":
    main()
