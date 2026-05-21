"""
combined_plots.py
-----------------
Cross-script figures that draw together outputs of multiple earlier
scripts. Run after the rest of the pipeline so all required parquet/csv
files are already on disk.

Plots produced
--------------
- figures/cumulative_factor_returns.pdf
    (Plot 1) Cumulative returns of the six factor strategies
    (CS-CARRY, TS-CARRY, CS-MOM, TS-MOM, DOLLAR, DOLLAR-CARRY).
    Log scale, common $1 start in January 1995, stress bands shaded.

- figures/cumulative_portfolio_comparison.pdf
    (Plot 5) Cumulative returns of the headline portfolios:
    EW-CCY (= scaled DOLLAR), MV-CCY, MV-FAC, CCV-Exp, CCV-FM.
    Log scale; ties the in-sample (Section 7) and out-of-sample
    (Section 8) analyses together.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import (
    FACTOR_COLORS,
    FULL_WIDTH,
    PORTFOLIO_COLORS,
    add_stress_bands,
    save_pdf,
    setup_style,
)

DATA_DIR = Path(__file__).parent / "data"
FIGURES_DIR = Path(__file__).parent / "figures"

CARRY_RETURNS_PATH = DATA_DIR / "carry_returns.parquet"
MOM_RETURNS_PATH = DATA_DIR / "momentum_returns.parquet"
DOLLAR_RETURNS_PATH = DATA_DIR / "dollar_returns.parquet"
PORT_RETURNS_PATH = DATA_DIR / "portfolio_returns.parquet"
CMVE_EXP_PATH = DATA_DIR / "cmve_returns_exp.parquet"
CMVE_FM_PATH = DATA_DIR / "cmve_returns_fm.parquet"

FACTOR_CUMULATIVE_FIG_PATH = FIGURES_DIR / "cumulative_factor_returns"
PORTFOLIO_COMPARISON_FIG_PATH = FIGURES_DIR / "cumulative_portfolio_comparison"

FACTOR_ORDER = ["CS-CARRY", "TS-CARRY", "CS-MOM", "TS-MOM", "DOLLAR", "DOLLAR-CARRY"]
PORTFOLIO_ORDER = ["EW-CCY", "MV-CCY", "MV-FAC", "CCV-Exp", "CCV-FM"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _ensure_period_index(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.PeriodIndex):
        df.index = pd.DatetimeIndex(df.index).to_period("M")
    return df


def _cumulative_index(returns: pd.DataFrame) -> pd.DataFrame:
    """Compound monthly returns into a $1-start index (cumprod of 1 + r)."""
    return (1.0 + returns.fillna(0.0)).cumprod()


def _format_year_axis(ax, every: int = 5) -> None:
    ax.xaxis.set_major_locator(mdates.YearLocator(every))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))


# ---------------------------------------------------------------------------
# Plot 1
# ---------------------------------------------------------------------------
def plot_cumulative_factor_returns() -> None:
    carry = _ensure_period_index(pd.read_parquet(CARRY_RETURNS_PATH))
    mom = _ensure_period_index(pd.read_parquet(MOM_RETURNS_PATH))
    dollar = _ensure_period_index(pd.read_parquet(DOLLAR_RETURNS_PATH))

    factors = pd.concat([carry, mom, dollar], axis=1)[FACTOR_ORDER]
    cum = _cumulative_index(factors)
    cum.index = cum.index.to_timestamp()

    fig, ax = plt.subplots(figsize=FULL_WIDTH)
    add_stress_bands(ax, annotate=True)

    for col in FACTOR_ORDER:
        ax.plot(
            cum.index,
            cum[col],
            color=FACTOR_COLORS[col],
            linewidth=1.4,
            label=col,
        )

    ax.set_yscale("log")
    ax.set_title("Cumulative returns of the six factor strategies (log scale)")
    ax.set_xlabel("Year")
    ax.set_ylabel(r"Growth of \$1")
    _format_year_axis(ax)
    ax.axhline(1.0, color="black", linewidth=0.6, alpha=0.6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=len(FACTOR_ORDER),
        frameon=False,
    )
    save_pdf(fig, FACTOR_CUMULATIVE_FIG_PATH)


# ---------------------------------------------------------------------------
# Plot 5
# ---------------------------------------------------------------------------
def plot_cumulative_portfolio_comparison() -> None:
    in_sample = _ensure_period_index(pd.read_parquet(PORT_RETURNS_PATH))
    cmve_exp = _ensure_period_index(pd.read_parquet(CMVE_EXP_PATH))
    cmve_fm = _ensure_period_index(pd.read_parquet(CMVE_FM_PATH))

    series = pd.concat(
        [
            in_sample[["EW-CCY", "MV-CCY", "MV-FAC"]],
            cmve_exp.rename(columns={cmve_exp.columns[0]: "CCV-Exp"}),
            cmve_fm.rename(columns={cmve_fm.columns[0]: "CCV-FM"}),
        ],
        axis=1,
    )[PORTFOLIO_ORDER]

    # Common start at January 1995 so the log-scale comparison is meaningful.
    series = series.dropna()
    cum = _cumulative_index(series)
    cum.index = cum.index.to_timestamp()

    fig, ax = plt.subplots(figsize=FULL_WIDTH)
    add_stress_bands(ax, annotate=True)

    for col in PORTFOLIO_ORDER:
        ax.plot(
            cum.index,
            cum[col],
            color=PORTFOLIO_COLORS[col],
            linewidth=1.6 if col.startswith("CCV") else 1.3,
            linestyle="--" if col.startswith("CCV") else "-",
            label=col,
        )

    ax.set_yscale("log")
    ax.set_title(
        r"Cumulative returns: in-sample MV vs out-of-sample CMVE "
        r"(all at 10\% target volatility)"
    )
    ax.set_xlabel("Year")
    ax.set_ylabel(r"Growth of \$1 (log scale)")
    _format_year_axis(ax)
    ax.axhline(1.0, color="black", linewidth=0.6, alpha=0.6)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=len(PORTFOLIO_ORDER),
        frameon=False,
    )
    save_pdf(fig, PORTFOLIO_COMPARISON_FIG_PATH)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def run() -> None:
    """Render the two cross-script summary plots."""
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_cumulative_factor_returns()
    plot_cumulative_portfolio_comparison()
    print(
        "Saved figures/cumulative_factor_returns.pdf and "
        "figures/cumulative_portfolio_comparison.pdf"
    )


def main() -> None:
    run()


if __name__ == "__main__":
    main()
