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
FACTOR_ORDER = ["CS-CARRY", "TS-CARRY", "CS-MOM", "TS-MOM", "DOLLAR", "DOLLAR-CARRY"]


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

    fig, (ax, legax) = plt.subplots(
        1, 2, figsize=FULL_WIDTH, gridspec_kw={"width_ratios": [9, 1]}
    )
    add_stress_bands(ax, annotate=True)

    for col in FACTOR_ORDER:
        ax.plot(
            cum.index,
            cum[col],
            color=FACTOR_COLORS[col],
            linewidth=1.4,
            label=col,
        )

    # ax.set_yscale("log")
    # ax.set_title("Cumulative returns of the six factor strategies (log scale)")
    ax.set_xlabel("Year")
    ax.set_ylabel(r"Growth of \$1")
    _format_year_axis(ax)
    ax.axhline(1.0, color="black", linewidth=0.6, alpha=0.6)

    h, l = ax.get_legend_handles_labels()
    legax.axis("off")
    legax.legend(
        h,
        l,
        loc="center",
        ncol=1,
        frameon=False,
    )
    save_pdf(fig, FACTOR_CUMULATIVE_FIG_PATH)


# ---------------------------------------------------------------------------
# Entry points
# ---------------------------------------------------------------------------
def run() -> None:
    """Render the two cross-script summary plots."""
    setup_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot_cumulative_factor_returns()
    print("Saved figures/cumulative_factor_returns.pdf")


def main() -> None:
    run()


if __name__ == "__main__":
    main()
