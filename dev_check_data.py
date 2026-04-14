"""
dev_check_data.py
-----------------
Loads data/raw_data.parquet and produces:
  1. Summary statistics per currency (spot, forward, interest rate).
  2. A multi-panel figure: spot rates, forward premiums, and interest rates
     over time, plus a forward-parity scatter and a correlation heat-map.

Usage:
  python dev_check_data.py            # shows plots interactively
  python dev_check_data.py --save     # saves figures to data/figures/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_PATH = Path(__file__).parent / "data" / "raw_data.parquet"
FIGURES_DIR = Path(__file__).parent / "data" / "figures"

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]

# Seaborn style
sns.set_theme(style="whitegrid", palette="tab10")
COLORS = sns.color_palette("tab10", n_colors=len(CURRENCIES))
CCY_COLOR = dict(zip(CURRENCIES, COLORS))


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------


def load_panel() -> pd.DataFrame:
    panel = pd.read_parquet(DATA_PATH)
    if not isinstance(panel.index, pd.PeriodIndex):
        panel.index = pd.DatetimeIndex(panel.index).to_period("M")
    return panel


# ---------------------------------------------------------------------------
# Summary statistics
# ---------------------------------------------------------------------------


def print_summary_stats(panel: pd.DataFrame) -> None:
    dates = pd.DatetimeIndex(panel.index.to_timestamp())

    print("=" * 72)
    print("PANEL OVERVIEW")
    print("=" * 72)
    print(f"  Observations : {len(panel):,}  ({panel.index.min()} – {panel.index.max()})")
    print(f"  Columns      : {len(panel.columns)}")
    missing = panel.isna().sum()
    if missing.any():
        print("\n  Missing values:")
        print(missing[missing > 0].to_string())
    else:
        print("  Missing values: none")

    for ccy in CURRENCIES:
        spot = panel[f"spot_{ccy}"]
        fwd = panel[f"fwd_{ccy}"]
        rate = panel[f"rate_{ccy}"] * 1200  # back to annualised %

        # Forward premium = (F - S) / S  (annualised ×12 to get yearly %)
        fp = (fwd - spot) / spot * 12

        print()
        print(f"  {'─'*68}")
        print(f"  {ccy}")
        print(f"  {'─'*68}")
        print(f"  {'':30s}  {'mean':>8}  {'std':>8}  {'min':>8}  {'max':>8}")
        for label, series in [
            (f"spot_{ccy}  (USD per unit)", spot),
            (f"fwd_{ccy}   (USD per unit)", fwd),
            (f"rate_{ccy}  (ann. %)", rate),
            (f"fwd premium {ccy} (ann. %)", fp),
        ]:
            s = series.dropna()
            print(
                f"  {label:30s}  {s.mean():8.4f}  {s.std():8.4f}"
                f"  {s.min():8.4f}  {s.max():8.4f}"
            )

    # Rate differential table (vs USD)
    print()
    print("  " + "─" * 68)
    print("  Interest-rate differentials  (foreign − USD, annualised %, mean)")
    print("  " + "─" * 68)
    rate_usd = panel["rate_USD"] * 1200
    for ccy in CURRENCIES:
        diff = (panel[f"rate_{ccy}"] - panel["rate_USD"]) * 1200
        print(f"  {ccy}: {diff.mean():+.4f}%  (std {diff.std():.4f}%)")

    print("=" * 72)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _period_to_datetime(index: pd.PeriodIndex) -> pd.DatetimeIndex:
    return index.to_timestamp()


def fig_spot_rates(panel: pd.DataFrame) -> plt.Figure:
    """Time series of spot exchange rates (USD per foreign unit)."""
    dates = _period_to_datetime(panel.index)
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    fig.suptitle("Spot Exchange Rates  (USD per foreign unit)", fontsize=14, y=1.01)

    for ax, ccy in zip(axes.flat, CURRENCIES):
        ax.plot(dates, panel[f"spot_{ccy}"], color=CCY_COLOR[ccy], linewidth=1.2)
        ax.set_title(ccy)
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))

    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def fig_forward_premium(panel: pd.DataFrame) -> plt.Figure:
    """Annualised forward premium (F−S)/S × 12 for each currency."""
    dates = _period_to_datetime(panel.index)
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    fig.suptitle("Annualised Forward Premium  ((F − S)/S × 12)", fontsize=14, y=1.01)

    for ax, ccy in zip(axes.flat, CURRENCIES):
        fp = (panel[f"fwd_{ccy}"] - panel[f"spot_{ccy}"]) / panel[f"spot_{ccy}"] * 12
        ax.plot(dates, fp * 100, color=CCY_COLOR[ccy], linewidth=1.2)
        ax.axhline(0, color="black", linewidth=0.6, linestyle="--")
        ax.set_title(ccy)
        ax.set_ylabel("%")
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def fig_interest_rates(panel: pd.DataFrame) -> plt.Figure:
    """Annualised interest rates for all currencies on one chart."""
    dates = _period_to_datetime(panel.index)
    fig, ax = plt.subplots(figsize=(14, 5))
    ax.set_title("Short-term Interest Rates  (annualised %)", fontsize=13)

    ax.plot(dates, panel["rate_USD"] * 1200, color="black", linewidth=1.4,
            label="USD", zorder=5)
    for ccy in CURRENCIES:
        ax.plot(dates, panel[f"rate_{ccy}"] * 1200, color=CCY_COLOR[ccy],
                linewidth=1.0, alpha=0.85, label=ccy)

    ax.axhline(0, color="grey", linewidth=0.6, linestyle=":")
    ax.set_ylabel("%")
    ax.legend(ncol=4, fontsize=9)
    fig.tight_layout()
    return fig


def fig_cip_scatter(panel: pd.DataFrame) -> plt.Figure:
    """
    Covered Interest Parity (CIP) scatter:
    x = interest-rate differential (r_f − r_USD, ann.)
    y = forward premium ((F−S)/S × 12, ann.)

    CIP: F = S*(1+r_USD)/(1+r_f)  =>  fp ≈ r_USD − r_f = −Δr
    So points should cluster on the −45° line (slope = −1).
    """
    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    fig.suptitle(
        "CIP Check:  forward premium vs interest-rate differential  (annualised %)",
        fontsize=13, y=1.01,
    )

    for ax, ccy in zip(axes.flat, CURRENCIES):
        rd = (panel[f"rate_{ccy}"] - panel["rate_USD"]) * 1200
        fp = (panel[f"fwd_{ccy}"] - panel[f"spot_{ccy}"]) / panel[f"spot_{ccy}"] * 1200

        valid = rd.notna() & fp.notna()
        x, y = rd[valid].values, fp[valid].values

        ax.scatter(x, y, color=CCY_COLOR[ccy], s=6, alpha=0.6)

        lim = max(abs(x).max(), abs(y).max()) * 1.05
        ax.plot([-lim, lim], [lim, -lim], "k--", linewidth=0.8, label="CIP (−45°)")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("r_f − r_USD  (%)")
        ax.set_ylabel("(F−S)/S × 12  (%)")
        ax.set_title(ccy)

        # OLS slope
        if len(x) > 2:
            slope, intercept = np.polyfit(x, y, 1)
            xline = np.linspace(-lim, lim, 100)
            ax.plot(xline, slope * xline + intercept, color="red",
                    linewidth=1.0, label=f"OLS β={slope:.2f}")
        ax.legend(fontsize=7)

    fig.tight_layout()
    return fig


def fig_correlation_heatmap(panel: pd.DataFrame) -> plt.Figure:
    """Correlation matrix of spot-rate log returns."""
    spot_cols = [f"spot_{c}" for c in CURRENCIES]
    log_returns = np.log(panel[spot_cols]).diff().dropna()
    corr = log_returns.corr()
    corr.columns = CURRENCIES
    corr.index = CURRENCIES

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        corr, ax=ax, annot=True, fmt=".2f", cmap="RdYlGn",
        vmin=-1, vmax=1, linewidths=0.5, square=True,
        annot_kws={"fontsize": 9},
    )
    ax.set_title("Correlation of Spot-Rate Log Returns", fontsize=13)
    fig.tight_layout()
    return fig


def fig_rate_differentials(panel: pd.DataFrame) -> plt.Figure:
    """Time series of interest-rate differentials vs USD."""
    dates = _period_to_datetime(panel.index)
    fig, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True)
    fig.suptitle("Interest-Rate Differentials  (r_f − r_USD, annualised %)",
                 fontsize=14, y=1.01)

    for ax, ccy in zip(axes.flat, CURRENCIES):
        diff = (panel[f"rate_{ccy}"] - panel["rate_USD"]) * 1200
        ax.fill_between(dates, diff, 0,
                        where=diff >= 0, color=CCY_COLOR[ccy], alpha=0.5)
        ax.fill_between(dates, diff, 0,
                        where=diff < 0, color="red", alpha=0.3)
        ax.axhline(0, color="black", linewidth=0.6)
        ax.set_title(ccy)
        ax.set_ylabel("%")

    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualise and sanity-check raw_data.parquet."
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save figures to data/figures/ instead of displaying them.",
    )
    args = parser.parse_args()

    panel = load_panel()
    print_summary_stats(panel)

    figures: list[tuple[str, plt.Figure]] = [
        ("spot_rates", fig_spot_rates(panel)),
        ("forward_premium", fig_forward_premium(panel)),
        ("interest_rates", fig_interest_rates(panel)),
        ("cip_scatter", fig_cip_scatter(panel)),
        ("correlation_heatmap", fig_correlation_heatmap(panel)),
        ("rate_differentials", fig_rate_differentials(panel)),
    ]

    if args.save:
        FIGURES_DIR.mkdir(parents=True, exist_ok=True)
        for name, fig in figures:
            path = FIGURES_DIR / f"{name}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(f"Saved {path}")
        plt.close("all")
    else:
        plt.show()


if __name__ == "__main__":
    main()
