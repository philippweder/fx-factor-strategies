"""
carry_strategies.py
-------------------
Constructs the part 4 carry strategies.

Inputs:
  data/raw_data.parquet
  data/excess_returns_eval.parquet

Outputs:
  data/carry_returns.parquet
  data/cs_carry_weights.parquet
  data/ts_carry_weights.parquet
  data/carry_performance.csv
  data/forward_discount_correlations.csv
  figures/cs_carry_weights.pdf
  figures/cs_carry_weights_stacked_area.pdf
  figures/carry_weights_panels.pdf       (CS vs TS side by side)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import (
    CURRENCY_COLORS,
    FULL_WIDTH,
    FULL_WIDTH_TALL,
    save_pdf,
    setup_style,
)

DATA_DIR = Path(__file__).parent / "data"
FIGURES_DIR = Path(__file__).parent / "figures"

RAW_DATA_PATH = DATA_DIR / "raw_data.parquet"
EVAL_RETURNS_PATH = DATA_DIR / "excess_returns_eval.parquet"

CARRY_RETURNS_PATH = DATA_DIR / "carry_returns.parquet"
CS_CARRY_WEIGHTS_PATH = DATA_DIR / "cs_carry_weights.parquet"
TS_CARRY_WEIGHTS_PATH = DATA_DIR / "ts_carry_weights.parquet"
CARRY_PERFORMANCE_PATH = DATA_DIR / "carry_performance.csv"
FORWARD_DISCOUNT_CORR_PATH = DATA_DIR / "forward_discount_correlations.csv"
CS_CARRY_WEIGHTS_FIG_PATH = FIGURES_DIR / "cs_carry_weights"
CS_CARRY_STACKED_WEIGHTS_FIG_PATH = FIGURES_DIR / "cs_carry_weights_stacked_area"
CARRY_WEIGHTS_PANELS_FIG_PATH = FIGURES_DIR / "carry_weights_panels"

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]
MONTHS_PER_YEAR = 12


def _ensure_period_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with a monthly PeriodIndex."""
    out = df.copy()
    if not isinstance(out.index, pd.PeriodIndex):
        out.index = pd.DatetimeIndex(out.index).to_period("M")
    return out


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw spot/forward/rate panel and evaluation excess returns."""
    raw = _ensure_period_index(
        pd.read_parquet(RAW_DATA_PATH)
    )  # NOTE: maybe safer to create a dedicated raw eval file?
    excess = _ensure_period_index(pd.read_parquet(EVAL_RETURNS_PATH))
    return raw, excess


def interest_rate_differentials(raw: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly interest-rate differentials r_i - r_US."""
    diffs = pd.DataFrame(index=raw.index)
    for ccy in CURRENCIES:
        diffs[ccy] = raw[f"rate_{ccy}"] - raw["rate_USD"]
    return diffs


def cs_carry_weights(diffs: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional carry weights from equation (2)."""
    ranks = diffs.rank(axis=1, method="first", ascending=True)
    centered = ranks - (len(CURRENCIES) + 1) / 2
    long_sums = centered.where(centered > 0, 0).sum(axis=1)
    return centered.div(long_sums, axis=0)


def ts_carry_weights(diffs: pd.DataFrame) -> pd.DataFrame:
    """Time-series carry weights from equation (3)."""
    return np.sign(diffs) / len(CURRENCIES)


def align_formation_signals_to_returns(
    signal: pd.DataFrame, returns: pd.DataFrame
) -> pd.DataFrame:
    """
    Align month-t signals with month-(t+1) realized returns.

    Evaluation returns are indexed by the realized return month. For example,
    the January 1995 return uses signals observable at the end of December 1994.
    """
    formation_months = returns.index - 1
    aligned = signal.reindex(
        formation_months
    )  # trims raw signal data to formation months needed (drop holdout rows)
    aligned.index = returns.index  # shift formation signal month -> return month
    return aligned


def construct_carry_returns(
    raw: pd.DataFrame, excess_returns: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return carry strategy returns and their aligned portfolio weights."""
    returns = excess_returns.rename(columns=lambda col: col.replace("excess_", ""))
    diffs = interest_rate_differentials(raw)

    cs_weights = align_formation_signals_to_returns(cs_carry_weights(diffs), returns)
    ts_weights = align_formation_signals_to_returns(ts_carry_weights(diffs), returns)

    carry_returns = pd.DataFrame(index=returns.index)
    carry_returns["CS-CARRY"] = (cs_weights * returns).sum(axis=1)
    carry_returns["TS-CARRY"] = (ts_weights * returns).sum(axis=1)

    return carry_returns, cs_weights, ts_weights


def performance_table(returns: pd.DataFrame) -> pd.DataFrame:
    """Compute the part 4 performance statistics."""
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


def forward_discount_correlations(raw: pd.DataFrame) -> pd.DataFrame:
    """Correlate log forward discounts log(S/F) with rate differentials."""
    rows: list[dict[str, float | str]] = []
    diffs = interest_rate_differentials(raw)
    eval_raw = raw.loc[pd.Period("1995-01", "M") : pd.Period("2024-12", "M")]

    for ccy in CURRENCIES:
        fd = np.log(eval_raw[f"spot_{ccy}"] / eval_raw[f"fwd_{ccy}"])
        corr = fd.corr(diffs.loc[eval_raw.index, ccy])
        rows.append({"currency": ccy, "correlation": corr})

    out = pd.DataFrame(rows).set_index("currency")
    out.loc["Average"] = out["correlation"].mean()
    return out


def _stacked_carry_panel(
    ax,
    weights: pd.DataFrame,
    title: str | None = None,
) -> None:
    """Render one stacked-area carry-weight panel on the given Axes."""
    plot_data = weights[CURRENCIES]
    long_weights = plot_data.clip(lower=0)
    short_weights = plot_data.clip(upper=0)
    dates = plot_data.index.to_timestamp()
    colors = [CURRENCY_COLORS[ccy] for ccy in CURRENCIES]

    ax.stackplot(
        dates,
        [long_weights[ccy] for ccy in CURRENCIES],
        labels=CURRENCIES,
        colors=colors,
        alpha=0.9,
        linewidth=0.25,
        edgecolor="white",
    )
    ax.stackplot(
        dates,
        [short_weights[ccy] for ccy in CURRENCIES],
        colors=colors,
        alpha=0.9,
        linewidth=0.25,
        edgecolor="white",
    )

    ax.axhline(0, color="black", linewidth=0.8)
    if title is not None:
        ax.set_title(title)
    ax.set_ylabel("Portfolio weight")
    ax.set_ylim(-1.10, 1.10)
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, axis="y", alpha=0.30)


def plot_cs_carry_weights(weights: pd.DataFrame) -> None:
    """
    Save a heatmap of CS-CARRY weights over time (PDF).

    Uses a discrete RdBu colormap with one level per attainable rank so
    the six tilt magnitudes are visually distinct in the report.
    """
    plot_data = weights[CURRENCIES].T
    n = len(CURRENCIES)
    levels = np.unique(plot_data.values.round(10))  # the n attainable weight values
    half_gap = np.diff(levels).min() / 2
    boundaries = np.concatenate(
        [
            [levels[0] - half_gap],
            (levels[:-1] + levels[1:]) / 2,
            [levels[-1] + half_gap],
        ]
    )
    cmap = plt.get_cmap("RdBu", n)
    norm = mpl.colors.BoundaryNorm(boundaries, n)

    fig = plt.figure(figsize=FULL_WIDTH, layout="constrained")
    ax = fig.subplots(1, 1, squeeze=True)
    image = ax.imshow(
        plot_data,
        aspect="auto",
        cmap=cmap,
        norm=norm,
        interpolation="nearest",
    )

    tick_positions = np.arange(0, len(weights), 60)
    tick_labels = [str(weights.index[pos].year) for pos in tick_positions]

    ax.set_xticks(tick_positions)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(np.arange(len(CURRENCIES)))
    ax.set_yticklabels(CURRENCIES)
    ax.set_xlabel("Month")
    ax.set_ylabel("Currency")
    ax.grid(False)

    colorbar = fig.colorbar(image, ax=ax, pad=0.025)
    colorbar.set_ticks(levels)
    colorbar.set_label("Portfolio weight")

    save_pdf(fig, CS_CARRY_WEIGHTS_FIG_PATH)


def plot_cs_carry_weights_stacked_area(weights: pd.DataFrame) -> None:
    """Save a stacked area chart of long and short CS-CARRY weights (PDF)."""
    fig, ax = plt.subplots(figsize=FULL_WIDTH)
    _stacked_carry_panel(ax, weights)
    ax.set_xlabel("Month")
    save_pdf(fig, CS_CARRY_STACKED_WEIGHTS_FIG_PATH)


def plot_carry_weights_panels(
    cs_weights: pd.DataFrame, ts_weights: pd.DataFrame
) -> None:
    """
    Plot 2 (Section 4(a)-(b)): CS-CARRY vs TS-CARRY weights, side by side.

    Two vertically stacked panels (so the shared time axis is directly
    comparable) showing how the cross-sectional rule produces a graduated
    long/short tilt across currencies while the time-series rule applies a
    flat +/- 1/N to each currency independently of the others.
    """
    fig, axes = plt.subplots(2, 1, figsize=FULL_WIDTH_TALL, sharex=True)

    _stacked_carry_panel(
        axes[0], cs_weights, title=r"CS-CARRY weights (rank-based tilt)"
    )
    _stacked_carry_panel(
        axes[1],
        ts_weights,
        title=r"TS-CARRY weights ($\pm 1/N$ per sign)",
    )
    axes[1].set_xlabel("Month")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(CURRENCIES),
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    fig.subplots_adjust(bottom=0.10)
    save_pdf(fig, CARRY_WEIGHTS_PANELS_FIG_PATH)


def run() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build all part 4 carry outputs and return performance/correlation tables."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    setup_style()

    raw, excess_returns = load_inputs()
    carry_returns, cs_weights, ts_weights = construct_carry_returns(raw, excess_returns)

    if len(carry_returns.dropna()) != 360:
        raise ValueError(
            f"Expected 360 carry returns, got {len(carry_returns.dropna())}"
        )

    perf = performance_table(carry_returns)
    fd_corr = forward_discount_correlations(raw)

    carry_returns.to_parquet(CARRY_RETURNS_PATH)
    cs_weights.to_parquet(CS_CARRY_WEIGHTS_PATH)
    ts_weights.to_parquet(TS_CARRY_WEIGHTS_PATH)
    perf.to_csv(CARRY_PERFORMANCE_PATH)
    fd_corr.to_csv(FORWARD_DISCOUNT_CORR_PATH)

    plot_cs_carry_weights(cs_weights)
    plot_cs_carry_weights_stacked_area(cs_weights)
    plot_carry_weights_panels(cs_weights, ts_weights)

    return perf, fd_corr


def main() -> None:
    perf, fd_corr = run()
    print("Carry strategy performance:")
    print(perf.round(3).to_string())
    print()
    print("Forward discount / interest-rate differential correlations:")
    print(fd_corr.round(3).to_string())


if __name__ == "__main__":
    main()
