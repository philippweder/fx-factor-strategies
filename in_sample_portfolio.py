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
  data/dollar_factor_diagnostics.csv  (PC1 loadings + RP-DOLLAR correlation)
  figures/currency_corr_heatmap.pdf   (heatmap + scree + PC1 loadings)
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from plot_style import FULL_WIDTH_TALL, HALF_WIDTH, save_pdf, setup_style

DATA_DIR = Path(__file__).parent / "data"
FIGURES_DIR = Path(__file__).parent / "figures"

EXCESS_RETURNS_PATH = DATA_DIR / "excess_returns_eval.parquet"
CARRY_RETURNS_PATH = DATA_DIR / "carry_returns.parquet"
MOM_RETURNS_PATH = DATA_DIR / "momentum_returns.parquet"
DOLLAR_RETURNS_PATH = DATA_DIR / "dollar_returns.parquet"

PORT_RETURNS_PATH = DATA_DIR / "portfolio_returns.parquet"
PORT_PERF_PATH = DATA_DIR / "portfolio_performance.csv"
DOLLAR_DIAG_PATH = DATA_DIR / "dollar_factor_diagnostics.csv"
CCY_CORR_FIG_PATH = FIGURES_DIR / "currency_corr_heatmap"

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


def compute_pc1_loadings(excess: pd.DataFrame) -> tuple[pd.Series, np.ndarray]:
    """
    Return the PC1 loadings on each currency plus the variance shares of all PCs.

    The correlation matrix is decomposed via `np.linalg.eigh`; the eigenvector
    of the largest eigenvalue is sign-normalised so its loadings sum to a
    positive number (the natural "long the dollar basket" convention).
    """
    returns = excess.rename(columns=lambda c: c.replace("excess_", ""))[CURRENCIES]
    corr = returns.corr()

    eigvals, eigvecs = np.linalg.eigh(corr.values)
    order = eigvals.argsort()[::-1]  # descending
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    pc1 = eigvecs[:, 0]
    if pc1.sum() < 0:
        pc1 = -pc1

    return pd.Series(pc1, index=CURRENCIES, name="PC1"), eigvals / eigvals.sum()


def compute_rp_dollar_correlation(
    excess: pd.DataFrame, dollar: pd.DataFrame
) -> float:
    """
    Correlation between RP-CCY and the DOLLAR factor.

    Both series come from the same currency cross-section, so this number
    quantifies how close the risk-parity portfolio is to the equal-weighted
    (dollar) basket once their volatilities are normalised — and therefore
    how much of the "RP-CCY ≈ MV-CCY in Sharpe" result is just a relabelling
    of the dollar exposure.
    """
    rp = currency_portfolios(excess)["RP-CCY"]
    common_idx = rp.index.intersection(dollar.index)
    return rp.loc[common_idx].corr(dollar.loc[common_idx, "DOLLAR"])


def plot_currency_correlation_heatmap(excess: pd.DataFrame) -> pd.Series:
    """
    Plot 4 (Section 7(c)): correlation heatmap of currency excess returns,
    alongside a scree plot and a PC1-loadings bar chart.

    The dominance of the first eigenvalue (scree) plus the roughly equal
    positive loadings on AUD/CAD/EUR/GBP/NZD with a noticeably smaller JPY
    loading (PC1 bar) is the direct visual evidence of the single-factor
    (dollar) structure that explains the RP-vs-MV Sharpe gap.

    Returns the PC1 loadings so the caller can include them in the printed
    diagnostics table.
    """
    returns = excess.rename(columns=lambda c: c.replace("excess_", ""))[CURRENCIES]
    corr = returns.corr()
    pc1, eigvals_share = compute_pc1_loadings(excess)

    fig, (ax_heat, ax_scree, ax_pc1) = plt.subplots(
        1,
        3,
        figsize=(FULL_WIDTH_TALL[0] + 1.5, HALF_WIDTH[1] + 0.5),
        width_ratios=[1.3, 1.0, 1.0],
    )

    # Heatmap
    im = ax_heat.imshow(
        corr.values, cmap="RdBu_r", vmin=-1.0, vmax=1.0, interpolation="nearest"
    )
    ax_heat.set_xticks(range(len(CURRENCIES)))
    ax_heat.set_yticks(range(len(CURRENCIES)))
    ax_heat.set_xticklabels(CURRENCIES)
    ax_heat.set_yticklabels(CURRENCIES)
    ax_heat.set_title("Correlation of currency excess returns")
    ax_heat.grid(False)
    for i in range(len(CURRENCIES)):
        for j in range(len(CURRENCIES)):
            text_color = "white" if abs(corr.values[i, j]) > 0.55 else "black"
            ax_heat.text(
                j,
                i,
                f"{corr.values[i, j]:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=8,
            )
    fig.colorbar(im, ax=ax_heat, fraction=0.046, pad=0.04)

    # Scree
    idx = np.arange(1, len(eigvals_share) + 1)
    ax_scree.bar(idx, eigvals_share, color="#1f77b4", alpha=0.85, edgecolor="black")
    ax_scree.set_xticks(idx)
    ax_scree.set_xlabel("Principal component")
    ax_scree.set_ylabel("Share of total variance")
    ax_scree.set_title("Eigenvalue scree")
    ax_scree.set_ylim(0, 1.0)
    for k, v in zip(idx, eigvals_share):
        # Use \% — bare "%" is a LaTeX comment character.
        ax_scree.text(
            k, v + 0.02, rf"{v * 100:.0f}\%", ha="center", va="bottom", fontsize=8
        )

    # PC1 loadings
    colors_pc1 = ["#1f77b4" if c != "JPY" else "#d62728" for c in CURRENCIES]
    ax_pc1.bar(
        CURRENCIES, pc1.values, color=colors_pc1, alpha=0.85, edgecolor="black"
    )
    ax_pc1.axhline(0, color="black", linewidth=0.6)
    ax_pc1.set_xlabel("Currency")
    ax_pc1.set_ylabel("PC1 loading")
    ax_pc1.set_title("PC1 loadings (dollar factor)")
    ymax = max(0.6, pc1.values.max() + 0.1)
    ax_pc1.set_ylim(min(-0.1, pc1.values.min() - 0.05), ymax)
    for c, v in zip(CURRENCIES, pc1.values):
        ax_pc1.text(c, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    save_pdf(fig, CCY_CORR_FIG_PATH)

    return pc1


def print_dollar_diagnostics(
    pc1: pd.Series, eigvals_share: np.ndarray, rp_dollar_corr: float
) -> pd.DataFrame:
    """
    Print PC1 loadings and the RP-DOLLAR correlation in a structured block,
    and return them as a DataFrame for downstream saving.
    """
    width = 64
    border = "=" * width
    print(border)
    print("In-sample dollar-factor diagnostics (Section 7(c))".center(width))
    print(border)

    print("\nPC1 loadings on currency excess returns:")
    loadings_df = pc1.round(3).to_frame()
    loadings_df.index.name = "Currency"
    print(loadings_df.to_string())
    print(f"\nPC1 variance share: {eigvals_share[0]:.1%}")
    print(
        "(Cumulative top-2 PCs: "
        f"{(eigvals_share[0] + eigvals_share[1]):.1%})"
    )

    print(f"\ncorr(RP-CCY, DOLLAR) = {rp_dollar_corr:.4f}")
    print(border)

    diag = pc1.to_frame("pc1_loading")
    diag.loc["__pc1_variance_share__"] = eigvals_share[0]
    diag.loc["__corr_rp_ccy_dollar__"] = rp_dollar_corr
    return diag


def run() -> pd.DataFrame:
    setup_style()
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

    pc1 = plot_currency_correlation_heatmap(excess)
    _, eigvals_share = compute_pc1_loadings(excess)
    rp_dollar_corr = compute_rp_dollar_correlation(excess, dollar)

    diag = print_dollar_diagnostics(pc1, eigvals_share, rp_dollar_corr)
    diag.to_csv(DOLLAR_DIAG_PATH)

    return perf


def main():
    perf = run()
    print("Portfolio performance (Table 3):")
    print(perf.round(3).to_string())


if __name__ == "__main__":
    main()
