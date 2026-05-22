"""
out_of_sample_portfolio.py
--------------------------
Constructs Part 8: Out-of-sample Portfolios Analysis.

(a) EWMA covariance matrix
(b) Expanding mean forecast
(c) Fama-MacBeth mean forecast
(d) Fama-MacBeth coefficients
(e) Constant conditional volatility portfolios
(f) Performance evaluation

Inputs:
  data/excess_returns_eval.parquet
  data/excess_returns_holdout.parquet

Outputs:
  data/ewma_covariances.parquet
  data/expanding_means.parquet
  data/cmve_weights_exp.parquet
  data/cmve_returns_exp.parquet
  data/cmve_weights_fm.parquet
  data/cmve_returns_fm.parquet
  data/fm_coefficient_estimates.csv
  data/fm_coefficient_averages.csv
  data/fm_coefficients.csv
  data/oos_performance.csv
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import acf

from plot_style import (
    FULL_WIDTH,
    FULL_WIDTH_TALL,
    PORTFOLIO_COLORS,
    add_stress_bands,
    save_pdf,
    setup_style,
)

# ---------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"
FIGURES_DIR = Path(__file__).parent / "figures"

EVAL_PATH = DATA_DIR / "excess_returns_eval.parquet"
HOLDOUT_PATH = DATA_DIR / "excess_returns_holdout.parquet"

SIGMA_PATH = DATA_DIR / "ewma_covariances.parquet"
MU_PATH = DATA_DIR / "expanding_means.parquet"
FM_COEFFICIENT_ESTIMATES_PATH = DATA_DIR / "fm_coefficient_estimates.csv"
FM_COEFFICIENT_AVERAGES_PATH = DATA_DIR / "fm_coefficient_averages.csv"
FM_COEFFICIENTS_FIG_PATH = FIGURES_DIR / "fm_coefficients"
FORECAST_VOL_FIG_PATH = FIGURES_DIR / "forecast_vol"

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]
LAMBDA = 0.97
MONTHS_PER_YEAR = 12
TARGET_ANNUAL_VOL = 0.10
FIRST_MOMENTUM_SIGNAL = pd.Period("1992-01", "M")
EXPECTED_EVAL_LENGTH = 360


# ---------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------
def _ensure_period_index(df: pd.DataFrame) -> pd.DataFrame:
    if not isinstance(df.index, pd.PeriodIndex):
        df.index = pd.DatetimeIndex(df.index).to_period("M")
    return df


def load_inputs():
    eval_df = _ensure_period_index(pd.read_parquet(EVAL_PATH))
    holdout_df = _ensure_period_index(pd.read_parquet(HOLDOUT_PATH))

    # rename excess_X → X
    eval_df = eval_df.rename(columns=lambda c: c.replace("excess_", ""))
    holdout_df = holdout_df.rename(columns=lambda c: c.replace("excess_", ""))

    return eval_df[CURRENCIES], holdout_df[CURRENCIES]


# ---------------------------------------------------------------------
# (a) EWMA covariance
# ---------------------------------------------------------------------
def initialize_covariance(holdout: pd.DataFrame) -> np.ndarray:
    """
    Σ_0 = sample covariance over holdout window (1991–1994)
    """
    return holdout.cov().values


def ewma_covariances(eval_returns: pd.DataFrame, sigma0: np.ndarray) -> dict:
    """
    Compute EWMA covariance matrices for each evaluation return month.

    The matrix stored at month t uses returns observed strictly before t. After
    storing it, we update the recursion with X_t so it is available next month.
    """
    sigmas = {}
    Sigma_t = sigma0.copy()

    for date, row in eval_returns.iterrows():
        sigmas[date] = Sigma_t.copy()

        x_t = row.values.reshape(-1, 1)
        Sigma_t = (1 - LAMBDA) * (x_t @ x_t.T) + LAMBDA * Sigma_t

    return sigmas


# ---------------------------------------------------------------------
# (b) Expanding mean forecast
# ---------------------------------------------------------------------
def expanding_mean_forecast(
    eval_returns: pd.DataFrame, holdout_returns: pd.DataFrame
) -> pd.DataFrame:
    """
    μ_t = average of all returns observed strictly before return month t
    """
    full = pd.concat([holdout_returns, eval_returns])

    mu_list = []
    dates = eval_returns.index

    for t in dates:
        available = full.loc[full.index < t]
        mu_t = available.mean()
        mu_list.append(mu_t)

    mu_df = pd.DataFrame(mu_list, index=dates)

    return mu_df


# ---------------------------------------------------------------------
# (c) Signals: carry (Δr) and momentum (s_{t-12,t})
# ---------------------------------------------------------------------
def construct_signals(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build:
    - carry signal Δr_t
    - momentum signal s_{t-12,t}
    """

    signals_carry = pd.DataFrame(index=raw.index)
    signals_mom = pd.DataFrame(index=raw.index)

    for ccy in CURRENCIES:
        # carry: interest rate differential
        signals_carry[ccy] = raw[f"rate_{ccy}"] - raw["rate_USD"]

        # momentum: 12-month return
        signals_mom[ccy] = raw[f"spot_{ccy}"] / raw[f"spot_{ccy}"].shift(12) - 1

    signals_mom.loc[signals_mom.index < FIRST_MOMENTUM_SIGNAL] = np.nan

    return signals_carry, signals_mom


# ---------------------------------------------------------------------
# Fama-MacBeth mean forecast
# ---------------------------------------------------------------------
def estimate_fama_macbeth_coefficients(
    full_returns: pd.DataFrame,
    signals_carry: pd.DataFrame,
    signals_mom: pd.DataFrame,
) -> pd.DataFrame:
    """
    Estimate X_t on signals observed at t-1 for every available return month.

    Coefficients are indexed by the return month when they become observable.
    Months without an assignment-valid 12-month momentum signal are skipped.
    The regression follows equation (6), without an intercept.
    """
    estimates = []

    for return_month, returns_t in full_returns.iterrows():
        signal_month = return_month - 1
        if (
            signal_month not in signals_carry.index
            or signal_month not in signals_mom.index
        ):
            continue
        if signal_month < FIRST_MOMENTUM_SIGNAL:
            continue

        df = pd.DataFrame(
            {
                "ret": returns_t,
                "carry": signals_carry.loc[signal_month],
                "mom": signals_mom.loc[signal_month],
            }
        ).dropna()
        df = df.astype(float)

        if len(df) < 2:
            continue

        model = sm.OLS(df["ret"], df[["carry", "mom"]]).fit()
        estimates.append(
            {
                "date": return_month,
                "signal_month": signal_month,
                "gamma": model.params["carry"],
                "phi": model.params["mom"],
            }
        )

    return pd.DataFrame(estimates).set_index("date").sort_index()


def fama_macbeth_forecast(
    eval_returns: pd.DataFrame,
    holdout_returns: pd.DataFrame,
    signals_carry: pd.DataFrame,
    signals_mom: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """
    Compute Fama-MacBeth mean forecast μ_t^{FM}.

    For return month t, the expanding coefficient averages use only
    coefficient estimates with dates strictly before t.
    """

    full_returns = pd.concat([holdout_returns, eval_returns])
    coefficient_estimates = estimate_fama_macbeth_coefficients(
        full_returns, signals_carry, signals_mom
    )

    dates = eval_returns.index
    gamma_bar = pd.Series(index=dates, dtype=float)
    phi_bar = pd.Series(index=dates, dtype=float)
    mu_fm = pd.DataFrame(index=dates, columns=CURRENCIES, dtype=float)

    for t in dates:
        available = coefficient_estimates.loc[coefficient_estimates.index < t]
        gamma_bar.loc[t] = available["gamma"].mean()
        phi_bar.loc[t] = available["phi"].mean()

        signal_month = t - 1
        mu_fm.loc[t] = (
            gamma_bar.loc[t] * signals_carry.loc[signal_month]
            + phi_bar.loc[t] * signals_mom.loc[signal_month]
        )

    mu_fm = mu_fm.apply(pd.to_numeric, errors="coerce")

    return mu_fm, gamma_bar, phi_bar, coefficient_estimates


# ---------------------------------------------------------------------
# (d) Fama-MacBeth coefficients.
# ---------------------------------------------------------------------
def fama_macbeth_summary(
    coefficient_estimates: pd.DataFrame,
    start_date: pd.Period,
    end_date: pd.Period,
    lags=5,
):
    coefficients = coefficient_estimates.loc[
        (coefficient_estimates.index >= start_date)
        & (coefficient_estimates.index <= end_date)
    ]

    gamma_series = coefficients["gamma"]
    phi_series = coefficients["phi"]
    gamma = gamma_series.dropna().values
    phi = phi_series.dropna().values

    X_const = np.ones((len(gamma), 1))
    gamma_fit = sm.OLS(gamma, X_const).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

    X_const = np.ones((len(phi), 1))
    phi_fit = sm.OLS(phi, X_const).fit(cov_type="HAC", cov_kwds={"maxlags": lags})

    summary = pd.DataFrame(
        {
            "coef": [gamma.mean(), phi.mean()],
            "t-stat (classical)": [
                gamma.mean() / (gamma.std(ddof=1) / np.sqrt(len(gamma))),
                phi.mean() / (phi.std(ddof=1) / np.sqrt(len(phi))),
            ],
            "t-stat (HAC)": [gamma_fit.tvalues[0], phi_fit.tvalues[0]],
        },
        index=["Carry (gamma)", "Momentum (phi)"],
    )

    return summary


# ---------------------------------------------------------------------
# (e) CMVE portfolio (Expanding mean + EWMA covariance)
# ---------------------------------------------------------------------
def compute_cmve_expanding(eval_returns, mu, sigmas, name: str):
    """
    Compute CMVE portfolio with:
    - μ_t from expanding mean
    - Σ_t from EWMA

    Target: 10% annualized conditional volatility
    """

    weights = {}
    returns = []

    for t in eval_returns.index:

        Sigma_t = np.asarray(sigmas[t], dtype=float)
        mu_t = np.asarray(mu.loc[t].values, dtype=float)

        # --- inverse covariance ---
        try:
            inv_Sigma = np.linalg.inv(Sigma_t)
        except np.linalg.LinAlgError:
            inv_Sigma = np.linalg.pinv(Sigma_t)

        # --- raw weights ---
        w_raw = inv_Sigma @ mu_t

        # --- compute monthly conditional volatility ---
        vol = np.sqrt(w_raw @ Sigma_t @ w_raw)

        if np.isclose(vol, 0.0) or np.isnan(vol):
            w = np.zeros_like(w_raw)
        else:
            k_t = TARGET_ANNUAL_VOL / (np.sqrt(MONTHS_PER_YEAR) * vol)
            w = k_t * w_raw

        weights[t] = w

        # --- realized return during month t ---
        r_t = eval_returns.loc[t].to_numpy(dtype=float)
        ret = w @ r_t
        returns.append(ret)

    weights = pd.DataFrame(weights).T
    weights.columns = CURRENCIES

    returns_series = pd.Series(returns, index=eval_returns.index, name=name)

    return weights, returns_series


# ---------------------------------------------------------------------
# (f) Performance evaluation
# ---------------------------------------------------------------------
def performance_table_oos(returns: pd.DataFrame):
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


# ---------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------
def plot_fm_coefficients(
    coefficient_estimates: pd.DataFrame,
    gamma_bar: pd.Series,
    phi_bar: pd.Series,
) -> None:
    """
    Plot 6 (Section 8(d)): per-period FM coefficients with their expanding
    averages overlaid. Two panels, gamma (carry) on top and phi (momentum)
    on bottom, sharing the time axis.

    The carry panel shows the per-month gamma_hat oscillating around a
    positive average — that is the signal CCV-FM trades on. The momentum
    panel oscillates symmetrically around zero, which is why momentum
    contributes little to the FM forecast.
    """
    coef_idx = coefficient_estimates.index
    if isinstance(coef_idx, pd.PeriodIndex):
        coef_dates = coef_idx.to_timestamp()
    else:
        coef_dates = pd.PeriodIndex(coef_idx, freq="M").to_timestamp()

    bar_idx = gamma_bar.index
    if isinstance(bar_idx, pd.PeriodIndex):
        bar_dates = bar_idx.to_timestamp()
    else:
        bar_dates = pd.PeriodIndex(bar_idx, freq="M").to_timestamp()

    fig, axes = plt.subplots(2, 1, figsize=FULL_WIDTH_TALL, sharex=True, sharey=True)

    panels = [
        (
            axes[0],
            coefficient_estimates["gamma"],
            gamma_bar,
            r"Carry slope $\hat\gamma_t$ vs expanding average $\bar\gamma_t$",
            "#1f77b4",
        ),
        (
            axes[1],
            coefficient_estimates["phi"],
            phi_bar,
            r"Momentum slope $\hat\phi_t$ vs expanding average $\bar\phi_t$",
            "#2ca02c",
        ),
    ]

    for ax, per_period, expanding, title, color in panels:
        ax.axhline(0.0, color="black", linewidth=0.6, alpha=0.6)
        ax.plot(
            coef_dates,
            per_period.values,
            color=color,
            alpha=0.45,
            linewidth=0.9,
            label="Per-period estimate",
        )
        ax.plot(
            bar_dates,
            expanding.values,
            color="black",
            linewidth=1.6,
            label="Expanding average",
        )
        ax.set_title(title)
        ax.set_ylabel("Slope coefficient")
        ax.xaxis.set_major_locator(mdates.YearLocator(5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.legend(loc="best", frameon=False)

    axes[1].set_xlabel("Year")
    fig.tight_layout()
    save_pdf(fig, FM_COEFFICIENTS_FIG_PATH)


# ---------------------------------------------------------------------
# (g) Realized vol vs target
# ---------------------------------------------------------------------
def plot_realized_vol(
    returns_exp: pd.Series,
    returns_fm: pd.Series,
    target_vol: float = TARGET_ANNUAL_VOL,
) -> tuple[pd.Series, pd.Series]:
    """
    Single-panel figure: 3-month rolling realized annualized volatility for
    CCV-Exp and CCV-FM against the 10% target line.
    """
    rv_exp = returns_exp.rolling(3).std() * np.sqrt(MONTHS_PER_YEAR)
    rv_fm = returns_fm.rolling(3).std() * np.sqrt(MONTHS_PER_YEAR)
    dates_exp = rv_exp.index.to_timestamp()
    dates_fm = rv_fm.index.to_timestamp()

    fig, ax = plt.subplots(figsize=FULL_WIDTH)
    ax.plot(
        dates_exp,
        rv_exp.values,
        color=PORTFOLIO_COLORS["CCV-Exp"],
        linewidth=1.4,
        label="CCV-Exp",
    )
    ax.plot(
        dates_fm,
        rv_fm.values,
        color=PORTFOLIO_COLORS["CCV-FM"],
        linewidth=1.4,
        label="CCV-FM",
    )
    ax.axhline(
        target_vol,
        color="black",
        linestyle="--",
        linewidth=0.8,
        label=f"Target ({target_vol:.0%})",
    )
    add_stress_bands(ax, annotate=True)
    ax.set_ylabel("Annualized volatility")
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlabel("Year")
    ax.legend()
    fig.tight_layout()
    save_pdf(fig, FORECAST_VOL_FIG_PATH)

    return rv_exp, rv_fm


# ---------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------
def _validate_row_counts(
    returns_exp: pd.Series,
    returns_fm: pd.Series,
    coefficient_estimates: pd.DataFrame,
    eval_returns: pd.DataFrame,
) -> None:
    """
    Verify the OOS pipeline produced the expected number of observations.

    - CCV-Exp / CCV-FM should each have one valid return per evaluation month.
    - Coefficient estimates should span every month from `FIRST_MOMENTUM_SIGNAL + 1`
      (the first return month with a valid lagged momentum signal) through the
      last evaluation return month, inclusive.
    """
    n_eval = len(eval_returns)
    n_exp = int(returns_exp.notna().sum())
    n_fm = int(returns_fm.notna().sum())

    if n_exp != n_eval:
        raise ValueError(f"CCV-Exp: expected {n_eval} valid returns, got {n_exp}")
    if n_fm != n_eval:
        raise ValueError(f"CCV-FM: expected {n_eval} valid returns, got {n_fm}")

    first_return = FIRST_MOMENTUM_SIGNAL + 1
    last_return = eval_returns.index[-1]
    expected_n_coef = (last_return - first_return).n + 1
    n_coef = len(coefficient_estimates)

    if n_coef != expected_n_coef:
        raise ValueError(
            f"FM coefficients: expected {expected_n_coef} estimates "
            f"({first_return} → {last_return} inclusive), got {n_coef}"
        )

    print(
        f"[OOS sanity] CCV-Exp={n_exp}, CCV-FM={n_fm}, "
        f"FM coefficients={n_coef} (expected {expected_n_coef}) — OK"
    )


# ---------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------
def run():
    setup_style()
    eval_returns, holdout_returns = load_inputs()

    # ------------------------------
    # (a) EWMA covariance
    # ------------------------------
    sigma0 = initialize_covariance(holdout_returns)
    sigmas = ewma_covariances(eval_returns, sigma0)

    sigma_records = []
    for date, sigma in sigmas.items():
        sigma_records.append(pd.Series(sigma.flatten(), name=date))

    sigma_df = pd.DataFrame(sigma_records)

    # ------------------------------
    # (b) Expanding mean forecast
    # ------------------------------
    mu_df = expanding_mean_forecast(eval_returns, holdout_returns)

    # ------------------------------
    # (c), (d) Fama-MacBeth forecast
    # ------------------------------
    raw = _ensure_period_index(pd.read_parquet(DATA_DIR / "raw_data.parquet"))

    signals_carry, signals_mom = construct_signals(raw)

    mu_fm, gamma_bar, phi_bar, coefficient_estimates = fama_macbeth_forecast(
        eval_returns, holdout_returns, signals_carry, signals_mom
    )

    # ------------------------------
    # (d) Fama-MacBeth coefficients
    # ------------------------------
    summary = fama_macbeth_summary(
        coefficient_estimates, eval_returns.index[0], eval_returns.index[-1]
    )

    # ------------------------------
    # (e-i) CMVE portfolio
    # ------------------------------
    weights_exp, returns_exp = compute_cmve_expanding(
        eval_returns, mu_df, sigmas, "CCV-Exp"
    )

    # ------------------------------
    # (e-ii) CMVE portfolio (Fama-MacBeth)
    # ------------------------------
    weights_fm, returns_fm = compute_cmve_expanding(
        eval_returns, mu_fm, sigmas, "CCV-FM"
    )

    # ------------------------------
    # Sanity checks on row counts
    # ------------------------------
    _validate_row_counts(returns_exp, returns_fm, coefficient_estimates, eval_returns)

    # ------------------------------
    # (f) Performance evaluation
    # ------------------------------
    oos_returns = pd.concat([returns_exp, returns_fm], axis=1)
    oos_returns.columns = ["CCV-Exp", "CCV-FM"]
    oos_perf = performance_table_oos(oos_returns)

    # ------------------------------
    # Save outputs
    # ------------------------------
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    sigma_df.to_parquet(SIGMA_PATH)
    mu_df.to_parquet(MU_PATH)
    mu_fm.to_parquet(DATA_DIR / "fm_means.parquet")
    coefficient_estimates.to_csv(FM_COEFFICIENT_ESTIMATES_PATH)
    pd.DataFrame({"gamma_bar": gamma_bar, "phi_bar": phi_bar}).to_csv(
        FM_COEFFICIENT_AVERAGES_PATH
    )
    summary.to_csv(DATA_DIR / "fm_coefficients.csv")
    weights_exp.to_parquet(DATA_DIR / "cmve_weights_exp.parquet")
    returns_exp.to_frame().to_parquet(DATA_DIR / "cmve_returns_exp.parquet")
    weights_fm.to_parquet(DATA_DIR / "cmve_weights_fm.parquet")
    returns_fm.to_frame().to_parquet(DATA_DIR / "cmve_returns_fm.parquet")
    oos_perf.to_csv(DATA_DIR / "oos_performance.csv")

    plot_fm_coefficients(coefficient_estimates, gamma_bar, phi_bar)
    plot_realized_vol(returns_exp, returns_fm)

    return {
        "oos_perf": oos_perf,
        "fm_summary": summary,
        "returns_exp": returns_exp,
        "returns_fm": returns_fm,
    }


def main():
    results = run()
    fm_summary = results["fm_summary"]
    print("Fama-MacBeth OOS coefficients:")
    print(fm_summary.round(3).to_string())
    print()
    print("Out-of-sample performance (Table 4):")
    print(results["oos_perf"].round(3).to_string())


if __name__ == "__main__":
    main()
