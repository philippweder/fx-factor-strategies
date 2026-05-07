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
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

# ---------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------
DATA_DIR = Path(__file__).parent / "data"

EVAL_PATH = DATA_DIR / "excess_returns_eval.parquet"
HOLDOUT_PATH = DATA_DIR / "excess_returns_holdout.parquet"

SIGMA_PATH = DATA_DIR / "ewma_covariances.parquet"
MU_PATH = DATA_DIR / "expanding_means.parquet"

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]
LAMBDA = 0.97
MONTHS_PER_YEAR = 12
TARGET_ANNUAL_VOL = 0.10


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
    Compute EWMA covariance matrices Σ_t
    """
    sigmas = {}
    Sigma_t = sigma0.copy()

    for date, row in eval_returns.iterrows():
        x_t = row.values.reshape(
            -1, 1
        )  # NOTE: The first date here is Jan 1995. Is this correct?

        Sigma_t = (1 - LAMBDA) * (x_t @ x_t.T) + LAMBDA * Sigma_t
        sigmas[date] = Sigma_t.copy()

    return sigmas


# ---------------------------------------------------------------------
# (b) Expanding mean forecast
# ---------------------------------------------------------------------
def expanding_mean_forecast(
    eval_returns: pd.DataFrame, holdout_returns: pd.DataFrame
) -> pd.DataFrame:
    """
    μ_t = average of all returns observed up to time t
    """
    full = pd.concat([holdout_returns, eval_returns])

    mu_list = []
    dates = eval_returns.index

    for t in dates:
        available = full.loc[:t]  # NOTE: This includes the observation at time t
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

    return signals_carry, signals_mom


# ---------------------------------------------------------------------
# Fama-MacBeth mean forecast
# ---------------------------------------------------------------------
def fama_macbeth_forecast(
    eval_returns: pd.DataFrame,
    holdout_returns: pd.DataFrame,
    signals_carry: pd.DataFrame,
    signals_mom: pd.DataFrame,
) -> pd.DataFrame:
    """
    Compute Fama-MacBeth mean forecast μ_t^{FM}
    """

    # full sample for estimation (holdout + eval)
    full_returns = pd.concat([holdout_returns, eval_returns])
    full_carry = signals_carry.loc[full_returns.index]
    full_mom = signals_mom.loc[full_returns.index]

    gamma_list = []
    phi_list = []

    gamma_bar = []
    phi_bar = []

    dates = eval_returns.index

    for t in dates:

        # -----------------------------
        # Cross-sectional regression
        # -----------------------------
        X_tp1 = full_returns.shift(-1).loc[t]  # returns at t+1

        carry_t = full_carry.loc[t]
        mom_t = full_mom.loc[t]

        df = pd.DataFrame({"ret": X_tp1, "carry": carry_t, "mom": mom_t}).dropna()
        df = df.astype(float)

        if len(df) < 3:  # NOTE: Why < 3?
            gamma_list.append(np.nan)
            phi_list.append(np.nan)
        else:
            y = df["ret"]
            X = df[["carry", "mom"]]
            X = sm.add_constant(X)  # FIXME: In equation (6), there is no intercept!

            model = sm.OLS(y, X).fit()

            gamma_t = model.params["carry"]
            phi_t = model.params["mom"]

            gamma_list.append(gamma_t)
            phi_list.append(phi_t)

        gamma_bar.append(np.nanmean(gamma_list))
        phi_bar.append(np.nanmean(phi_list))

    gamma_bar = pd.Series(gamma_bar, index=dates)
    gamma_list = pd.Series(gamma_list, index=dates)
    phi_bar = pd.Series(phi_bar, index=dates)
    phi_list = pd.Series(phi_list, index=dates)

    # -----------------------------
    # Forecast μ_t
    # -----------------------------
    mu_fm = pd.DataFrame(index=dates, columns=CURRENCIES, dtype=float)

    for t in dates:
        mu_fm.loc[t] = (
            gamma_bar.loc[t] * signals_carry.loc[t]
            + phi_bar.loc[t] * signals_mom.loc[t]
        )

    mu_fm = mu_fm.apply(pd.to_numeric, errors="coerce")

    return mu_fm, gamma_bar, gamma_list, phi_bar, phi_list


# ---------------------------------------------------------------------
# (d) Fama-MacBeth coefficients.
# ---------------------------------------------------------------------
def fama_macbeth_summary(gamma_bar, phi_bar):
    """
    Compute time-series averages and t-stats
    """

    gamma_series = gamma_bar.dropna()
    phi_series = phi_bar.dropna()

    T = len(gamma_series)

    gamma_mean = gamma_series.mean()
    gamma_std = gamma_series.std(ddof=1)
    gamma_t = gamma_mean / (gamma_std / np.sqrt(T))

    phi_mean = phi_series.mean()
    phi_std = phi_series.std(ddof=1)
    phi_t = phi_mean / (phi_std / np.sqrt(T))

    summary = pd.DataFrame(
        {"coef": [gamma_mean, phi_mean], "t-stat": [gamma_t, phi_t]},
        index=["Carry (gamma)", "Momentum (phi)"],
    )

    return summary


# ---------------------------------------------------------------------
# (e) CMVE portfolio (Expanding mean + EWMA covariance)
# ---------------------------------------------------------------------
def compute_cmve_expanding(eval_returns, mu, sigmas):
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

        if vol == 0 or np.isnan(
            vol
        ):  # NOTE: vol == 0 will never happen. I think np.isclose(vol, 0.0) would be more robust.
            w = np.zeros_like(w_raw)
        else:
            k_t = TARGET_ANNUAL_VOL / (np.sqrt(MONTHS_PER_YEAR) * vol)
            w = k_t * w_raw

        weights[t] = w

        # --- realized return (next month) ---
        if t in eval_returns.index:  # NOTE: Why this check? Isn't it redundant?
            r_t = eval_returns.shift(-1).loc[t].to_numpy(dtype=float)
            ret = w @ r_t
            returns.append(ret)

    weights = pd.DataFrame(weights).T
    weights.columns = CURRENCIES

    returns_series = pd.Series(returns, index=eval_returns.index, name="CCV-Exp")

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
# Main pipeline
# ---------------------------------------------------------------------
def run():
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

    mu_fm, gamma_bar, gamma_list, phi_bar, phi_list = fama_macbeth_forecast(
        eval_returns, holdout_returns, signals_carry, signals_mom
    )

    # ------------------------------
    # (d) Fama-MacBeth coefficients
    # ------------------------------
    # NOTE: Do we really have to compute the time-series averages of gamma_bar and phi_bar or rather
    # the one of the underlying estimated coefficients? In the latter case, we would have to return the
    # gamma_list and phi_list.
    # summary = fama_macbeth_summary(gamma_bar, phi_bar)
    summary = fama_macbeth_summary(gamma_list, phi_list)

    # ------------------------------
    # (e-i) CMVE portfolio
    # ------------------------------
    weights_exp, returns_exp = compute_cmve_expanding(eval_returns, mu_df, sigmas)

    # ------------------------------
    # (e-ii) CMVE portfolio (Fama-MacBeth)
    # ------------------------------
    weights_fm, returns_fm = compute_cmve_expanding(eval_returns, mu_fm, sigmas)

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
    summary.to_csv(DATA_DIR / "fm_coefficients.csv")
    weights_exp.to_parquet(DATA_DIR / "cmve_weights_exp.parquet")
    returns_exp.to_frame().to_parquet(DATA_DIR / "cmve_returns_exp.parquet")
    weights_fm.to_parquet(DATA_DIR / "cmve_weights_fm.parquet")
    returns_fm.to_frame().to_parquet(DATA_DIR / "cmve_returns_fm.parquet")
    oos_perf.to_csv(DATA_DIR / "oos_performance.csv")

    return {
        "oos_perf": oos_perf,
        "fm_summary": summary,
        "returns_exp": returns_exp,
        "returns_fm": returns_fm,
    }


def main():
    results = run()
    fm_summary = results["fm_summary"].rename(
        index={
            "Carry (gamma)": "gamma_bar",
            "Momentum (phi)": "phi_bar",
        }
    )
    print("Fama-MacBeth OOS coefficients:")
    print(fm_summary.round(3).to_string())
    print()
    print("Out-of-sample performance (Table 4):")
    print(results["oos_perf"].round(3).to_string())


if __name__ == "__main__":
    main()
