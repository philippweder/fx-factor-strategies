"""
make_synthetic_data.py
----------------------
Writes SIMULATED input panels into data/ so the pipeline runs without WRDS.

The real spot and forward rates come from WRDS, which is licensed and cannot be
redistributed. This generator produces files with the same schema, index and
row counts as the real ones, so `python main.py --synthetic` exercises every
code path end to end.

The numbers are drawn from a statistical model. They are not real market data
and they do not reproduce the results reported in the README.

Outputs (all in data/):
  raw_data.parquet               - spot, forward and interest-rate panel, 409 rows
  excess_returns_eval.parquet    - evaluation sample,  1995-01 to 2024-12, 360 rows
  excess_returns_holdout.parquet - holdout sample,     1991-01 to 1994-12,  48 rows
  SYNTHETIC.txt                  - provenance banner

Design notes
------------
The model is deliberately simple but not degenerate, so that the strategies
have something to find:

  * Interest rates follow a persistent AR(1) around currency-specific means,
    which gives a forward discount that survives long enough for carry
    signals to be meaningful rather than noise.
  * Log spot rates mean-revert slowly around a long-run level, which keeps the
    levels from drifting off over 34 years without flattening monthly
    volatility.
  * Spot innovations share a common "dollar" factor, so the currencies are
    mildly correlated and the principal-component diagnostics are informative.
  * Occasional carry unwinds hit every currency at once, in proportion to its
    yield rank, so high-yield currencies fall while funding currencies rally.
    This is what gives the carry portfolios negative skewness.
  * Forwards are set by covered interest parity plus a small basis, so the
    forward discount correlates strongly but not perfectly with the
    interest-rate differential.

Usage:
  python scripts/make_synthetic_data.py            # seed 0
  python scripts/make_synthetic_data.py --seed 7
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# This script lives outside the package, so put the project root on the path to
# reuse the same data directory (and the same FX_FACTORS_DATA_DIR override).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fx_factors.paths import DATA_DIR  # noqa: E402

RAW_OUTPUT_PATH = DATA_DIR / "raw_data.parquet"
EVAL_OUTPUT_PATH = DATA_DIR / "excess_returns_eval.parquet"
HOLDOUT_OUTPUT_PATH = DATA_DIR / "excess_returns_holdout.parquet"
BANNER_PATH = DATA_DIR / "SYNTHETIC.txt"

START_PERIOD = "1990-12"
END_PERIOD = "2024-12"
SPLIT_PERIOD = "1995-01"

EXPECTED_RAW_ROWS = 409
EXPECTED_EVAL_ROWS = 360
EXPECTED_HOLDOUT_ROWS = 48

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]
MONTHS_PER_YEAR = 12

# Long-run spot levels (USD per unit of foreign currency) that the simulated
# paths revert to. Set near the historical average of each pair so the panel is
# recognizable as an FX panel. The simulated levels are not calibrated to
# history and can wander outside the range each pair actually traded in.
SPOT_ANCHORS: dict[str, float] = {
    "AUD": 0.75,
    "CAD": 0.80,
    "EUR": 1.19,
    "GBP": 1.55,
    "JPY": 0.0091,
    "NZD": 0.65,
}

# Long-run monthly interest rates (decimals), USD first. High-yield currencies
# (AUD, NZD) sit above USD, JPY sits far below, which is what drives carry.
RATE_ANCHORS: dict[str, float] = {
    "USD": 0.00225,
    "AUD": 0.00360,
    "CAD": 0.00255,
    "EUR": 0.00205,
    "GBP": 0.00300,
    "JPY": 0.00055,
    "NZD": 0.00400,
}

RATE_PERSISTENCE = 0.98  # AR(1) coefficient on the rate level
RATE_SHOCK_SD = 0.00035  # monthly innovation in the rate level

SPOT_REVERSION = 0.020  # pull of log spot back to its anchor, per month
TARGET_ANNUAL_VOL = 0.10  # annualized spot volatility target
COMMON_FACTOR_LOADING = 0.55  # share of spot innovation from the dollar factor

JUMP_PROBABILITY = 0.070  # monthly chance of a carry unwind
JUMP_SCALE = 0.032  # mean size of the unwind for the highest-yield currency

CIP_BASIS_SD = 0.00075  # deviation from covered interest parity in the forward


def _monthly_index(start: str, end: str) -> pd.PeriodIndex:
    """Monthly PeriodIndex covering the full sample."""
    return pd.period_range(start=start, end=end, freq="M")


def _simulate_rates(rng: np.random.Generator, index: pd.PeriodIndex) -> pd.DataFrame:
    """Persistent AR(1) short rates around currency-specific means, floored near zero."""
    names = ["USD"] + CURRENCIES
    rates = pd.DataFrame(index=index, columns=names, dtype=float)

    for name in names:
        anchor = RATE_ANCHORS[name]
        level = anchor
        path = np.empty(len(index))
        shocks = rng.normal(0.0, RATE_SHOCK_SD, size=len(index))
        for t in range(len(index)):
            level = anchor + RATE_PERSISTENCE * (level - anchor) + shocks[t]
            path[t] = level
        # Keep rates economically sensible: small negatives are allowed (EUR and
        # JPY went negative in the real sample) but large ones are not.
        rates[name] = np.clip(path, -0.0005, 0.012)

    return rates


def _carry_exposure(rates: pd.DataFrame) -> pd.DataFrame:
    """Signed exposure to a carry unwind, from the cross-sectional yield rank.

    Ranks the currencies each month by their interest-rate differential against
    the USD and centers the rank on zero, so the highest-yielding currency gets
    +1 and the lowest gets -1. In an unwind the high-yield currencies fall and
    the funding currencies appreciate, which is what makes carry portfolios
    negatively skewed rather than merely volatile.
    """
    diffs = pd.DataFrame(
        {ccy: rates[ccy] - rates["USD"] for ccy in CURRENCIES},
        index=rates.index,
    )
    ranks = diffs.rank(axis=1, method="first", ascending=True)
    centered = ranks - (len(CURRENCIES) + 1) / 2
    return centered / centered.abs().to_numpy().max()


def _simulate_spot(
    rng: np.random.Generator, index: pd.PeriodIndex, rates: pd.DataFrame
) -> pd.DataFrame:
    """Slowly mean-reverting log spot rates with a common factor and carry crashes."""
    n_months = len(index)
    monthly_vol = TARGET_ANNUAL_VOL / np.sqrt(MONTHS_PER_YEAR)

    idiosyncratic_share = np.sqrt(max(0.0, 1.0 - COMMON_FACTOR_LOADING**2))
    common = rng.normal(0.0, 1.0, size=n_months)
    idiosyncratic = rng.normal(0.0, 1.0, size=(n_months, len(CURRENCIES)))

    # A carry unwind is one event that hits every currency at once, scaled by
    # its yield rank. Independent per-currency jumps would cancel out in a
    # six-currency long/short portfolio and leave the skewness at zero.
    exposure = _carry_exposure(rates).to_numpy()
    unwind_months = (rng.random(size=n_months) < JUMP_PROBABILITY).astype(float)
    unwind_sizes = rng.exponential(scale=JUMP_SCALE, size=n_months)
    jumps = -(unwind_sizes * unwind_months)[:, None] * exposure

    log_spot = np.empty((n_months, len(CURRENCIES)))
    anchors = np.array([np.log(SPOT_ANCHORS[ccy]) for ccy in CURRENCIES])
    level = anchors.copy()

    for t in range(n_months):
        shock = monthly_vol * (
            COMMON_FACTOR_LOADING * common[t] + idiosyncratic_share * idiosyncratic[t]
        )
        level = level + SPOT_REVERSION * (anchors - level) + shock + jumps[t]
        log_spot[t] = level

    return pd.DataFrame(np.exp(log_spot), index=index, columns=CURRENCIES)


def _forward_from_cip(
    rng: np.random.Generator, spot: pd.DataFrame, rates: pd.DataFrame
) -> pd.DataFrame:
    """One-month forwards from covered interest parity plus a small basis.

    Spot is quoted USD per unit of foreign currency, so covered interest parity
    gives F/S = (1 + r_USD) / (1 + r_foreign). The basis keeps the forward
    discount from being a deterministic function of the rate differential.
    """
    basis = rng.normal(0.0, CIP_BASIS_SD, size=spot.shape)
    ratio = pd.DataFrame(
        {
            ccy: (1.0 + rates["USD"]) / (1.0 + rates[ccy])
            for ccy in CURRENCIES
        },
        index=spot.index,
    )
    return spot * (ratio + basis)


def build_panel(seed: int) -> pd.DataFrame:
    """Return the simulated spot, forward and interest-rate panel."""
    rng = np.random.default_rng(seed)
    index = _monthly_index(START_PERIOD, END_PERIOD)

    rates = _simulate_rates(rng, index)
    spot = _simulate_spot(rng, index, rates)
    forward = _forward_from_cip(rng, spot, rates)

    panel = pd.concat(
        [
            spot.rename(columns=lambda c: f"spot_{c}"),
            forward.rename(columns=lambda c: f"fwd_{c}"),
            rates.rename(columns=lambda c: f"rate_{c}"),
        ],
        axis=1,
    )

    # Column order matches the real file: spots, forwards, then rates with USD first.
    ordered = (
        [f"spot_{c}" for c in CURRENCIES]
        + [f"fwd_{c}" for c in CURRENCIES]
        + ["rate_USD"]
        + [f"rate_{c}" for c in CURRENCIES]
    )
    return panel[ordered]


def compute_excess_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """Monthly excess returns, using the same definition as load_data.py.

    X_{t+1}^i = (S_{t+1} / S_t) * (1 + r_t^i) - (1 + r_t^USD)
    """
    excess = pd.DataFrame(index=panel.index)
    for ccy in CURRENCIES:
        excess[f"excess_{ccy}"] = (
            panel[f"spot_{ccy}"]
            / panel[f"spot_{ccy}"].shift(1)
            * (1 + panel[f"rate_{ccy}"].shift(1))
            - (1 + panel["rate_USD"].shift(1))
        )
    return excess.dropna()


def _write_banner(seed: int) -> None:
    """Write the provenance note that sits next to the generated files."""
    BANNER_PATH.write_text(
        "The parquet files in this directory are SIMULATED, not market data.\n"
        f"They were written by scripts/make_synthetic_data.py with seed {seed}.\n"
        "The real panel is built from WRDS and FRED by fx_factors/load_data.py.\n"
        "WRDS data is licensed and cannot be redistributed, so it is absent here.\n"
        "Results computed from these files do not match the README.\n"
    )


def _check_shape(frame: pd.DataFrame, expected_rows: int, label: str) -> None:
    """Fail loudly if the generated file does not match the real schema."""
    if len(frame) != expected_rows:
        raise ValueError(f"{label}: expected {expected_rows} rows, got {len(frame)}")
    if not isinstance(frame.index, pd.PeriodIndex):
        raise TypeError(f"{label}: index must be a PeriodIndex")


def run(seed: int = 0) -> dict[str, pd.DataFrame]:
    """Generate and save the three input files. Returns them for testing."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    panel = build_panel(seed)
    _check_shape(panel, EXPECTED_RAW_ROWS, "raw_data")

    excess = compute_excess_returns(panel)
    split = pd.Period(SPLIT_PERIOD, "M")

    eval_panel = excess[excess.index >= split]
    holdout_panel = excess[excess.index < split]
    _check_shape(eval_panel, EXPECTED_EVAL_ROWS, "excess_returns_eval")
    _check_shape(holdout_panel, EXPECTED_HOLDOUT_ROWS, "excess_returns_holdout")

    panel.to_parquet(RAW_OUTPUT_PATH)
    eval_panel.to_parquet(EVAL_OUTPUT_PATH)
    holdout_panel.to_parquet(HOLDOUT_OUTPUT_PATH)
    _write_banner(seed)

    return {
        "raw": panel,
        "eval": eval_panel,
        "holdout": holdout_panel,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate simulated FX input panels in data/."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0). The output is exactly reproducible.",
    )
    args = parser.parse_args()

    frames = run(args.seed)

    ann_vol = frames["eval"].std() * np.sqrt(MONTHS_PER_YEAR) * 100
    print(f"Wrote simulated data to {DATA_DIR} (seed {args.seed}):")
    print(f"  raw_data.parquet               {len(frames['raw'])} rows")
    print(f"  excess_returns_eval.parquet    {len(frames['eval'])} rows")
    print(f"  excess_returns_holdout.parquet {len(frames['holdout'])} rows")
    print("Annualized volatility of simulated excess returns (%):")
    print(ann_vol.round(2).to_string())
    print("These are simulated inputs. They do not reproduce the reported results.")


if __name__ == "__main__":
    main()
