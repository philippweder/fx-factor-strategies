"""
load_data.py
------------
Downloads, cleans, and saves FX rates, interest rates, and excess returns.

Outputs (all in data/):
  raw_data.parquet               – spot, forward, and interest-rate panel
  excess_returns_eval.parquet    – evaluation sample  (Jan 1995 – Dec 2024, 360 obs)
  excess_returns_holdout.parquet – holdout sample     (Jan 1991 – Dec 1994,  48 obs)

Data sources:
  1. WRDS / Datastream  – tr_ds_equities.ds2fxrate  (spot & 1-month forward)
  2. FRED               – OECD short-term interest rates (IRSTCI01...)

Required environment variables (via .env):
  WRDS_USERNAME   – WRDS login  (or ~/.pgpass)
  WRDS_PASSWORD   – WRDS password (optional if .pgpass exists)
  FRED_API_KEY    – FRED API key

Usage:
  python load_data.py           # use cached raw_data.parquet if available
  python load_data.py --reload  # force re-download from WRDS & FRED
"""

from __future__ import annotations

import argparse
import getpass
import os
import time
import warnings
from pathlib import Path

import pandas as pd
import wrds
from dotenv import load_dotenv
from fredapi import Fred

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

load_dotenv()

PERCENT_TO_DECIMAL = 1 / 100
MONTHS_PER_YEAR = 12

START_DATE = "1990-12-01"
END_DATE = "2024-12-31"

EXPECTED_EVAL_ROWS = 360  # 30 years * 12 months
EXPECTED_HOLDOUT_ROWS = 48  #  4 years * 12 months

DATA_DIR = Path(__file__).parent / "data"
RAW_OUTPUT_PATH = DATA_DIR / "raw_data.parquet"
EVAL_OUTPUT_PATH = DATA_DIR / "excess_returns_eval.parquet"
HOLDOUT_OUTPUT_PATH = DATA_DIR / "excess_returns_holdout.parquet"

WRDS_CODES: dict[int, tuple[str, str]] = {
    2427: ("AUD", "spot"),
    2601: ("AUD", "fwd"),
    2429: ("CAD", "spot"),
    2616: ("CAD", "fwd"),
    2561: ("EUR", "spot"),
    2562: ("EUR", "fwd"),
    2428: ("GBP", "spot"),
    2539: ("GBP", "fwd"),
    2538: ("JPY", "spot"),
    2544: ("JPY", "fwd"),
    2441: ("NZD", "spot"),
    2676: ("NZD", "fwd"),
}

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]

FRED_SERIES: dict[str, str | list[tuple[str, str | None, str | None]]] = {
    "USD": "IRSTCI01USM156N",
    "AUD": "IRSTCI01AUM156N",
    "CAD": "IRSTCI01CAM156N",
    # EUR spliced: DE up to 1998-12, EZ from 1999-01
    "EUR": [
        ("IRSTCI01DEM156N", None, "1998-12-31"),
        ("IRSTCI01EZM156N", "1999-01-01", None),
    ],
    "GBP": "IRSTCI01GBM156N",
    "JPY": "IRSTCI01JPM156N",
    "NZD": "IRSTCI01NZM156N",
}

SPOT_BOUNDS: dict[str, tuple[float, float]] = {
    "AUD": (0.45, 1.10),
    "CAD": (0.60, 1.10),
    "EUR": (0.80, 1.60),
    "GBP": (1.05, 2.10),
    "JPY": (0.005, 0.015),
    "NZD": (0.35, 0.90),
}


# ---------------------------------------------------------------------------
# WRDS / Datastream FX rates
# ---------------------------------------------------------------------------


def _build_invert_codes(db: wrds.Connection, codes: tuple[int, ...]) -> set[int]:
    """Return the subset of WRDS codes stored as foreign/USD (need inversion)."""
    meta = db.raw_sql(
        f"""
        SELECT exrateintcode, tocurrcode
        FROM   tr_ds_equities.ds2fxcode
        WHERE  exrateintcode IN {codes}
        """
    )
    return set(
        int(row.exrateintcode) for row in meta.itertuples() if row.tocurrcode == "USD"
    )


def _load_fx_rates() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (spot_df, fwd_df) with PeriodIndex[M] and currency columns."""
    pgpass = Path.home() / ".pgpass"
    username = os.environ.get("WRDS_USERNAME")
    password = os.environ.get("WRDS_PASSWORD")

    prompted = False
    if not username:
        username = input("WRDS username: ").strip()
        prompted = True
    if not password and not pgpass.exists():
        password = getpass.getpass("WRDS password: ")
        prompted = True

    conn_kwargs: dict = {"wrds_username": username}
    if password:
        conn_kwargs["wrds_password"] = password
    db = wrds.Connection(**conn_kwargs)

    if prompted:
        try:
            db.create_pgpass_file()
        except Exception:
            pass

    codes_tuple = tuple(WRDS_CODES.keys())
    invert_codes = _build_invert_codes(db, codes_tuple)

    schema = db.describe_table("tr_ds_equities", "ds2fxrate")
    if "midrate" not in schema["name"].values:
        db.close()
        raise ValueError(
            f"'midrate' not in ds2fxrate. Columns: {schema['name'].tolist()}"
        )

    raw: pd.DataFrame = db.raw_sql(
        f"""
        SELECT exrateintcode, exratedate, midrate
        FROM   tr_ds_equities.ds2fxrate
        WHERE  exrateintcode IN {codes_tuple}
          AND  exratedate BETWEEN '{START_DATE}' AND '{END_DATE}'
        """,
        date_cols=["exratedate"],
    )
    db.close()

    # End-of-month: last trading day with a valid quote per code per month
    raw["period"] = raw["exratedate"].dt.to_period("M")
    raw = raw.dropna(subset=["midrate"])
    eom = (
        raw.sort_values("exratedate")
        .drop_duplicates(subset=["exrateintcode", "period"], keep="last")
        .copy()
    )

    # Invert codes stored as foreign/USD -> USD/foreign
    mask = eom["exrateintcode"].isin(invert_codes)
    eom.loc[mask, "midrate"] = 1.0 / eom.loc[mask, "midrate"]

    # Pivot to wide
    eom["currency"] = eom["exrateintcode"].map(lambda c: WRDS_CODES[c][0])
    eom["kind"] = eom["exrateintcode"].map(lambda c: WRDS_CODES[c][1])

    spot_df = eom[eom["kind"] == "spot"].pivot(
        index="period", columns="currency", values="midrate"
    )
    fwd_df = eom[eom["kind"] == "fwd"].pivot(
        index="period", columns="currency", values="midrate"
    )

    for df in (spot_df, fwd_df):
        df.index = pd.PeriodIndex(df.index, freq="M")
        df.columns.name = None

    return spot_df[CURRENCIES], fwd_df[CURRENCIES]


# ---------------------------------------------------------------------------
# FRED interest rates
# ---------------------------------------------------------------------------


def _download_fred_series(
    fred: Fred, series_id: str, start: str | None, end: str | None
) -> pd.Series:
    for attempt in range(1, 4):
        try:
            s = fred.get_series(
                series_id,
                observation_start=start or START_DATE,
                observation_end=end or END_DATE,
            )
            s.index = pd.DatetimeIndex(s.index).to_period("M")
            return s
        except Exception as e:
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def _load_interest_rates() -> pd.DataFrame:
    """Return rates_df with PeriodIndex[M], columns [USD, AUD, ...], monthly decimals."""
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "FRED_API_KEY is not set. Add it to your .env file or environment."
        )

    fred = Fred(api_key=api_key)
    series_dict: dict[str, pd.Series] = {}

    for ccy, spec in FRED_SERIES.items():
        if isinstance(spec, str):
            series_dict[ccy] = _download_fred_series(fred, spec, None, None)
        else:
            parts = [
                _download_fred_series(fred, sid, s_start, s_end)
                for sid, s_start, s_end in spec
            ]
            combined = pd.concat(parts).sort_index()
            combined = combined[~combined.index.duplicated(keep="first")]
            series_dict[ccy] = combined

    rates_df = pd.DataFrame(series_dict)
    rates_df = rates_df.loc[
        (rates_df.index >= pd.Period(START_DATE, "M"))
        & (rates_df.index <= pd.Period(END_DATE, "M"))
    ]

    # annualised % -> monthly decimal
    rates_df = rates_df * PERCENT_TO_DECIMAL / MONTHS_PER_YEAR
    return rates_df


# ---------------------------------------------------------------------------
# Merge, compute excess returns, validate
# ---------------------------------------------------------------------------


def _build_panel(
    spot_df: pd.DataFrame, fwd_df: pd.DataFrame, rates_df: pd.DataFrame
) -> pd.DataFrame:
    """Merge spot, forward, and rate DataFrames on their common PeriodIndex."""
    panel = (
        spot_df.rename(columns=lambda c: f"spot_{c}")
        .join(fwd_df.rename(columns=lambda c: f"fwd_{c}"), how="outer")
        .join(rates_df.rename(columns=lambda c: f"rate_{c}"), how="outer")
        .sort_index()
    )
    return panel


def _compute_excess_returns(panel: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly excess returns: X_{t+1}^i = (S_{t+1}/S_t)*(1+r_t^i) - (1+r_t^USD)."""
    excess = pd.DataFrame(index=panel.index)
    for ccy in CURRENCIES:
        excess[f"excess_{ccy}"] = (
            panel[f"spot_{ccy}"]
            / panel[f"spot_{ccy}"].shift(1)
            * (1 + panel[f"rate_{ccy}"].shift(1))
            - (1 + panel["rate_USD"].shift(1))
        )
    return excess.dropna()


def _validate_panel(panel: pd.DataFrame) -> None:
    """Run sanity checks on the raw panel; emit warnings on failure."""
    spot_cols = [c for c in panel.columns if c.startswith("spot_")]
    if panel[spot_cols].le(0).any(axis=None):
        bad = panel[spot_cols].columns[panel[spot_cols].le(0).any()].tolist()
        warnings.warn(f"Non-positive spot rates in: {bad}", stacklevel=2)

    for ccy, (lo, hi) in SPOT_BOUNDS.items():
        col = f"spot_{ccy}"
        if col not in panel.columns:
            continue
        s = panel[col].dropna()
        if s.min() < lo or s.max() > hi:
            warnings.warn(
                f"{ccy} spot range [{s.min():.4f}, {s.max():.4f}] outside [{lo}, {hi}]",
                stacklevel=2,
            )

    rate_cols = [c for c in panel.columns if c.startswith("rate_")]
    out = panel[rate_cols][(panel[rate_cols] < -0.005) | (panel[rate_cols] > 0.015)]
    if not out.dropna(how="all").empty:
        warnings.warn("Rate values outside [-0.005, 0.015]", stacklevel=2)

    for ccy in CURRENCIES:
        fp = (panel[f"fwd_{ccy}"] - panel[f"spot_{ccy}"]) / panel[f"spot_{ccy}"]
        fp = fp * PERCENT_TO_DECIMAL / MONTHS_PER_YEAR
        dr = (
            (panel[f"rate_{ccy}"] - panel["rate_USD"])
            * PERCENT_TO_DECIMAL
            / MONTHS_PER_YEAR
        )
        if (fp + dr).abs().mean() > 2.0:
            warnings.warn(f"CIP deviation > 2% annualised for {ccy}", stacklevel=2)


def _validate_excess(excess: pd.DataFrame) -> None:
    """Run sanity checks on excess returns; emit warnings on failure."""
    if excess.isna().any(axis=None):
        warnings.warn("NaN values in excess return panel", stacklevel=2)
    ann_vol = excess.std() * (MONTHS_PER_YEAR**0.5)
    bad = ann_vol[(ann_vol < 0.02) | (ann_vol > 0.20)]
    if not bad.empty:
        warnings.warn(
            f"Annualised vol outside [2%, 20%]: {bad.to_dict()}", stacklevel=2
        )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and cache FX + rate data.")
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Force re-download from WRDS and FRED even if cache exists.",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # --- Raw panel -----------------------------------------------------------
    if not args.reload and RAW_OUTPUT_PATH.exists():
        print(f"Loading cached {RAW_OUTPUT_PATH}")
        panel = pd.read_parquet(RAW_OUTPUT_PATH)
        if not isinstance(panel.index, pd.PeriodIndex):
            panel.index = pd.DatetimeIndex(panel.index).to_period("M")
    else:
        print("Downloading from WRDS and FRED ...")
        spot_df, fwd_df = _load_fx_rates()
        rates_df = _load_interest_rates()
        panel = _build_panel(spot_df, fwd_df, rates_df)
        panel.to_parquet(RAW_OUTPUT_PATH)
        print(f"Saved {RAW_OUTPUT_PATH}")

    _validate_panel(panel)

    # --- Excess returns & eval/holdout split ---------------------------------
    excess = _compute_excess_returns(panel)
    _validate_excess(excess)

    split = pd.Period("1995-01", "M")

    eval_panel = excess[excess.index >= split]
    if len(eval_panel) != EXPECTED_EVAL_ROWS:
        warnings.warn(
            f"Evaluation sample: expected {EXPECTED_EVAL_ROWS} rows, got {len(eval_panel)}",
            stacklevel=2,
        )
    eval_panel.to_parquet(EVAL_OUTPUT_PATH)

    holdout_panel = excess[excess.index < split]
    if len(holdout_panel) != EXPECTED_HOLDOUT_ROWS:
        warnings.warn(
            f"Holdout sample: expected {EXPECTED_HOLDOUT_ROWS} rows, got {len(holdout_panel)}",
            stacklevel=2,
        )
    holdout_panel.to_parquet(HOLDOUT_OUTPUT_PATH)

    print(
        f"Saved {EVAL_OUTPUT_PATH.name} ({len(eval_panel)} rows) "
        f"and {HOLDOUT_OUTPUT_PATH.name} ({len(holdout_panel)} rows)"
    )


if __name__ == "__main__":
    main()
