"""
dev_load_data.py
----------------
Downloads, cleans, and saves the raw panel of FX rates and interest rates
required by the project.

Output: data/raw_data.parquet
  Columns (flat naming): spot_{CCY}, fwd_{CCY}, rate_{CCY}
  for CCY in [AUD, CAD, EUR, GBP, JPY, NZD] plus rate_USD.
  Index: pandas.PeriodIndex with freq='M' spanning 1990-12 to 2024-12.

Data sources:
  1. WRDS / Datastream  - table tr_ds_equities.ds2fxrate
  2. FRED               - short-term interest rates (IRSTCI01...)

Usage:
  python dev_load_data.py           # load from cache if available
  python dev_load_data.py --reload  # force re-download from sources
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

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_PATH = DATA_DIR / "raw_data.parquet"

# exrateintcode -> (currency, kind)  kind: 'spot' | 'fwd'
# All values are normalised to USD per foreign unit after loading.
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

# INVERT_CODES is derived at runtime from ds2fxcode (see _build_invert_codes).
# A code needs inversion when tocurrcode == 'USD', meaning Datastream stores
# the rate as foreign-per-USD and we need USD-per-foreign.

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]

FRED_SERIES: dict[str, str | list[tuple[str, str | None, str | None]]] = {
    "USD": "IRSTCI01USM156N",
    "AUD": "IRSTCI01AUM156N",
    "CAD": "IRSTCI01CAM156N",
    # EUR is spliced: DE up to 1998-12, EZ from 1999-01
    "EUR": [
        ("IRSTCI01DEM156N", None, "1998-12-31"),
        ("IRSTCI01EZM156N", "1999-01-01", None),
    ],
    "GBP": "IRSTCI01GBM156N",
    "JPY": "IRSTCI01JPM156N",
    "NZD": "IRSTCI01NZM156N",
}


# ---------------------------------------------------------------------------
# Source 1: WRDS / Datastream FX rates
# ---------------------------------------------------------------------------


def _build_invert_codes(db: wrds.Connection, codes: tuple[int, ...]) -> set[int]:
    """Query ds2fxcode and return the subset of codes stored as foreign/USD.

    Datastream stores a rate as foreign/USD whenever tocurrcode == 'USD'.
    These codes must be inverted to yield USD/foreign as required by the model.
    """
    meta = db.raw_sql(
        f"""
        SELECT exrateintcode, fromcurrcode, tocurrcode, exratedesc
        FROM   tr_ds_equities.ds2fxcode
        WHERE  exrateintcode IN {codes}
        """
    )
    invert = set(
        int(row.exrateintcode) for row in meta.itertuples() if row.tocurrcode == "USD"
    )
    print("  Inversion map (tocurrcode='USD' -> stored as foreign/USD):")
    for _, row in meta.sort_values("exrateintcode").iterrows():
        flag = "INVERT" if int(row["exrateintcode"]) in invert else "keep"
        print(f"    {int(row['exrateintcode']):5d}  {row['exratedesc']:<40s}  [{flag}]")
    return invert


def load_fx_rates() -> tuple[pd.DataFrame, pd.DataFrame]:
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

    print("Connecting to WRDS …")
    conn_kwargs: dict = {"wrds_username": username}
    if password:
        conn_kwargs["wrds_password"] = password
    db = wrds.Connection(**conn_kwargs)

    if prompted:
        try:
            db.create_pgpass_file()
            print(f"Credentials saved to {pgpass} - you won't be asked again.")
        except Exception as e:
            print(f"Note: could not create .pgpass file: {e}")

    codes_tuple = tuple(WRDS_CODES.keys())
    query = f"""
        SELECT exrateintcode, exratedate, midrate
        FROM   tr_ds_equities.ds2fxrate
        WHERE  exrateintcode IN {codes_tuple}
          AND  exratedate BETWEEN '{START_DATE}' AND '{END_DATE}'
    """
    invert_codes = _build_invert_codes(db, codes_tuple)

    print("Querying tr_ds_equities.ds2fxrate …")
    schema = db.describe_table("tr_ds_equities", "ds2fxrate")
    if "midrate" not in schema["name"].values:
        available = schema["name"].tolist()
        db.close()
        raise ValueError(
            f"Column 'midrate' not found in ds2fxrate. Available columns: {available}"
        )
    raw: pd.DataFrame = db.raw_sql(query, date_cols=["exratedate"])
    db.close()
    print(f"  Rows returned: {len(raw):,}")

    # --- end-of-month aggregation -------------------------------------------
    raw["period"] = raw["exratedate"].dt.to_period("M")
    # Drop rows where midrate is NaN so the end-of-month selection always
    # picks the last trading day with an actual quote.
    raw = raw.dropna(subset=["midrate"])
    raw_sorted = raw.sort_values("exratedate")
    eom = raw_sorted.drop_duplicates(
        subset=["exrateintcode", "period"], keep="last"
    ).copy()

    # --- invert codes stored as foreign/USD -> USD/foreign ------------------
    mask = eom["exrateintcode"].isin(invert_codes)
    eom.loc[mask, "midrate"] = 1.0 / eom.loc[mask, "midrate"]

    # --- pivot to wide -------------------------------------------------------
    eom["currency"] = eom["exrateintcode"].map(lambda c: WRDS_CODES[c][0])
    eom["kind"] = eom["exrateintcode"].map(lambda c: WRDS_CODES[c][1])

    spot_long = eom[eom["kind"] == "spot"][["period", "currency", "midrate"]]
    fwd_long = eom[eom["kind"] == "fwd"][["period", "currency", "midrate"]]

    spot_df = spot_long.pivot(index="period", columns="currency", values="midrate")
    fwd_df = fwd_long.pivot(index="period", columns="currency", values="midrate")

    spot_df.index = pd.PeriodIndex(spot_df.index, freq="M")
    fwd_df.index = pd.PeriodIndex(fwd_df.index, freq="M")

    spot_df.columns.name = None
    fwd_df.columns.name = None

    # enforce column order
    spot_df = spot_df[CURRENCIES]
    fwd_df = fwd_df[CURRENCIES]

    return spot_df, fwd_df


# ---------------------------------------------------------------------------
# Source 2: FRED interest rates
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
            delay = 2**attempt
            print(f"    FRED error ({e}), retrying in {delay}s …")
            time.sleep(delay)


def load_interest_rates() -> pd.DataFrame:
    """Return rates_df with PeriodIndex[M] and columns [USD, AUD, CAD, EUR, GBP, JPY, NZD].
    Values are monthly decimals (annualized % / (100 * 12))).
    """
    api_key = os.environ.get("FRED_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "FRED_API_KEY is not set. Add it to your .env file or environment."
        )

    fred = Fred(api_key=api_key)
    print("Downloading FRED interest rate series …")

    series_dict: dict[str, pd.Series] = {}

    for ccy, spec in FRED_SERIES.items():
        if isinstance(spec, str):
            print(f"  {ccy}: {spec}")
            series_dict[ccy] = _download_fred_series(fred, spec, None, None)
        else:
            # spliced series
            parts = []
            for sid, s_start, s_end in spec:
                print(
                    f"  {ccy}: {sid}  [{s_start or START_DATE} -> {s_end or END_DATE}]"
                )
                parts.append(_download_fred_series(fred, sid, s_start, s_end))
            combined = pd.concat(parts).sort_index()
            # drop duplicates arising from overlap (keep first = earlier series)
            combined = combined[~combined.index.duplicated(keep="first")]
            series_dict[ccy] = combined

    rates_df = pd.DataFrame(series_dict)
    rates_df = rates_df.loc[
        (rates_df.index >= pd.Period(START_DATE, "M"))
        & (rates_df.index <= pd.Period(END_DATE, "M"))
    ]

    # annualized % -> monthly decimal
    rates_df = rates_df * PERCENT_TO_DECIMAL / MONTHS_PER_YEAR

    return rates_df


# ---------------------------------------------------------------------------
# Merge & save
# ---------------------------------------------------------------------------


def build_panel(
    spot_df: pd.DataFrame, fwd_df: pd.DataFrame, rates_df: pd.DataFrame
) -> pd.DataFrame:
    """Merge the three DataFrames on their common PeriodIndex."""

    spot_renamed = spot_df.rename(columns=lambda c: f"spot_{c}")
    fwd_renamed = fwd_df.rename(columns=lambda c: f"fwd_{c}")
    rates_renamed = rates_df.rename(columns=lambda c: f"rate_{c}")

    panel = spot_renamed.join(fwd_renamed, how="outer")
    panel = panel.join(rates_renamed, how="outer")
    panel = panel.sort_index()
    return panel


SPOT_BOUNDS: dict[str, tuple[float, float]] = {
    "AUD": (0.45, 1.10),
    "CAD": (0.60, 1.10),
    "EUR": (0.80, 1.60),
    "GBP": (1.05, 2.10),
    "JPY": (0.005, 0.015),
    "NZD": (0.35, 0.90),
}


def sanity_check(panel: pd.DataFrame) -> None:
    print("\n--- Sanity checks ---")

    # All spot rates positive
    spot_cols = [c for c in panel.columns if c.startswith("spot_")]
    neg_spot = panel[spot_cols].le(0).any(axis=None)
    if neg_spot:
        bad = panel[spot_cols].columns[panel[spot_cols].le(0).any()].tolist()
        warnings.warn(f"Non-positive spot rates found in: {bad}", stacklevel=2)
    else:
        print("  [OK] All spot rates are positive.")

    # Spot levels within economically plausible USD/foreign ranges
    bounds_failures = []
    for ccy, (lo, hi) in SPOT_BOUNDS.items():
        col = f"spot_{ccy}"
        if col not in panel.columns:
            continue
        s = panel[col].dropna()
        if s.min() < lo or s.max() > hi:
            bounds_failures.append(
                f"{ccy}: range [{s.min():.4f}, {s.max():.4f}] outside [{lo}, {hi}]"
            )
    if bounds_failures:
        warnings.warn(
            "Spot rates outside plausible USD/foreign bounds"
            " — check quotation convention:\n  " + "\n  ".join(bounds_failures),
            stacklevel=2,
        )
    else:
        print("  [OK] All spot rates within plausible USD/foreign bounds.")

    # Rate values in [-0.005, 0.015] monthly decimals  (~-6% to +18% annualised)
    rate_cols = [c for c in panel.columns if c.startswith("rate_")]
    lo, hi = -0.005, 0.015
    out_of_range = panel[rate_cols][(panel[rate_cols] < lo) | (panel[rate_cols] > hi)]
    bad_rate_rows = out_of_range.dropna(how="all")
    if not bad_rate_rows.empty:
        warnings.warn(
            f"Rate values outside [{lo}, {hi}] found:\n{bad_rate_rows}",
            stacklevel=2,
        )
    else:
        print(f"  [OK] All rate values are within [{lo}, {hi}].")

    # CIP check: F = S*(1+r_USD)/(1+r_f)  =>  fp ≈ r_USD - r_f = -Δr
    # So |fp + Δr| should be < 0.5% annualised on average.
    currencies = [
        c.removeprefix("spot_") for c in panel.columns if c.startswith("spot_")
    ]
    cip_failures = []
    for ccy in currencies:
        fp = (
            (panel[f"fwd_{ccy}"] - panel[f"spot_{ccy}"])
            / panel[f"spot_{ccy}"]
            * PERCENT_TO_DECIMAL
            / MONTHS_PER_YEAR
        )
        dr = (
            (panel[f"rate_{ccy}"] - panel["rate_USD"])
            * PERCENT_TO_DECIMAL
            / MONTHS_PER_YEAR
        )
        mean_dev = (fp + dr).abs().mean()
        if mean_dev > 2.0:
            cip_failures.append(f"{ccy}: mean |fp + Δr| = {mean_dev:.2f}% ann.")
    if cip_failures:
        warnings.warn(
            "CIP deviations exceed 2% annualised — possible quotation error:\n  "
            + "\n  ".join(cip_failures),
            stacklevel=2,
        )
    else:
        print("  [OK] CIP holds within 2% annualised for all currencies.")


def print_summary(panel: pd.DataFrame) -> None:
    print("\n--- Panel summary ---")
    print(f"  Shape:      {panel.shape}")
    print(f"  First date: {panel.index.min()}")
    print(f"  Last date:  {panel.index.max()}")
    print("\n  Missing values per column:")
    missing = panel.isna().sum()
    print(missing.to_string(header=False))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download and cache raw FX + rate data."
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Force re-download from WRDS and FRED even if the cache file exists.",
    )
    args = parser.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not args.reload and OUTPUT_PATH.exists():
        print(f"Cache found at {OUTPUT_PATH} - loading from disk.")
        print("  (Pass --reload to re-download from sources.)")
        panel = pd.read_parquet(OUTPUT_PATH)
        # Restore PeriodIndex if parquet serialised it as timestamps
        if not isinstance(panel.index, pd.PeriodIndex):
            panel.index = pd.DatetimeIndex(panel.index).to_period("M")
        print_summary(panel)
        sanity_check(panel)
        print("\n--- Sample data ---")
        print(panel.head())
        return

    spot_df, fwd_df = load_fx_rates()
    rates_df = load_interest_rates()

    panel = build_panel(spot_df, fwd_df, rates_df)

    print_summary(panel)
    sanity_check(panel)

    print("\n--- Sample data ---")
    print(panel.head())

    panel.to_parquet(OUTPUT_PATH)
    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
