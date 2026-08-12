"""
test_smoke.py
-------------
Fast end-to-end checks on simulated data.

The suite runs the whole pipeline once against the synthetic panels and then
asserts on the artifacts it produced. It checks structure and invariants, not
the values of the reported results, which depend on licensed data that is not
in this repository.

Directories are redirected to a temporary location by tests/conftest.py.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fx_factors.paths import DATA_DIR, FIGURES_DIR, PROJECT_ROOT

GENERATOR = PROJECT_ROOT / "scripts" / "make_synthetic_data.py"

CURRENCIES = ["AUD", "CAD", "EUR", "GBP", "JPY", "NZD"]
EXCESS_COLUMNS = [f"excess_{ccy}" for ccy in CURRENCIES]

EXPECTED_RAW_ROWS = 409
EXPECTED_EVAL_ROWS = 360
EXPECTED_HOLDOUT_ROWS = 48

FACTOR_FILES = {
    "carry_returns.parquet": ["CS-CARRY", "TS-CARRY"],
    "momentum_returns.parquet": ["CS-MOM", "TS-MOM"],
    "dollar_returns.parquet": ["DOLLAR", "DOLLAR-CARRY"],
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="session")
def synthetic_data() -> dict[str, pd.DataFrame]:
    """Generate the three input panels once for the whole session."""
    sys.path.insert(0, str(GENERATOR.parent))
    import make_synthetic_data

    return make_synthetic_data.run(seed=0)


@pytest.fixture(scope="session")
def pipeline_run(synthetic_data) -> Path:
    """Run `main.py --synthetic` once end to end and return the data directory.

    This is the acceptance test for the repository: a stranger with no
    credentials must be able to run the whole analysis.
    """
    argv = sys.argv
    sys.argv = ["main.py", "--synthetic", "--seed", "0"]
    try:
        runpy.run_path(str(PROJECT_ROOT / "main.py"), run_name="__main__")
    finally:
        sys.argv = argv
    return DATA_DIR


# ---------------------------------------------------------------------------
# The synthetic generator
# ---------------------------------------------------------------------------
def test_generator_writes_three_files(synthetic_data):
    for name in (
        "raw_data.parquet",
        "excess_returns_eval.parquet",
        "excess_returns_holdout.parquet",
    ):
        assert (DATA_DIR / name).is_file(), f"{name} was not written"


def test_generator_row_counts(synthetic_data):
    assert len(synthetic_data["raw"]) == EXPECTED_RAW_ROWS
    assert len(synthetic_data["eval"]) == EXPECTED_EVAL_ROWS
    assert len(synthetic_data["holdout"]) == EXPECTED_HOLDOUT_ROWS


def test_generator_columns_and_index(synthetic_data):
    expected_raw = (
        [f"spot_{c}" for c in CURRENCIES]
        + [f"fwd_{c}" for c in CURRENCIES]
        + ["rate_USD"]
        + [f"rate_{c}" for c in CURRENCIES]
    )
    assert list(synthetic_data["raw"].columns) == expected_raw
    assert list(synthetic_data["eval"].columns) == EXCESS_COLUMNS
    assert list(synthetic_data["holdout"].columns) == EXCESS_COLUMNS

    for frame in synthetic_data.values():
        assert isinstance(frame.index, pd.PeriodIndex)
        assert frame.index.freqstr == "M"
        assert frame.index.is_monotonic_increasing
        assert not frame.isna().any(axis=None)


def test_generator_sample_periods(synthetic_data):
    assert str(synthetic_data["raw"].index.min()) == "1990-12"
    assert str(synthetic_data["raw"].index.max()) == "2024-12"
    assert str(synthetic_data["eval"].index.min()) == "1995-01"
    assert str(synthetic_data["eval"].index.max()) == "2024-12"
    assert str(synthetic_data["holdout"].index.min()) == "1991-01"
    assert str(synthetic_data["holdout"].index.max()) == "1994-12"


def test_generator_is_reproducible():
    sys.path.insert(0, str(GENERATOR.parent))
    import make_synthetic_data

    first = make_synthetic_data.build_panel(seed=0)
    second = make_synthetic_data.build_panel(seed=0)
    different = make_synthetic_data.build_panel(seed=1)

    pd.testing.assert_frame_equal(first, second)
    assert not first.equals(different), "different seeds produced identical data"


def test_generator_second_order_structure(synthetic_data):
    """The simulated panel must exercise real code paths, not degenerate ones."""
    excess = synthetic_data["eval"]

    annual_vol = excess.std() * np.sqrt(12)
    assert annual_vol.between(0.05, 0.20).all(), annual_vol.to_dict()

    off_diagonal = excess.corr().to_numpy()[~np.eye(len(CURRENCIES), dtype=bool)]
    assert 0.05 < off_diagonal.mean() < 0.80, off_diagonal.mean()


# ---------------------------------------------------------------------------
# End to end
# ---------------------------------------------------------------------------
def test_main_runs_end_to_end(pipeline_run):
    """`python main.py --synthetic` completes and writes every headline table."""
    for name in (
        "currency_summary_statistics.csv",
        "table2.csv",
        "portfolio_performance.csv",
        "oos_performance.csv",
    ):
        assert (pipeline_run / name).is_file(), f"{name} was not written"


@pytest.mark.parametrize("filename,columns", FACTOR_FILES.items())
def test_factor_returns_are_complete(pipeline_run, filename, columns):
    """No NaN in any factor series: the warm-up is absorbed by the holdout."""
    returns = pd.read_parquet(pipeline_run / filename)
    assert list(returns.columns) == columns
    assert len(returns) == EXPECTED_EVAL_ROWS
    assert not returns.isna().any(axis=None), f"{filename} has NaN values"


def test_cs_carry_weights_are_dollar_neutral(pipeline_run):
    """CS-CARRY invests one dollar long and one dollar short, by construction."""
    weights = pd.read_parquet(pipeline_run / "cs_carry_weights.parquet")

    long_leg = weights.clip(lower=0).sum(axis=1)
    short_leg = weights.clip(upper=0).sum(axis=1)

    np.testing.assert_allclose(long_leg.to_numpy(), 1.0, atol=1e-10)
    np.testing.assert_allclose(short_leg.to_numpy(), -1.0, atol=1e-10)
    np.testing.assert_allclose(weights.sum(axis=1).to_numpy(), 0.0, atol=1e-10)


def test_ts_carry_weights_are_unit_scaled(pipeline_run):
    """TS-CARRY takes a flat +/- 1/N position per currency, from the sign of the carry.

    A weight of exactly zero is legitimate: the sign of a zero interest-rate
    differential is zero, so the strategy holds nothing in that currency.
    """
    weights = pd.read_parquet(pipeline_run / "ts_carry_weights.parquet")
    magnitudes = weights.abs().to_numpy()

    allowed = np.isclose(magnitudes, 1.0 / len(CURRENCIES)) | np.isclose(magnitudes, 0.0)
    assert allowed.all(), np.unique(magnitudes[~allowed])


def test_fama_macbeth_table_shape(pipeline_run):
    """Two risk premia, each with a coefficient and classical and HAC t-stats."""
    coefficients = pd.read_csv(pipeline_run / "fm_coefficients.csv", index_col=0)

    assert coefficients.shape == (2, 3)
    assert list(coefficients.columns) == [
        "coef",
        "t-stat (classical)",
        "t-stat (HAC)",
    ]
    assert not coefficients.isna().any(axis=None)


def test_cross_script_figures_are_written(pipeline_run):
    """Both summary figures must be produced, not just documented.

    A previous revision documented the portfolio comparison figure but had lost
    the function that draws it, leaving a stale file on disk that no code could
    regenerate. This test fails if that happens again.
    """
    for stem in ("cumulative_factor_returns", "cumulative_portfolio_comparison"):
        assert (FIGURES_DIR / f"{stem}.pdf").is_file(), f"{stem}.pdf was not written"


def test_portfolios_are_volatility_targeted(pipeline_run):
    """The in-sample portfolios are scaled to a common 10% annualized volatility."""
    performance = pd.read_csv(pipeline_run / "portfolio_performance.csv", index_col=0)
    realized = performance.loc["Std. dev. (%)"].astype(float)
    np.testing.assert_allclose(realized.to_numpy(), 10.0, atol=1e-6)
