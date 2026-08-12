"""
plot_style.py
-------------
Project-wide matplotlib style and small drawing helpers.

All figures are rendered with LaTeX (Computer Modern) and saved as PDF
at consistent figure widths (full text-width or half text-width).

Usage
-----
    from plot_style import (
        setup_style, FULL_WIDTH, FULL_WIDTH_TALL, HALF_WIDTH,
        CURRENCY_COLORS, FACTOR_COLORS, PORTFOLIO_COLORS,
        add_stress_bands, add_zlb_band, save_pdf,
    )

    setup_style()
    fig, ax = plt.subplots(figsize=FULL_WIDTH)
    ...
    save_pdf(fig, FIGURES_DIR / "my_plot")

If LaTeX is not installed on the host, `setup_style` falls back to
matplotlib's native serif renderer so the pipeline still runs end-to-end.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

# Make sure matplotlib has a writable cache before pyplot is imported
# (some sandboxed environments forbid ~/.cache).
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from fx_factors.paths import PROJECT_ROOT  # noqa: E402

# ---------------------------------------------------------------------------
# Figure sizes (inches). Matches the LaTeX text width used by the report so
# figures inserted at \linewidth do not need additional scaling.
# ---------------------------------------------------------------------------
FULL_WIDTH = (6.52, 2.75)  # full text width, single panel
FULL_WIDTH_TALL = (6.52, 3.75)  # full width, two stacked panels
HALF_WIDTH = (3.2, 2.25)  # half text width, e.g. for 2-up figures

# PNG copies for the README, written alongside the PDFs when FX_FACTORS_PNG=1.
DOCS_FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
PNG_DPI = 150


# ---------------------------------------------------------------------------
# Colour palettes (matplotlib tab10 family).
# ---------------------------------------------------------------------------
CURRENCY_COLORS: dict[str, str] = {
    "AUD": "#1f77b4",
    "CAD": "#ff7f0e",
    "EUR": "#2ca02c",
    "GBP": "#d62728",
    "JPY": "#9467bd",
    "NZD": "#8c564b",
    "USD": "#000000",
}

FACTOR_COLORS: dict[str, str] = {
    "CS-CARRY": "#1f77b4",
    "TS-CARRY": "#5fa8d6",
    "CS-MOM": "#2ca02c",
    "TS-MOM": "#7fbf7f",
    "DOLLAR": "#d62728",
    "DOLLAR-CARRY": "#f0805d",
}

PORTFOLIO_COLORS: dict[str, str] = {
    "EW-CCY": "#7f7f7f",
    "RP-CCY": "#bcbd22",
    "MV-CCY": "#1f77b4",
    "EW-FAC": "#9467bd",
    "RP-FAC": "#17becf",
    "MV-FAC": "#2ca02c",
    "CCV-Exp": "#ff7f0e",
    "CCV-FM": "#d62728",
}


# ---------------------------------------------------------------------------
# Stress periods for cumulative-return plots (Section 4-8 context).
# ---------------------------------------------------------------------------
STRESS_PERIODS: list[tuple[str, str, str]] = [
    # ("2007-08-01", "2007-08-31", "BNP Paribas"),
    ("2008-09-01", "2008-12-31", "GFC peak"),
    ("2020-01-01", "2020-05-31", "COVID shock"),
]


def setup_style() -> None:
    """Apply project rcParams. Safe to call multiple times."""
    use_tex = shutil.which("latex") is not None

    mpl.rcParams.update(
        {
            "text.usetex": use_tex,
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman", "Times", "DejaVu Serif"],
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "legend.fontsize": 9,
            "legend.framealpha": 1.0,
            "legend.facecolor": "white",
            "legend.frameon": True,
            "legend.edgecolor": "black",
            "legend.shadow": False,
            "legend.fancybox": False,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "savefig.format": "pdf",
            "savefig.bbox": "tight",
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "axes.grid": True,
            "grid.alpha": 0.30,
            "grid.linewidth": 0.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.4,
        }
    )


# ---------------------------------------------------------------------------
# Drawing helpers.
# ---------------------------------------------------------------------------
def add_stress_bands(ax, alpha: float = 0.18, annotate: bool = False) -> None:
    """Shade BNP / GFC / COVID stress periods on a time-axis plot."""
    for start, end, label in STRESS_PERIODS:
        ax.axvspan(
            pd.Timestamp(start),
            pd.Timestamp(end),
            color="grey",
            alpha=alpha,
            linewidth=0,
        )
        if annotate:
            ax.annotate(
                label,
                xy=(pd.Timestamp(start), 0.97),
                xycoords=("data", "axes fraction"),
                ha="right",
                va="top",
                fontsize=7,
                color="dimgray",
            )


def add_zlb_band(
    ax,
    start: str = "2009-01-01",
    end: str = "2015-12-31",
    alpha: float = 0.15,
    label: str | None = "ZLB period",
) -> None:
    """Shade the zero-lower-bound period (US/G10 rates ~ 0 between 2009 and 2015)."""
    ax.axvspan(
        pd.Timestamp(start),
        pd.Timestamp(end),
        color="grey",
        alpha=alpha,
        linewidth=0,
        label=label,
    )


def save_pdf(fig, path: Path | str) -> None:
    """
    Save figure as PDF at the rcParams-configured dpi/bbox and close it.

    When the environment variable FX_FACTORS_PNG is set to "1", a PNG copy is
    also written to docs/figures/ at PNG_DPI. GitHub does not render PDFs
    inline, so the README figures come from that copy.
    """
    path = Path(path).with_suffix(".pdf")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)

    if os.environ.get("FX_FACTORS_PNG") == "1":
        png_path = DOCS_FIGURES_DIR / f"{path.stem}.png"
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, format="png", dpi=PNG_DPI)

    plt.close(fig)
