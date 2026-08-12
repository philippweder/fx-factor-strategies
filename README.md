# FX factor strategies

![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)

Carry, momentum and dollar factor strategies on a six-currency G10 panel, with
in-sample and out-of-sample portfolio construction. The panel covers AUD, CAD,
EUR, GBP, JPY and NZD against the USD at monthly frequency from 1991 to 2024.
Strategies are evaluated on the 360 months from January 1995 to December 2024.
The four years before that are held back and used only to initialize the
signals.

![Cumulative returns of the six factor strategies](docs/figures/cumulative_factor_returns.png)

Growth of one dollar in each factor strategy, January 1995 to December 2024.
Shaded bands mark the peak of the global financial crisis and the COVID shock.

The full write-up is [report.pdf](report.pdf). It states the methods, interprets
every table below, and argues the economics. Start there if you want the
reasoning rather than the code.

## Results

Factor strategies, 360 monthly observations from 1995 to 2024. Mean and
standard deviation are annualized percentages.

| Statistic     | CS-CARRY | TS-CARRY | CS-MOM | TS-MOM | DOLLAR | DOLLAR-CARRY |
| ------------- | -------: | -------: | -----: | -----: | -----: | -----------: |
| Mean (%)      |    3.68  |    2.77  |  0.24  |  1.56  | -0.01  |        2.13  |
| t-stat        |    2.16  |    2.57  |  0.15  |  1.29  | -0.01  |        1.54  |
| Std. dev. (%) |    9.34  |    5.91  |  8.41  |  6.62  |  7.58  |        7.55  |
| Sharpe        |    0.39  |    0.47  |  0.03  |  0.24  | -0.00  |        0.28  |
| Skewness      |   -0.79  |   -1.01  | -0.27  |  0.25  | -0.01  |       -0.20  |

Both carry strategies earn a positive premium and both are negatively skewed.
That pairing is the central stylized fact of the currency carry literature, and
it is visible here without being imposed.

In-sample portfolios, each scaled to 10% annualized volatility so the Sharpe
ratios are directly comparable. CCY portfolios are built from the six
currencies, FAC portfolios from the six factors.

| Statistic | EW-CCY | RP-CCY | MV-CCY | EW-FAC | RP-FAC | MV-FAC |
| --------- | -----: | -----: | -----: | -----: | -----: | -----: |
| Mean (%)  | -0.02  | -0.10  |  4.65  |  4.08  |  4.15  |  5.98  |
| t-stat    | -0.01  | -0.06  |  2.55  |  2.23  |  2.27  |  3.28  |
| Sharpe    | -0.00  | -0.01  |  0.47  |  0.41  |  0.42  |  0.60  |

Out-of-sample conditional mean-variance efficient portfolios. Weights at each
date use only information available at that date. CCV-Exp forecasts returns
with an expanding-window mean. CCV-FM forecasts them with Fama-MacBeth risk
premia.

| Statistic     | CCV-Exp | CCV-FM |
| ------------- | ------: | -----: |
| Mean (%)      |   2.13  |  6.24  |
| t-stat        |   0.99  |  2.85  |
| Std. dev. (%) |  11.83  | 11.98  |
| Sharpe        |   0.18  |  0.52  |

The out-of-sample gap between the two forecast methods is the main result. Both
use the same conditional covariance estimate and differ only in how expected
returns are formed.

![In-sample against out-of-sample cumulative returns](docs/figures/cumulative_portfolio_comparison.png)

Growth of one dollar on a log scale, January 1995 to December 2024, with every
portfolio at a 10% annualized volatility target. Solid lines are in-sample
portfolios and dashed lines are the out-of-sample conditional mean-variance
portfolios. This is the comparison the project is built to support. CCV-FM keeps
most of the in-sample advantage using only past information, while CCV-Exp gives
much of it back.

Fama-MacBeth risk premia over the same sample, with Newey-West standard errors:
the carry premium is 1.84 with a HAC t-statistic of 2.81, and the momentum
premium is 0.01 with a HAC t-statistic of 1.06.

![First principal component loadings](docs/figures/currency_corr_pc1.png)

Loadings of the six currency excess returns on their first principal component,
1995 to 2024. The component explains 58.9% of total variance and loads almost
evenly on five currencies, with JPY the clear exception at 0.19. That is the
dollar factor recovered from the correlation structure alone. The equal-risk
currency portfolio correlates 0.998 with the dollar factor, and the in-sample
mean-variance currency portfolio correlates 0.81 with cross-sectional carry, so
these portfolios are close to the factors rather than being new bets.

![Fama-MacBeth coefficient estimates](docs/figures/fm_coefficients.png)

Per-period Fama-MacBeth slope estimates and their expanding averages, 1991 to
2024. The momentum slope is an order of magnitude smaller than the carry slope
and is plotted on the same axis to make that comparison direct.

The full set of result tables is in [docs/results](docs/results), and every one
of them is discussed in [report.pdf](report.pdf).

## What is implemented

- Cross-sectional and time-series carry, built from interest-rate differentials
- Cross-sectional and time-series momentum
- Dollar and dollar-carry factors
- Fama-MacBeth regressions with Newey-West HAC standard errors
- EWMA conditional covariance estimation
- Conditional mean-variance efficient portfolios
- Expanding-window and Fama-MacBeth return forecasts, compared out of sample
- Equal-weight, risk-parity and mean-variance portfolios over currencies and over factors
- Principal-component diagnostics of the currency correlation structure

![CS-CARRY portfolio weights over time](docs/figures/cs_carry_weights.png)

Cross-sectional carry weights by currency and month, 1995 to 2024. JPY is short
for almost the entire sample and NZD and AUD are long for most of it, which is
what a rank-based carry rule does with a persistent forward discount.

## Out-of-sample discipline

The out-of-sample results are constructed to avoid look-ahead bias, and the
details matter more than the numbers.

- The 48 months from January 1991 to December 1994 are a holdout used only to
  initialize the strategies. No performance statistic is computed on them.
- Portfolio weights at each date use only data observable at that date.
  Covariance forecasts are EWMA estimates from the past. Return forecasts are
  either expanding-window means or Fama-MacBeth premia estimated on prior data.
- Signals formed at the end of month t are matched to returns realized in month
  t plus one. The alignment is done in one place and is explicit in the code.
- In-sample and out-of-sample results are reported side by side rather than
  separately, so the cost of not knowing the future is visible.

## Running it

The analysis runs on simulated data with no credentials and no database access.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py --synthetic
```

This writes simulated input panels into `data/`, runs the whole pipeline, prints
every table, and saves figures to `figures/`. The simulated panels match the
real ones in schema, index and row count, so every code path runs. They do not
reproduce the numbers above, and they are not meant to. The generator is
[scripts/make_synthetic_data.py](scripts/make_synthetic_data.py) and it is
reproducible from a seed.

To run the tests:

```bash
pytest
```

With real data, if you have WRDS and FRED credentials:

```bash
pip install -r requirements.txt -r requirements-data.txt
cp .env.example .env          # then fill in WRDS_USERNAME and FRED_API_KEY
python -m fx_factors.load_data --reload
python main.py
```

Individual steps can be run on their own, for example
`python -m fx_factors.carry_strategies`.

Requires Python 3.12 or newer. Figures are rendered with LaTeX when a `latex`
binary is available and fall back to matplotlib's serif renderer otherwise.

## Data

| Source | Series | License |
| --- | --- | --- |
| WRDS, Datastream `ds2fxrate` | Spot and one-month forward rates | Licensed, not redistributable |
| FRED | OECD short-term interest rates, `IRSTCI01` family | US federal, public domain |

Sample period 1990-12 to 2024-12 at monthly frequency. Currencies are AUD, CAD,
EUR, GBP, JPY and NZD, all quoted against the USD. Excess returns are computed
as the spot return plus the foreign interest rate less the USD interest rate.
The euro series splices German rates up to December 1998 and euro-area rates
from January 1999.

**No WRDS data is published in this repository.** WRDS data is licensed and its
redistribution is prohibited, so no spot, forward or excess-return panel derived
from it is included here. That is why the default path uses simulated inputs.
The figures and the tables in `docs/` are aggregate results computed from the
real data, which is the same standard a published paper follows when it reports
results without shipping its data. Anyone with a WRDS subscription can rebuild
the full panel with [fx_factors/load_data.py](fx_factors/load_data.py).

## Repository layout

```
fx_factors/          analysis modules, one per step, each exposing run()
  load_data.py       builds the panel from WRDS and FRED
  paths.py           project paths, overridable for tests
scripts/             synthetic data generator
tests/               smoke tests, run on synthetic data
docs/figures/        figures from the real data run
docs/results/        result tables from the real data run
main.py              entry point, runs everything in order
report.pdf           the write-up, with methods and interpretation
```

## Authors

The project was built by four people. Contributions are taken from the commit
history.

- **Philipp Weder** ([@philippweder](https://github.com/philippweder)) built
  the WRDS and FRED data pipeline, the shared figure style and the report
  figures, added the principal-component and correlation diagnostics, and
  reviewed and merged the other contributions.
- **Clément Meddeb** ([@clemeddeb](https://github.com/clemeddeb)) implemented
  the momentum strategies and regression, the dollar strategies and regression,
  and the out-of-sample conditional mean-variance and Fama-MacBeth analysis.
- **Axel Turin** implemented the carry strategies and the summary statistics,
  and refined the conditional volatility and Fama-MacBeth forecasting in the
  out-of-sample analysis.
- **Elies Latrech** implemented the in-sample portfolio construction.

## Origin

Developed as the term project for FIN-405 Investments at EPFL.

## License

MIT. See [LICENSE](LICENSE).
