"""
dollar_regression.py
--------------------

Runs Part 6(b): regression of TS-CARRY on MOM + DOLLAR factors.

Regression:

R^{TS-CARRY}_{t+1} = alpha 
                   + beta1 * R^{CS-MOM}_{t+1}
                   + beta2 * R^{TS-MOM}_{t+1}
                   + beta3 * R^{DOLLAR}_{t+1}
                   + u_{t+1}
"""

import pandas as pd
import statsmodels.api as sm
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

CARRY_RETURNS_PATH = DATA_DIR / "carry_returns.parquet"
MOM_RETURNS_PATH = DATA_DIR / "momentum_returns.parquet"
DOLLAR_RETURNS_PATH = DATA_DIR / "dollar_returns.parquet"


def run_regression():

    carry = pd.read_parquet(CARRY_RETURNS_PATH)
    mom = pd.read_parquet(MOM_RETURNS_PATH)
    dollar = pd.read_parquet(DOLLAR_RETURNS_PATH)

    # merge all datasets
    df = carry.join(mom, how="inner").join(dollar, how="inner").dropna()
    df = df.astype(float)

    # dependent variable
    y = df["TS-CARRY"]

    # regressors
    X = df[["CS-MOM", "TS-MOM", "DOLLAR"]]

    # add constant
    X = sm.add_constant(X)

    model = sm.OLS(y, X).fit()

    results = pd.DataFrame({
        "coef": model.params,
        "t-stat": model.tvalues
    })

    r2 = model.rsquared

    results.to_csv(DATA_DIR / "dollar_regression_results.csv")

    return results, r2


def main():
    results, r2 = run_regression()

    print("Regression results (TS-CARRY on MOM + DOLLAR):")
    print(results.round(3).to_string())
    print()
    print(f"R^2: {r2:.3f}")


if __name__ == "__main__":
    main()