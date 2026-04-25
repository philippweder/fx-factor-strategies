"""

momentum_regression.py

----------------------

Runs the part 5(b) regression of TS-CARRY on momentum strategies.

Regression:

  R^{TS-CARRY}_{t+1} = alpha + beta1 * R^{CS-MOM}_{t+1}

                             + beta2 * R^{TS-MOM}_{t+1} + u_{t+1}

Inputs:

  data/carry_returns.parquet

  data/momentum_returns.parquet

Outputs:

  data/momentum_regression_results.csv

"""

import pandas as pd
import statsmodels.api as sm
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"

CARRY_RETURNS_PATH = DATA_DIR / "carry_returns.parquet"
MOM_RETURNS_PATH = DATA_DIR / "momentum_returns.parquet"


def run_regression():
    carry = pd.read_parquet(CARRY_RETURNS_PATH)
    mom = pd.read_parquet(MOM_RETURNS_PATH)

    # merge datasets
    df = carry.join(mom, how="inner").dropna()
    df = df.astype(float)

    y = df["TS-CARRY"]
    X = df[["CS-MOM", "TS-MOM"]]

    # add constant (alpha)
    X = sm.add_constant(X)

    model = sm.OLS(y, X).fit()

    results = pd.DataFrame({
        "coef": model.params,
        "t-stat": model.tvalues
    })

    r2 = model.rsquared
    results.to_csv(DATA_DIR / "momentum_regression_results.csv")

    return results, r2


def main():
    results, r2 = run_regression()

    print("Regression results (TS-CARRY on MOM factors):")
    print(results.round(3).to_string())
    print()
    print(f"R^2: {r2:.3f}")


if __name__ == "__main__":
    main()