from pathlib import Path

from summary_statistics import run as run_summary_statistics
from carry_strategies import run as run_carry_strategies
from momentum_strategies import run as run_momentum_strategies
from momentum_regression import run_regression

DATA_DIR = Path(__file__).parent / "data"


def main() -> None:
    # ---------------------------------------------------------------------
    # Table 1: Summary statistics
    # ---------------------------------------------------------------------
    summary = run_summary_statistics()
    print("Currency excess return summary statistics:")
    print(summary.round(2).to_string())
    print()

    # ---------------------------------------------------------------------
    # Carry strategies (Part 4)
    # ---------------------------------------------------------------------
    carry_perf, fd_corr = run_carry_strategies()
    print("Carry strategy performance:")
    print(carry_perf.round(3).to_string())
    print()

    print("Forward discount / interest-rate differential correlations:")
    print(fd_corr.round(3).to_string())
    print()

    # ---------------------------------------------------------------------
    # Momentum strategies (Part 5a)
    # ---------------------------------------------------------------------
    mom_perf = run_momentum_strategies()
    print("Momentum strategy performance:")
    print(mom_perf.round(3).to_string())
    print()

    # ---------------------------------------------------------------------
    # Table 2: Carry + Momentum strategies (Table 2)
    # ---------------------------------------------------------------------
    table2 = carry_perf.join(mom_perf)
    table2.columns = ["CS-CARRY", "TS-CARRY", "CS-MOM", "TS-MOM"]

    print("Table 2: Carry and Momentum strategies")
    print(table2.round(3).to_string())
    print()

    # Save Table 2 (important for report)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    table2.to_csv(DATA_DIR / "table2.csv")

    # ---------------------------------------------------------------------
    # Regression (Part 5b)
    # ---------------------------------------------------------------------
    reg_results, r2 = run_regression()

    print("Regression results (TS-CARRY on MOM factors):")
    print(reg_results.round(3).to_string())
    print(f"R^2: {r2:.3f}")


if __name__ == "__main__":
    main()