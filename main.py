from pathlib import Path

from summary_statistics import run as run_summary_statistics
from carry_strategies import run as run_carry_strategies
from momentum_strategies import run as run_momentum_strategies
from momentum_regression import run_regression
from dollar_strategy import run as run_dollar_strategies
from dollar_regression import run_regression as run_dollar_regression
from in_sample_portfolio import run as run_portfolio_analysis
from out_of_sample_portfolio import run as run_oos
from combined_plots import run as run_combined_plots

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
    # Dollar strategies (Part 6a)
    # ---------------------------------------------------------------------
    dollar_perf = run_dollar_strategies()
    print("Dollar strategy performance:")
    print(dollar_perf.round(3).to_string())
    print()

    # ---------------------------------------------------------------------
    # Table 2: Carry + Momentum + Dollar
    # ---------------------------------------------------------------------
    table2 = carry_perf.join(mom_perf).join(dollar_perf)

    table2.columns = [
        "CS-CARRY",
        "TS-CARRY",
        "CS-MOM",
        "TS-MOM",
        "DOLLAR",
        "DOLLAR-CARRY",
    ]

    print("Table 2: Carry, Momentum and Dollar strategies")
    print(table2.round(3).to_string())
    print()

    # Save Table 2
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    table2.to_csv(DATA_DIR / "table2.csv")

    # ---------------------------------------------------------------------
    # Momentum Regression (Part 5b)
    # ---------------------------------------------------------------------
    reg_results, r2 = run_regression()

    print("Regression results (TS-CARRY on MOM factors):")
    print(reg_results.round(3).to_string())
    print(f"R^2: {r2:.3f}")

    # ---------------------------------------------------------------------
    # Dollar Regression (Part 6b)
    # ---------------------------------------------------------------------
    reg_results_dollar, r2_dollar = run_dollar_regression()

    print("Regression results (TS-CARRY on MOM + DOLLAR):")
    print(reg_results_dollar.round(3).to_string())
    print(f"R^2: {r2_dollar:.3f}")

    # ---------------------------------------------------------------------
    # Table 3: In-sample portfolios
    # ---------------------------------------------------------------------
    port_perf = run_portfolio_analysis()
    print("Table 3: In-sample portfolio performance")
    print(port_perf.round(3).to_string())
    print()

    # ---------------------------------------------------------------------
    # Table 4: Out-of-sample portfolios
    # ---------------------------------------------------------------------
    results = run_oos()
    oos_perf = results["oos_perf"]
    print("Table 4: Out-of-sample performance")
    print(oos_perf.round(3).to_string())
    print()

    # ---------------------------------------------------------------------
    # Cross-script summary plots (cumulative factor + portfolio returns)
    # ---------------------------------------------------------------------
    run_combined_plots()


if __name__ == "__main__":
    main()
