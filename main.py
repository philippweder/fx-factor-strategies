from summary_statistics import run as run_summary_statistics
from carry_strategies import run as run_carry_strategies


def main() -> None:
    summary = run_summary_statistics()
    print("Currency excess return summary statistics:")
    print(summary.round(2).to_string())
    print()

    perf, fd_corr = run_carry_strategies()
    print("Carry strategy performance:")
    print(perf.round(3).to_string())
    print()
    print("Forward discount / interest-rate differential correlations:")
    print(fd_corr.round(3).to_string())


if __name__ == "__main__":
    main()
