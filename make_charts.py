"""Simulate random portfolios, find the best ones, and save the charts.

Examples:
    python make_charts.py
    python make_charts.py --tickers AAPL MSFT GLD TLT --portfolios 20000
    python make_charts.py --demo        # offline, with simulated prices
"""
import argparse
from pathlib import Path

import pandas as pd

from frontier import analysis, charts
from frontier.data import demo_prices, load_prices

DEFAULT_TICKERS = ["AAPL", "MSFT", "JPM", "XOM", "JNJ", "GLD", "TLT"]


def main():
    parser = argparse.ArgumentParser(description="Efficient frontier optimizer: save charts and results.")
    parser.add_argument("--tickers", nargs="+", default=DEFAULT_TICKERS, help="assets to mix (2 or more)")
    parser.add_argument("--start", default="2019-01-01", help="first date, YYYY-MM-DD")
    parser.add_argument("--end", default=None, help="last date, YYYY-MM-DD (default: today)")
    parser.add_argument("--portfolios", type=int, default=10_000, help="number of random portfolios")
    parser.add_argument("--rf", type=float, default=0.04, help="yearly risk-free rate, e.g. 0.04 for 4%%")
    parser.add_argument("--seed", type=int, default=42, help="random seed, for repeatable results")
    parser.add_argument("--out", default="images", help="folder for the PNGs and CSV")
    parser.add_argument("--demo", action="store_true", help="use simulated prices (no internet needed)")
    args = parser.parse_args()

    tickers = [t.upper() for t in args.tickers]
    if len(tickers) < 2:
        parser.error("Give at least two tickers.")
    if args.demo:
        prices = demo_prices(tickers, start=args.start, end=args.end or "2024-12-31")
    else:
        prices = load_prices(tickers, start=args.start, end=args.end)

    res = analysis.run(prices, args.portfolios, args.rf, args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    charts.frontier_chart(res.sims, res.mu, res.cov, res.frontier, res.best_sim, res.min_sim,
                          res.exact_sharpe_w, res.exact_minvol_w, res.risk_free
                          ).savefig(out / "frontier.png", dpi=150)
    charts.weights_chart(res.best_sim[res.mu.index], res.exact_sharpe_w,
                         "Max Sharpe portfolio weights").savefig(out / "max_sharpe_weights.png", dpi=150)
    summary = res.summary()
    summary.to_csv(out / "portfolios.csv", float_format="%.4f")

    source = "SIMULATED demo prices" if args.demo else "Yahoo Finance prices"
    print(f"{source}, {prices.index[0].date()} to {prices.index[-1].date()}, "
          f"{args.portfolios:,} random portfolios, risk-free rate {args.rf:.1%}\n")
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.float_format", "{:.3f}".format):
        print(summary)
    gap = summary.loc["Max Sharpe (exact)", "Sharpe"] - summary.loc["Max Sharpe (simulated)", "Sharpe"]
    print(f"\nThe best random portfolio's Sharpe is {gap:.4f} below the exact optimum.")
    print(f"Saved charts and portfolios.csv to {out}/")


if __name__ == "__main__":
    main()
