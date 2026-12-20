# Efficient Frontier Optimizer

**[Open the live app](https://yshirokov-efficient-frontier.streamlit.app)** (hosted free on Streamlit Community Cloud; it may take a few seconds to wake up)

Finds the best way to split money across a set of assets. It simulates thousands of random portfolios, plots each one's expected return against its risk, and picks out the mix with the highest **Sharpe ratio** (the most return per unit of risk). Then it solves the same problem exactly with an optimizer to check the simulation's answer.

![Efficient frontier](images/frontier.png)

Each dot is one random portfolio, shaded by its Sharpe ratio. The black curve is the **efficient frontier**: for every level of return, the lowest risk any mix can reach. Portfolios below the curve take on risk that doesn't pay. The dashed **capital market line** starts at the risk-free rate and touches the frontier at the max-Sharpe portfolio.

![Max Sharpe weights, simulated vs exact](images/max_sharpe_weights.png)

The exact answer often puts 0% in several assets. Random weights almost never land exactly on zero, which is why the best random portfolio comes close to the optimum but doesn't hit it. Comparing the two is a quick sanity check that both methods agree. The numbers are in [`images/portfolios.csv`](images/portfolios.csv).

## How to run it

You need Python 3.10 or newer.

```bash
git clone https://github.com/yshirokov05/efficient-frontier-optimizer.git
cd efficient-frontier-optimizer
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

**Interactive app** (opens in your browser):

```bash
streamlit run app.py
```

**Save the charts and a results table** to `images/`:

```bash
python make_charts.py
python make_charts.py --tickers AAPL MSFT GLD TLT --portfolios 50000 --rf 0.045
python make_charts.py --demo     # offline, with simulated prices
```

**Run the tests:**

```bash
pytest
```

## How it works

1. **Prices and returns.** Daily adjusted closing prices from Yahoo Finance (via [`yfinance`](https://github.com/ranaroussi/yfinance)), turned into daily returns.
2. **Inputs.** Each asset's average yearly return (μ) and the yearly **covariance matrix** (Σ), which captures how much assets move together. Assets that don't move together cancel out some of each other's swings, which is the whole point of diversifying.
3. **Random portfolios.** Draw 10,000 sets of weights, each adding up to 100% with no shorting (a Dirichlet distribution spreads them evenly over every possible mix). For weights *w*:
   - expected return = *w* · μ
   - volatility = √(*w* · Σ · *w*)
   - Sharpe ratio = (return − risk-free rate) ÷ volatility

   All 10,000 are scored in one vectorized NumPy step, with no Python loop.
4. **Best portfolios from the simulation.** The highest Sharpe ratio (orange star) and the lowest volatility (green star).
5. **Exact check.** SciPy's SLSQP optimizer finds the true max-Sharpe and min-volatility weights (open circles) under the same rules, then traces the efficient frontier by finding the lowest-risk mix for a range of target returns.

The math is in [`frontier/portfolio.py`](frontier/portfolio.py). [`tests/test_portfolio.py`](tests/test_portfolio.py) checks it against hand-solved cases, such as the known minimum-variance split between two uncorrelated assets.

## Project layout

```
app.py                    Streamlit app
make_charts.py            command-line script that saves charts + portfolios.csv
frontier/
    data.py               downloads prices (or makes simulated demo prices)
    portfolio.py          returns, covariance, random portfolios, SciPy optimizer
    analysis.py           runs every step and builds the summary table
    charts.py             matplotlib charts
tests/test_portfolio.py   unit tests
.github/workflows/        runs the tests on every push; "Update charts" refreshes images/
```

## Limits worth knowing

- The inputs are estimated from past returns, and the optimizer trusts them completely. Small changes in expected returns can swing the "optimal" weights a lot, which is why real-world versions add constraints or shrink the estimates.
- Volatility treats upside and downside the same and assumes returns are roughly normal.
- This is an analysis tool, not investment advice.

## About this project

Built with the help of Claude (Anthropic's AI assistant) as a learning project in quantitative finance.
