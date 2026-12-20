"""Portfolio math: expected return and risk of a mix of assets, random
portfolios, and exact optimal portfolios found with SciPy.

Notation used below:
    w   = portfolio weights (how much of each asset; they add up to 1)
    mu  = expected yearly return of each asset
    cov = yearly covariance matrix (how assets move together)
Portfolio return = w · mu, portfolio volatility = sqrt(w · cov · w).
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


def annual_stats(prices):
    """Average yearly return and yearly covariance, estimated from daily returns."""
    returns = prices.pct_change().dropna()
    mu = returns.mean() * TRADING_DAYS
    cov = returns.cov() * TRADING_DAYS
    return mu, cov


def portfolio_performance(weights, mu, cov):
    """Return and volatility for one portfolio (1-D weights) or many at once
    (2-D weights, one portfolio per row). The many-at-once version is vectorized:
    NumPy does all the portfolios in one step instead of a Python loop."""
    w = np.atleast_2d(weights)
    mu, cov = np.asarray(mu), np.asarray(cov)
    returns = w @ mu
    # einsum computes w_i · cov · w_i for every row i in one go
    volatility = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w))
    if np.ndim(weights) == 1:
        return returns[0], volatility[0]
    return returns, volatility


def random_weights(n_portfolios, n_assets, seed=None):
    """Random long-only weights that add up to 1. The Dirichlet distribution
    spreads them evenly over every possible mix (no shorting, no leverage)."""
    rng = np.random.default_rng(seed)
    return rng.dirichlet(np.ones(n_assets), size=n_portfolios)


def simulate_portfolios(mu, cov, n_portfolios=10_000, risk_free=0.0, seed=42):
    """Score thousands of random portfolios. Returns a DataFrame with each
    portfolio's return, volatility, Sharpe ratio and weights."""
    weights = random_weights(n_portfolios, len(mu), seed)
    rets, vols = portfolio_performance(weights, mu, cov)
    table = pd.DataFrame(weights, columns=mu.index)
    table.insert(0, "Sharpe", (rets - risk_free) / vols)
    table.insert(0, "Volatility", vols)
    table.insert(0, "Return", rets)
    return table


# ---- Exact answers with an optimizer (used to check the simulation) ----

def _solve(objective, n_assets, extra_constraints=()):
    """Minimize `objective` over long-only weights that sum to 1 (SLSQP solver)."""
    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra_constraints]
    result = minimize(objective, x0=np.full(n_assets, 1 / n_assets), method="SLSQP",
                      bounds=[(0, 1)] * n_assets, constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 1000})
    if not result.success:
        raise RuntimeError(f"Optimizer failed: {result.message}")
    return np.clip(result.x, 0, None) / np.clip(result.x, 0, None).sum()


def max_sharpe_weights(mu, cov, risk_free=0.0):
    """The weights with the highest Sharpe ratio (the 'tangency portfolio')."""
    def negative_sharpe(w):
        ret, vol = portfolio_performance(w, mu, cov)
        return -(ret - risk_free) / vol
    return pd.Series(_solve(negative_sharpe, len(mu)), index=mu.index)


def min_volatility_weights(mu, cov):
    """The weights with the lowest possible volatility."""
    def volatility(w):
        return portfolio_performance(w, mu, cov)[1]
    return pd.Series(_solve(volatility, len(mu)), index=mu.index)


def efficient_frontier(mu, cov, n_points=40):
    """The efficient frontier: for each target return, the lowest volatility that
    reaches it. Runs from the minimum-volatility portfolio up to the best single asset."""
    low = portfolio_performance(min_volatility_weights(mu, cov).values, mu, cov)[0]
    targets = np.linspace(low, float(np.max(mu)), n_points)
    points = []
    for target in targets:
        hit_target = {"type": "eq", "fun": lambda w, t=target: w @ np.asarray(mu) - t}
        w = _solve(lambda w: portfolio_performance(w, mu, cov)[1], len(mu), [hit_target])
        points.append(portfolio_performance(w, mu, cov))
    return pd.DataFrame(points, columns=["Return", "Volatility"])
