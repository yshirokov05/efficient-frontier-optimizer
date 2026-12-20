"""Checks the portfolio math against cases we can solve by hand."""
import numpy as np
import pandas as pd
import pytest

from frontier import portfolio
from frontier.data import demo_prices


@pytest.fixture
def stats():
    return portfolio.annual_stats(demo_prices(["A", "B", "C", "D"]))


def test_random_weights_are_long_only_and_sum_to_one():
    w = portfolio.random_weights(1000, 5, seed=1)
    assert w.shape == (1000, 5)
    assert (w >= 0).all()
    assert np.allclose(w.sum(axis=1), 1)


def test_performance_matches_hand_calculation():
    mu = pd.Series([0.10, 0.20])
    cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.09]])  # vols of 20% and 30%, uncorrelated
    ret, vol = portfolio.portfolio_performance(np.array([0.5, 0.5]), mu, cov)
    assert ret == pytest.approx(0.15)
    assert vol == pytest.approx(np.sqrt(0.25 * 0.04 + 0.25 * 0.09))


def test_vectorized_matches_one_at_a_time(stats):
    mu, cov = stats
    w = portfolio.random_weights(50, len(mu), seed=3)
    rets, vols = portfolio.portfolio_performance(w, mu, cov)
    for i in range(len(w)):
        r, v = portfolio.portfolio_performance(w[i], mu, cov)
        assert rets[i] == pytest.approx(r)
        assert vols[i] == pytest.approx(v)


def test_min_volatility_two_uncorrelated_assets():
    # Known answer: weight on asset 1 = var2 / (var1 + var2).
    mu = pd.Series([0.05, 0.08], index=["X", "Y"])
    cov = pd.DataFrame([[0.04, 0.0], [0.0, 0.09]], index=mu.index, columns=mu.index)
    w = portfolio.min_volatility_weights(mu, cov)
    assert w["X"] == pytest.approx(0.09 / 0.13, abs=1e-5)


def test_exact_optimum_beats_every_random_portfolio(stats):
    mu, cov = stats
    rf = 0.02
    sims = portfolio.simulate_portfolios(mu, cov, 5000, rf, seed=0)
    w = portfolio.max_sharpe_weights(mu, cov, rf)
    ret, vol = portfolio.portfolio_performance(w.values, mu, cov)
    assert (ret - rf) / vol >= sims["Sharpe"].max() - 1e-9
    w_min = portfolio.min_volatility_weights(mu, cov)
    assert portfolio.portfolio_performance(w_min.values, mu, cov)[1] <= sims["Volatility"].min() + 1e-9


def test_frontier_risk_rises_with_return(stats):
    mu, cov = stats
    front = portfolio.efficient_frontier(mu, cov, n_points=15)
    assert front["Return"].is_monotonic_increasing
    assert (np.diff(front["Volatility"]) >= -1e-6).all()
