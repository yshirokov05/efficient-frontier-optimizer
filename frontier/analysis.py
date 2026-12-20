"""Runs the whole analysis once, so the script and the app share the same steps."""
from dataclasses import dataclass

import pandas as pd

from . import portfolio


@dataclass
class FrontierResult:
    mu: pd.Series
    cov: pd.DataFrame
    sims: pd.DataFrame
    best_sim: pd.Series          # random portfolio with the highest Sharpe
    min_sim: pd.Series           # random portfolio with the lowest volatility
    exact_sharpe_w: pd.Series    # optimizer's max-Sharpe weights
    exact_minvol_w: pd.Series    # optimizer's min-volatility weights
    frontier: pd.DataFrame
    risk_free: float

    def summary(self):
        """Side-by-side table of the four portfolios: return, volatility, Sharpe, weights."""
        rows = {}
        for name, w in [("Max Sharpe (simulated)", self.best_sim[self.mu.index]),
                        ("Max Sharpe (exact)", self.exact_sharpe_w),
                        ("Min volatility (simulated)", self.min_sim[self.mu.index]),
                        ("Min volatility (exact)", self.exact_minvol_w)]:
            ret, vol = portfolio.portfolio_performance(w.values.astype(float), self.mu, self.cov)
            rows[name] = {"Return": ret, "Volatility": vol,
                          "Sharpe": (ret - self.risk_free) / vol, **w.to_dict()}
        return pd.DataFrame(rows).T


def run(prices, n_portfolios=10_000, risk_free=0.04, seed=42):
    mu, cov = portfolio.annual_stats(prices)
    sims = portfolio.simulate_portfolios(mu, cov, n_portfolios, risk_free, seed)
    return FrontierResult(
        mu=mu, cov=cov, sims=sims,
        best_sim=sims.loc[sims["Sharpe"].idxmax()],
        min_sim=sims.loc[sims["Volatility"].idxmin()],
        exact_sharpe_w=portfolio.max_sharpe_weights(mu, cov, risk_free),
        exact_minvol_w=portfolio.min_volatility_weights(mu, cov),
        frontier=portfolio.efficient_frontier(mu, cov),
        risk_free=risk_free,
    )
