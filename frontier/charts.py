"""Charts, built with matplotlib. Used by make_charts.py and the Streamlit app."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .portfolio import portfolio_performance

TEXT, MUTED = "#191919", "#666666"
BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#008a17"


def _style(ax, title):
    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=12)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(color="#eeeeee", linewidth=0.8)
    ax.set_axisbelow(True)


def frontier_chart(sims, mu, cov, frontier, best_sim, min_sim, exact_sharpe_w, exact_minvol_w, risk_free):
    """Return vs. volatility for every random portfolio (colored by Sharpe ratio),
    the exact efficient frontier, the best portfolios, and each single asset."""
    fig, ax = plt.subplots(figsize=(10, 6.5))
    dots = ax.scatter(sims["Volatility"], sims["Return"], c=sims["Sharpe"], cmap="Blues",
                      s=6, alpha=0.8, linewidths=0, label="Random portfolios")
    bar = fig.colorbar(dots, ax=ax, pad=0.02)
    bar.set_label("Sharpe ratio", color=MUTED)
    bar.outline.set_visible(False)

    ax.plot(frontier["Volatility"], frontier["Return"], color=TEXT, linewidth=2,
            label="Efficient frontier (exact)")

    # Capital market line: mixing cash with the max-Sharpe portfolio.
    r_t, v_t = portfolio_performance(exact_sharpe_w.values, mu, cov)
    xs = np.linspace(0, sims["Volatility"].max(), 50)
    ax.plot(xs, risk_free + (r_t - risk_free) / v_t * xs, color=MUTED, linewidth=1,
            linestyle="--", label="Capital market line")

    ax.scatter(best_sim["Volatility"], best_sim["Return"], marker="*", s=320, color=ORANGE,
               edgecolor="white", linewidth=1.2, zorder=5, label="Max Sharpe (simulated)")
    ax.scatter(min_sim["Volatility"], min_sim["Return"], marker="*", s=320, color=GREEN,
               edgecolor="white", linewidth=1.2, zorder=5, label="Min volatility (simulated)")
    for w, color, name in [(exact_sharpe_w, ORANGE, "Max Sharpe (exact)"),
                           (exact_minvol_w, GREEN, "Min volatility (exact)")]:
        r, v = portfolio_performance(w.values, mu, cov)
        ax.scatter(v, r, marker="o", s=110, facecolor="none", edgecolor=color, linewidth=2,
                   zorder=6, label=name)

    # Single assets, labeled by name.
    asset_vols = np.sqrt(np.diag(cov))
    ax.scatter(asset_vols, mu, marker="D", s=40, color=MUTED, zorder=4, label="Single assets")
    for name, v, r in zip(mu.index, asset_vols, mu):
        ax.annotate(name, (v, r), xytext=(6, 2), textcoords="offset points", fontsize=8, color=TEXT)

    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Volatility (yearly)", color=MUTED)
    ax.set_ylabel("Expected return (yearly)", color=MUTED)
    ax.set_xlim(left=0)
    _style(ax, f"Efficient frontier from {len(sims):,} random portfolios")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def weights_chart(sim_weights, exact_weights, title):
    """Compare the simulated and exact weights of one portfolio, asset by asset."""
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(sim_weights))
    width = 0.38
    ax.bar(x - width / 2 - 0.01, sim_weights.values, width, color=BLUE, label="Simulated (best random)")
    ax.bar(x + width / 2 + 0.01, exact_weights.values, width, color=ORANGE, label="Exact (SciPy optimizer)")
    for xi, v in zip(x, sim_weights.values):
        ax.annotate(f"{v:.0%}", (xi - width / 2, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT)
    for xi, v in zip(x, exact_weights.values):
        ax.annotate(f"{v:.0%}", (xi + width / 2, v), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT)
    ax.set_xticks(x, sim_weights.index)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    _style(ax, title)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig
