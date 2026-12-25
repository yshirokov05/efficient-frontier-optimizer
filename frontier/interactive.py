"""Interactive charts for the Streamlit app, built with Altair (it ships with
Streamlit, so there's nothing extra to install). Hover a dot to read its numbers.
make_charts.py still uses the matplotlib versions in charts.py for the README images."""
import altair as alt
import numpy as np
import pandas as pd

from .portfolio import portfolio_performance

INK, SLATE, MIST = "#172033", "#5B6578", "#C9D0DB"
MAX_DOTS = 4_000  # the browser only needs a sample of the cloud to show its shape


def frontier_chart(res, accent, min_vol_color="#3355B5"):
    """Every random portfolio as a dot (darker = better Sharpe), the exact frontier,
    the capital market line, the two optimal portfolios and each single asset."""
    sims = res.sims[["Volatility", "Return", "Sharpe"]]
    if len(sims) > MAX_DOTS:
        sims = sims.sample(MAX_DOTS, random_state=0)
    pct = alt.Axis(format=".0%", tickCount=8)
    x = alt.X("Volatility:Q", title="Volatility (yearly)", axis=pct, scale=alt.Scale(zero=True))
    y = alt.Y("Return:Q", title="Expected return (yearly)", axis=pct, scale=alt.Scale(zero=False))

    cloud = alt.Chart(sims).mark_circle(size=14, opacity=0.75).encode(
        x=x, y=y,
        color=alt.Color("Sharpe:Q", scale=alt.Scale(range=["#E3E7EE", accent]),
                        legend=alt.Legend(title="Sharpe ratio", orient="right", gradientLength=180)),
        tooltip=[alt.Tooltip("Return:Q", format=".1%"), alt.Tooltip("Volatility:Q", format=".1%"),
                 alt.Tooltip("Sharpe:Q", format=".2f")])

    frontier = alt.Chart(res.frontier).mark_line(color=INK, strokeWidth=2.5).encode(x=x, y=y)

    r_t, v_t = portfolio_performance(res.exact_sharpe_w.values, res.mu, res.cov)
    xs = np.linspace(0, float(res.sims["Volatility"].max()), 2)
    cml = alt.Chart(pd.DataFrame({"Volatility": xs, "Return": res.risk_free + (r_t - res.risk_free) / v_t * xs})
                    ).mark_line(color=SLATE, strokeDash=[5, 4], strokeWidth=1.2).encode(x=x, y=y)

    vols = np.sqrt(np.diag(res.cov))
    assets = pd.DataFrame({"Asset": res.mu.index, "Volatility": vols, "Return": res.mu.values})
    asset_dots = alt.Chart(assets).mark_point(shape="diamond", filled=True, size=70, color=SLATE).encode(
        x=x, y=y, tooltip=["Asset", alt.Tooltip("Return:Q", format=".1%"), alt.Tooltip("Volatility:Q", format=".1%")])
    asset_names = alt.Chart(assets).mark_text(align="left", dx=8, dy=-2, fontSize=11, color=INK).encode(
        x=x, y=y, text="Asset")

    picks = []
    for name, w, color in [("Max Sharpe", res.exact_sharpe_w, accent), ("Min volatility", res.exact_minvol_w, min_vol_color)]:
        r, v = portfolio_performance(w.values, res.mu, res.cov)
        picks.append({"Portfolio": name, "Volatility": v, "Return": r, "Sharpe": (r - res.risk_free) / v, "color": color})
    picks = pd.DataFrame(picks)
    stars = alt.Chart(picks).mark_point(shape="circle", filled=True, size=220, stroke="white", strokeWidth=2).encode(
        x=x, y=y, color=alt.Color("color:N", scale=None),
        tooltip=["Portfolio", alt.Tooltip("Return:Q", format=".1%"), alt.Tooltip("Volatility:Q", format=".1%"),
                 alt.Tooltip("Sharpe:Q", format=".2f")])
    star_names = alt.Chart(picks).mark_text(align="right", dx=-12, fontSize=12, fontWeight=600).encode(
        x=x, y=y, text="Portfolio", color=alt.Color("color:N", scale=None))

    return (alt.layer(cloud, cml, frontier, asset_dots, asset_names, stars, star_names)
            .properties(height=520, padding={"left": 8, "top": 8, "right": 8, "bottom": 4}))


def weights_chart(sim_weights, exact_weights, accent):
    """Exact optimizer weights as bars, the best random portfolio's weights as tick marks,
    so you can see how close plain simulation got."""
    data = pd.DataFrame({"Asset": exact_weights.index, "Exact": exact_weights.values,
                         "Best random": sim_weights[exact_weights.index].values.astype(float)})
    data["label_at"] = data[["Exact", "Best random"]].max(axis=1)  # print past the tick, not on it
    order = list(data.sort_values("Exact", ascending=False)["Asset"])
    y = alt.Y("Asset:N", sort=order, title=None, axis=alt.Axis(ticks=False, domain=False, labelFontSize=12))
    x_scale = alt.Scale(domain=[0, max(0.05, float(data[["Exact", "Best random"]].max().max())) * 1.18])
    bars = alt.Chart(data).mark_bar(color=accent, height=16, cornerRadiusEnd=3).encode(
        y=y, x=alt.X("Exact:Q", title=None, axis=alt.Axis(format=".0%"), scale=x_scale),
        tooltip=["Asset", alt.Tooltip("Exact:Q", format=".1%"), alt.Tooltip("Best random:Q", format=".1%")])
    labels = alt.Chart(data).mark_text(align="left", dx=8, fontSize=12, color=INK).encode(
        y=y, x="label_at:Q", text=alt.Text("Exact:Q", format=".0%"))
    ticks = alt.Chart(data).mark_tick(color=INK, thickness=2, size=24).encode(y=y, x="Best random:Q")
    return alt.layer(bars, ticks, labels).properties(height=30 * len(data) + 16)
