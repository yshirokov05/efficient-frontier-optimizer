"""Interactive version of the optimizer. Run it with:
    streamlit run app.py
"""
from datetime import date

import streamlit as st

import ui
from frontier import analysis, interactive
from frontier.data import demo_prices, load_prices

ACCENT, MIN_VOL = "#0B7A6C", "#3355B5"
ui.setup("frontier", accent=ACCENT)

with st.sidebar:
    st.header("Settings")
    tickers_text = st.text_input("Assets (comma separated)", "AAPL, MSFT, JPM, XOM, JNJ, GLD, TLT")
    start = st.date_input("Start date", date(2019, 1, 1))
    n = st.select_slider("Random portfolios", [1_000, 5_000, 10_000, 25_000, 50_000], value=10_000)
    rf = st.slider("Risk-free rate (yearly)", 0.0, 0.08, 0.04, 0.0025, format="%.4f",
                   help="What cash would pay. The Sharpe ratio only counts the return above this.")
    seed = st.number_input("Random seed", value=42, step=1)
    demo = st.toggle("Use simulated demo prices", value=False,
                     help="Works offline. These are made-up prices, not market data.")
ui.sidebar_footer("frontier")

tickers = [t.strip().upper() for t in tickers_text.split(",") if t.strip()]
if len(tickers) < 2:
    st.info("Add at least two assets in the sidebar. A portfolio needs something to mix.")
    st.stop()


@st.cache_data(show_spinner="Downloading prices...")
def get_prices(tickers, start, demo):
    if demo:
        return demo_prices(list(tickers), start=str(start))
    return load_prices(list(tickers), start=str(start))


@st.cache_data(show_spinner="Simulating portfolios and running the optimizer...")
def get_result(prices, n, rf, seed):
    return analysis.run(prices, n, rf, int(seed))


try:
    prices = get_prices(tuple(tickers), start, demo)
except Exception as err:
    st.error(f"Couldn't load prices: {err}. Check the tickers, or turn on demo prices in the sidebar.")
    st.stop()

res = get_result(prices, n, rf, seed)
summary = res.summary()
best = summary.loc["Max Sharpe (exact)"]
safest = summary.loc["Min volatility (exact)"]
gap = best["Sharpe"] - summary.loc["Max Sharpe (simulated)", "Sharpe"]

# The answer first: the best mix, in words.
weights = res.exact_sharpe_w.sort_values(ascending=False)
held = weights[weights >= 0.01]
top = held.head(3)
parts = [ui.bold(f"{w:.0%} {name}") for name, w in top.items()]
if len(held) > 3:
    parts.append(f"{len(held) - 3} smaller holding{'s' if len(held) > 4 else ''}")
mix = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
ui.answer(
    f"Of these {len(tickers)} assets, the mix with the most return for its risk is {mix}. "
    f"It returned {ui.bold(format(best['Return'], '.1%'))} a year on average, "
    f"with {best['Volatility']:.1%} volatility.",
    note=("Simulated demo prices, not real market data." if demo else
          f"Based on {prices.index[0]:%b %Y} to {prices.index[-1]:%b %Y}. Past returns, not a forecast."))

c1, c2, c3, c4 = st.columns(4)
c1.metric("Max Sharpe ratio", f"{best['Sharpe']:.2f}", border=True,
          help="Found exactly by SciPy's optimizer.")
c2.metric("Best random mix", f"{summary.loc['Max Sharpe (simulated)', 'Sharpe']:.2f}",
          f"{-gap:+.3f} vs exact", delta_color="off", delta_arrow="off", border=True,
          help=f"The best Sharpe among {n:,} random mixes. Close to the exact answer means the simulation works.")
c3.metric("Lowest-risk mix: volatility", f"{safest['Volatility']:.1%}", border=True)
c4.metric("Lowest-risk mix: return", f"{safest['Return']:.1%}", border=True)

with st.container(border=True):
    st.subheader("Return against risk")
    ui.note(f"{n:,} random portfolios (a sample of up to 4,000 is drawn). Darker dots earn more per unit of risk. "
            "The black curve is the efficient frontier; nothing sits above it.")
    st.altair_chart(interactive.frontier_chart(res, ACCENT, MIN_VOL))

left, right = st.columns(2)
with left, st.container(border=True):
    st.subheader("Max Sharpe weights")
    ui.note("Bars: exact optimizer. Black ticks: best random portfolio.")
    st.altair_chart(interactive.weights_chart(res.best_sim, res.exact_sharpe_w, ACCENT))
with right, st.container(border=True):
    st.subheader("Min volatility weights")
    ui.note("Bars: exact optimizer. Black ticks: best random portfolio.")
    st.altair_chart(interactive.weights_chart(res.min_sim, res.exact_minvol_w, MIN_VOL))

st.subheader("The four portfolios side by side")
config = {c: st.column_config.NumberColumn(format="percent") for c in summary.columns}
config["Sharpe"] = st.column_config.NumberColumn(format="%.2f")
st.dataframe(summary, width="stretch", column_config=config)
st.caption(f"{prices.index[0].date()} to {prices.index[-1].date()}. Long-only: no shorting, weights add up to 100%.")

with st.expander("How it works"):
    st.markdown(
        """
- From daily returns, estimate each asset's **average yearly return** and the
  **covariance matrix** (how much the assets move together).
- Draw thousands of random weight mixes that add up to 100%. For each one,
  return = weights · returns and volatility = sqrt(weights · covariance · weights).
- **Sharpe ratio** = (return − risk-free rate) ÷ volatility. The random portfolio with
  the highest Sharpe is the simulated answer.
- SciPy's optimizer then solves the same problem exactly, which checks the simulation
  and traces the **efficient frontier**: the lowest risk possible for each level of return.
"""
    )
