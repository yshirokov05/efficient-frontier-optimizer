"""Interactive version of the optimizer. Run it with:
    streamlit run app.py
"""
from datetime import date

import streamlit as st

from frontier import analysis, charts
from frontier.data import demo_prices, load_prices

st.set_page_config(page_title="Efficient Frontier Optimizer", layout="wide")
st.title("Efficient Frontier Optimizer")
st.caption("Simulate thousands of random portfolios, plot return against risk, and find the mix with the best Sharpe ratio.")

with st.sidebar:
    st.header("Settings")
    tickers_text = st.text_input("Assets (comma separated)", "AAPL, MSFT, JPM, XOM, JNJ, GLD, TLT")
    start = st.date_input("Start date", date(2019, 1, 1))
    n = st.select_slider("Random portfolios", [1_000, 5_000, 10_000, 25_000, 50_000], value=10_000)
    rf = st.slider("Risk-free rate (yearly)", 0.0, 0.08, 0.04, 0.0025, format="%.4f")
    seed = st.number_input("Random seed", value=42, step=1)
    demo = st.checkbox("Use simulated demo prices (offline)", value=False)

tickers = [t.strip().upper() for t in tickers_text.split(",") if t.strip()]
if len(tickers) < 2:
    st.warning("Enter at least two assets.")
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
    st.error(f"Could not load prices: {err}")
    st.stop()
if demo:
    st.info("Showing SIMULATED prices, not real market data.")

res = get_result(prices, n, rf, seed)
summary = res.summary()

best = summary.loc["Max Sharpe (exact)"]
c1, c2, c3 = st.columns(3)
c1.metric("Max Sharpe ratio (exact)", f"{best['Sharpe']:.2f}",
          f"{summary.loc['Max Sharpe (simulated)', 'Sharpe'] - best['Sharpe']:+.3f} for best random", delta_color="off")
c2.metric("Its expected return", f"{best['Return']:.1%}")
c3.metric("Its volatility", f"{best['Volatility']:.1%}")

st.pyplot(charts.frontier_chart(res.sims, res.mu, res.cov, res.frontier, res.best_sim, res.min_sim,
                                res.exact_sharpe_w, res.exact_minvol_w, res.risk_free), clear_figure=True)

left, right = st.columns(2)
with left:
    st.pyplot(charts.weights_chart(res.best_sim[res.mu.index], res.exact_sharpe_w,
                                   "Max Sharpe weights"), clear_figure=True)
with right:
    st.pyplot(charts.weights_chart(res.min_sim[res.mu.index], res.exact_minvol_w,
                                   "Min volatility weights"), clear_figure=True)

st.subheader("The four portfolios")
fmt = {c: "{:.1%}" for c in summary.columns}
fmt["Sharpe"] = "{:.2f}"
st.dataframe(summary.style.format(fmt), width="stretch")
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
