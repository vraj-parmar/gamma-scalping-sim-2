import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(layout="wide")

st.title("Gamma Scalping Backtest & PnL Attribution")

# --- Load Data ---
try:
    results_df = pd.read_csv("backtest_results.csv", index_col='date', parse_dates=True)
except FileNotFoundError:
    st.error("Backtest results file not found. Please run `python backtest_main.py` first.")
    st.stop()

# --- Main NLV Chart ---
st.header("Net Liquidation Value (NLV) Over Time")
st.line_chart(results_df['nlv'])

# --- PnL Attribution Chart ---
st.header("Daily PnL Attribution (The Truth Teller)")

# Select the PnL columns for the stacked bar chart
pnl_cols = ['delta_pnl', 'gamma_pnl', 'theta_pnl', 'vega_pnl', 'stock_pnl', 'cost_pnl']
pnl_df = results_df[pnl_cols].copy()

# Calculate the total theoretical PnL for comparison
pnl_df['theoretical_total'] = pnl_df.sum(axis=1)

# Calculate actual daily PnL from NLV changes
pnl_df['actual_total'] = results_df['nlv'].diff()

st.info(
    "This chart decomposes the daily change in portfolio value. "
    "**Gamma PnL** (what we want to capture) should ideally offset **Theta PnL** (time decay) and **Cost PnL**."
)

# Create the stacked bar chart using Plotly for better interactivity
fig = px.bar(pnl_df, y=pnl_cols, title="Daily PnL Components", barmode='relative')
fig.add_scatter(y=pnl_df['actual_total'], mode='lines', name='Actual Daily PnL', line=dict(color='black', width=2, dash='dash'))

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="PnL ($)",
    legend_title="PnL Component"
)
st.plotly_chart(fig, use_container_width=True)