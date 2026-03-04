import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from models import black_scholes, binomial_tree, monte_carlo, calculate_greeks

# set up application layout
st.title("Options Pricing and Analytics Dashboard")
st.write("Compare derivatives pricing mechanics across Black-Scholes, Binomial Tree, and Monte Carlo models.")

# sidebar for input parameters
st.sidebar.header("Market Parameters")
s = st.sidebar.number_input("Spot Price (S)", min_value=1.0, value=100.0)
k = st.sidebar.number_input("Strike Price (K)", min_value=1.0, value=100.0)
t = st.sidebar.number_input("Time to Maturity (Years)", min_value=0.01, value=1.0)
r = st.sidebar.number_input("Risk-Free Rate (r)", value=0.05, format="%.4f")
sigma = st.sidebar.number_input("Volatility (sigma)", min_value=0.01, value=0.20, format="%.4f")
option_type = st.sidebar.selectbox("Option Type", ["call", "put"])

st.sidebar.header("Model Parameters")
steps = st.sidebar.slider("Binomial Steps", min_value=10, max_value=1000, value=100)
iterations = st.sidebar.number_input("Monte Carlo Iterations", min_value=1000, value=10000)

# calculate prices
bs_price = black_scholes(s, k, t, r, sigma, option_type)
bt_price = binomial_tree(s, k, t, r, sigma, steps, option_type)
mc_price = monte_carlo(s, k, t, r, sigma, iterations, option_type)

# display pricing comparison
st.header("1. Pricing Comparison")
results = {
    "Pricing Model": ["Black-Scholes", "Binomial Tree", "Monte Carlo"],
    "Calculated Price": [f"${bs_price:.4f}", f"${bt_price:.4f}", f"${mc_price:.4f}"]
}
st.table(pd.DataFrame(results))

# calculate and display greeks
st.header("2. Option Sensitivities (Greeks)")
st.write("Calculated numerically via finite difference method.")
greeks = calculate_greeks(s, k, t, r, sigma, option_type)
greeks_df = pd.DataFrame([greeks])
st.table(greeks_df)

# visualize option price vs spot price
st.header("3. Visualization: Price vs Spot")
spot_range = np.linspace(s * 0.5, s * 1.5, 50)
prices = [black_scholes(spot, k, t, r, sigma, option_type) for spot in spot_range]

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(spot_range, prices, label=f"{option_type.capitalize()} Price Curve", color="blue")
ax.axvline(k, color='red', linestyle='dashed', label='Strike Price')
ax.set_xlabel("Spot Price")
ax.set_ylabel("Option Price")
ax.set_title("Option Value relative to Underlying Asset Price")
ax.grid(True, alpha=0.3)
ax.legend()
st.pyplot(fig)