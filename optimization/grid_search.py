import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from itertools import product
from tqdm import tqdm

from backtest_main import run_backtest, generate_mock_data


def run_optimization():
    """
    Performs a grid search over strategy parameters to find the optimal set.
    """
    # 1. --- Define Parameter Grid ---
    # As per the prompt, we'll test multipliers for the hedging band and
    # different entry thresholds for the volatility edge.
    param_grid = {
        'hedge_bandwidth_multipliers': [0.5, 1.0, 2.0, 3.0],
        'entry_vol_edge': [0.0, 0.02, 0.05]
    }

    # 2. --- Prepare Data ---
    # Generate a larger dataset once to slice for the backtest period.
    print("Generating market data for optimization...")
    full_market_data = generate_mock_data(days=365 * 4) # Generate 4 years of data
    # Use data for a specific year (e.g., 2022) for faster optimization runs.
    # Note: The backtest itself needs ~1 year of prior data for GARCH, so we slice from 2021.
    optimization_data = full_market_data['2021-01-01':'2022-12-31']

    # 3. --- Run Grid Search ---
    results = []
    # Create all combinations of parameters
    param_combinations = list(product(param_grid['hedge_bandwidth_multipliers'], param_grid['entry_vol_edge']))

    print(f"Starting grid search for {len(param_combinations)} parameter combinations...")
    for mult, edge in tqdm(param_combinations, desc="Optimizing Parameters"):
        final_nlv, sharpe_ratio = run_backtest(
            market_data=optimization_data,
            entry_threshold_vol=edge,
            hedge_bandwidth_multiplier=mult
        )
        results.append({'multiplier': mult, 'edge': edge, 'sharpe_ratio': sharpe_ratio})

    # 4. --- Analyze and Visualize Results ---
    results_df = pd.DataFrame(results)

    # Pivot the results to create a heatmap
    heatmap_data = results_df.pivot(index='multiplier', columns='edge', values='sharpe_ratio')

    print("\n--- Optimization Results ---")
    print(heatmap_data)

    plt.figure(figsize=(10, 7))
    sns.heatmap(heatmap_data, annot=True, fmt=".2f", cmap="viridis")
    plt.title("Sharpe Ratio by Strategy Parameters")
    plt.xlabel("Entry Volatility Edge")
    plt.ylabel("Hedge Bandwidth Multiplier")
    plt.show()


if __name__ == '__main__':
    run_optimization()