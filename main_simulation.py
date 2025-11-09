import pandas as pd
import numpy as np
from tensorflow.keras.models import load_model
import joblib
from pymoo.optimize import minimize
from pymoo.algorithms.moo.nsga2 import NSGA2

# --- Import Custom Modules ---
from admissionControl import rev_max_allocation, max_min_fairness_allocation, round_robin_allocation
from priceOptimizer import get_nsga2_optimal_prices, get_heuristic_prices
from morl_main import get_morl_prices, CAPACITY_CONFIG, DATA_PATH
import os

# --- Step 1: Initialize Simulation ---

print("--- Step 1: Initializing Simulation ---")

# --- Load Models and Scalers ---
try:
    model_embb = load_model('models/embb_predictor.keras')
    model_urllc = load_model('models/urllc_predictor.keras')
    print("LSTM models loaded successfully.")
except Exception as e:
    print(f"Error loading models: {e}")
    print("Please ensure 'embb_predictor.keras' and 'urllc_predictor.keras' are in the 'models/' directory.")
    exit()

try:
    # We assume the scalers were saved during training in the 'train/' folder
    scaler_embb = joblib.load('train/scaler_embb.joblib')
    scaler_urllc = joblib.load('train/scaler_urllc.joblib')
    print("Scalers loaded successfully.")
except Exception as e:
    print(f"Error loading scalers: {e}")
    print("Please ensure 'scaler_embb.joblib' and 'scaler_urllc.joblib' are in the 'train/' directory.")
    exit()

# --- Load Data ---
try:
    df = pd.read_csv('data/synthetic_traffic_data.csv')
    print("Traffic data loaded successfully.")
except FileNotFoundError:
    print("Error: 'data/synthetic_traffic_data.csv' not found.")
    exit()

# --- Define Parameters ---
TOTAL_CAPACITY = 5100
CAP_LEO = TOTAL_CAPACITY * 0.20
CAP_MEO = TOTAL_CAPACITY * 0.40
CAP_GEO = TOTAL_CAPACITY * 0.40
SEQUENCE_LENGTH = 24  # Same as used in training
SLA_PENALTY_PER_GB = 1.5 # Example penalty for violating URLLC latency requirement

# --- Step 2: Define Pricing Strategies ---

print("\n--- Step 2: Defining Pricing Strategies ---")
# We use the average demand over the dataset to find a robust set of prices for NSGA-II
avg_demand_embb = df['embb_demand'].mean()
avg_demand_urllc = df['urllc_demand'].mean()

# Run MORL training to get the learned price policy
print("\n--- Training MORL Agents ---")
morl_prices_by_hour = get_morl_prices()
print("--- MORL Training Complete ---")


pricing_strategies = {
    "NSGA-II": get_nsga2_optimal_prices(CAP_GEO, CAP_MEO, CAP_LEO, avg_demand_embb, avg_demand_urllc),
    "Heuristic": get_heuristic_prices(),
    "MORL": morl_prices_by_hour # This is a dictionary of prices, not a single array
}

print("\nOptimal Prices Determined for NSGA-II:")
nsga2_prices = pricing_strategies["NSGA-II"]
print(f"  InP eMBB: ${nsga2_prices[0]:.2f}, InP URLLC: ${nsga2_prices[1]:.2f}")
print(f"  MVSO eMBB: ${nsga2_prices[2]:.2f}, MVSO URLLC: ${nsga2_prices[3]:.2f}")

print("\nHeuristic Prices:")
heuristic_prices = pricing_strategies["Heuristic"]
print(f"  InP eMBB: ${heuristic_prices[0]:.2f}, InP URLLC: ${heuristic_prices[1]:.2f}")
print(f"  MVSO eMBB: ${heuristic_prices[2]:.2f}, MVSO URLLC: ${heuristic_prices[3]:.2f}")

print("\nMORL prices are learned dynamically for each hour.")




# --- Helper function for prediction ---
def get_lstm_prediction(model, history, scaler, feature_name):
    # Create a DataFrame with the correct feature name
    history_df = pd.DataFrame(history, columns=[feature_name])
    # Scale the data
    scaled_history = scaler.transform(history_df)
    # Reshape for LSTM input (samples, timesteps, features)
    lstm_input = scaled_history.reshape(1, SEQUENCE_LENGTH, 1)
    # Predict
    predicted_scaled = model.predict(lstm_input, verbose=0)
    # Inverse scale the prediction
    predicted_demand = scaler.inverse_transform(predicted_scaled)
    return predicted_demand[0][0]

# --- Step 3 & 4: Run the Main Simulation Loop ---

print("\n--- Step 3 & 4: Running Hourly Simulation for All Algorithms & Pricing Strategies ---")

# This dictionary will hold the final DataFrame for each pricing strategy
results_by_strategy = {}

for strategy_name, price_policy in pricing_strategies.items():
    print(f"\n\n===== Running Simulation for Pricing Strategy: {strategy_name} =====")
    
    results_rev_max = []
    results_max_min = []
    results_rr = []

    for hour in range(SEQUENCE_LENGTH, len(df)):
        
        # Determine the prices for the current hour
        if strategy_name == "MORL":
            current_hour_of_day = hour % 24
            prices = price_policy[current_hour_of_day]
        else:
            prices = price_policy # For NSGA-II and Heuristic, prices are fixed

        # 1. GET HISTORICAL DATA (for prediction)
        history_embb = df['embb_demand'][hour - SEQUENCE_LENGTH : hour]
        history_urllc = df['urllc_demand'][hour - SEQUENCE_LENGTH : hour]
        
        # 2. PREDICT NEXT HOUR'S DEMAND (Not used by AC, but part of the system)
        predicted_embb = get_lstm_prediction(model_embb, history_embb, scaler_embb, 'embb_demand')
        predicted_urllc = get_lstm_prediction(model_urllc, history_urllc, scaler_urllc, 'urllc_demand')

        # 3. GET ACTUAL DEMAND (for the simulation)
        actual_embb_demand = df['embb_demand'][hour]
        actual_urllc_demand = df['urllc_demand'][hour]

        # 4. RUN ADMISSION CONTROL ALGORITHMS
        # print(f"\n--- Hour {hour} ---")
        # print(f"Actual Demand (eMBB/URLLC): {actual_embb_demand:.0f} / {actual_urllc_demand:.0f}")
        
        # A) Rev-Max (Proposed)
        ac_rev_max = rev_max_allocation(CAP_GEO, CAP_MEO, CAP_LEO, actual_embb_demand, actual_urllc_demand)
        
        # B) Max-Min (Benchmark)
        ac_max_min = max_min_fairness_allocation(CAP_GEO, CAP_MEO, CAP_LEO, actual_embb_demand, actual_urllc_demand)
        
        # C) Round Robin (Benchmark)
        ac_rr = round_robin_allocation(CAP_GEO, CAP_MEO, CAP_LEO, actual_embb_demand, actual_urllc_demand)

        # 5. COMPUTE REVENUE & PENALTIES
        def calculate_metrics(ac_result, current_prices):
            inp_rev = (ac_result['embb_alloc'] * current_prices[0]) + (ac_result['urllc_alloc'] * current_prices[1])
            mvso_rev = (ac_result['embb_alloc'] * (current_prices[2] - current_prices[0])) + \
                       (ac_result['urllc_alloc'] * (current_prices[3] - current_prices[1]))
            
            gross_total_rev = inp_rev + mvso_rev

            # Calculate SLA penalties
            penalty = 0
            if 'urllc_on_meo' in ac_result:
                 penalty += ac_result['urllc_on_meo'] * SLA_PENALTY_PER_GB
            if 'urllc_on_geo' in ac_result:
                 penalty += ac_result['urllc_on_geo'] * SLA_PENALTY_PER_GB
            
            net_mvso_rev = mvso_rev - penalty
            net_total_rev = inp_rev + net_mvso_rev
            
            return {
                'inp_revenue': inp_rev,
                'mvso_revenue': mvso_rev,
                'gross_revenue': gross_total_rev,
                'penalty': penalty,
                'net_mvso_revenue': net_mvso_rev,
                'net_revenue': net_total_rev,
                'unmet_demand': ac_result['unmet_demand'],
                'allocated_embb': ac_result['embb_alloc'],
                'allocated_urllc': ac_result['urllc_alloc']
            }

        # 6. STORE HOURLY RESULTS
        results_rev_max.append(calculate_metrics(ac_rev_max, prices))
        results_max_min.append(calculate_metrics(ac_max_min, prices))
        results_rr.append(calculate_metrics(ac_rr, prices))

    # Convert lists to DataFrames and store them
    results_by_strategy[strategy_name] = {
        "Rev-Max (Proposed)": pd.DataFrame(results_rev_max),
        "Max-Min Fairness": pd.DataFrame(results_max_min),
        "Round Robin": pd.DataFrame(results_rr)
    }

# --- Step 5: Analyze and Plot Results ---
print("\n\n--- Step 5: Final Simulation Results ---")

def print_summary(name, df_results):
    gross_revenue = df_results['gross_revenue'].sum()
    net_revenue = df_results['net_revenue'].sum()
    total_unmet = df_results['unmet_demand'].sum()
    total_penalty = df_results['penalty'].sum()
    print(f"\n--- {name} Summary ---")
    print(f"  Gross System Revenue: ${gross_revenue:,.2f}")
    print(f"  Net System Revenue:   ${net_revenue:,.2f}")
    print(f"  Total Unmet Demand:   {total_unmet:,.2f} Mbps")
    print(f"  Total SLA Penalties:  ${total_penalty:,.2f}")

for strategy_name, results_dict in results_by_strategy.items():
    print(f"\n\n{'='*20} RESULTS FOR PRICING STRATEGY: {strategy_name.upper()} {'='*20}")
    for algo_name, df_results in results_dict.items():
        print_summary(algo_name, df_results)

# You can now use results_by_strategy to create plots
import matplotlib.pyplot as plt

os.makedirs('results', exist_ok=True)

# --- Gross Revenue Plots ---
for strategy_name, results_dict in results_by_strategy.items():
    plt.figure(figsize=(12, 6))
    for algo_name, df_results in results_dict.items():
        plt.plot(df_results['gross_revenue'].cumsum(), label=algo_name)
    
    plt.title(f'Cumulative Gross Revenue Over Time ({strategy_name} Pricing)')
    plt.xlabel('Hours')
    plt.ylabel('Cumulative Gross Revenue ($)')
    plt.legend()
    plt.grid(True)
    
    out_path = f'results/cumulative_gross_revenue_{strategy_name}.png'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to {out_path}")

# --- Net Revenue Plots ---
for strategy_name, results_dict in results_by_strategy.items():
    plt.figure(figsize=(12, 6))
    for algo_name, df_results in results_dict.items():
        plt.plot(df_results['net_revenue'].cumsum(), label=algo_name)
    
    plt.title(f'Cumulative Net Revenue Over Time ({strategy_name} Pricing)')
    plt.xlabel('Hours')
    plt.ylabel('Cumulative Net Revenue ($)')
    plt.legend()
    plt.grid(True)
    
    out_path = f'results/cumulative_net_revenue_{strategy_name}.png'
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to {out_path}")
