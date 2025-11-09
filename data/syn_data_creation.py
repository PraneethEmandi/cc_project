import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# --- 1. Define Constants ---
NUM_DAYS = 22
HOURS_PER_DAY = 24
TOTAL_HOURS = NUM_DAYS * HOURS_PER_DAY

# --- 2. Define Traffic Profile based on Figure 5(d) ---
# We model the 24-hour cycle as a cosine wave.
# -cos(x) starts low, goes high, and ends low, which matches the daily pattern.
daily_cycle_shape = ( -np.cos(np.linspace(0, 2 * np.pi, HOURS_PER_DAY)) + 1 ) / 2

# --- 3. Define Min/Max traffic demands from the paper's graph ---
# These values are approximated from the "Actual" traffic plots in Figure 5(d)
EMBB_MIN_DEMAND = 3000  # Approx. trough for eMBB
EMBB_MAX_DEMAND = 4650  # Approx. peak for eMBB
EMBB_RANGE = EMBB_MAX_DEMAND - EMBB_MIN_DEMAND

URLLC_MIN_DEMAND = 1000 # Approx. trough for URLLC
URLLC_MAX_DEMAND = 1600 # Approx. peak for URLLC
URLLC_RANGE = URLLC_MAX_DEMAND - URLLC_MIN_DEMAND

# --- 4. Scale the base cycle for each traffic type ---
base_cycle_embb = (daily_cycle_shape * EMBB_RANGE) + EMBB_MIN_DEMAND
base_cycle_urllc = (daily_cycle_shape * URLLC_RANGE) + URLLC_MIN_DEMAND

# --- 5. Tile the 24-hour cycle for all 22 days ---
embb_traffic = np.tile(base_cycle_embb, NUM_DAYS)
urllc_traffic = np.tile(base_cycle_urllc, NUM_DAYS)

# --- 6. Add realistic noise ---
# Real-world data is not a perfect wave. We add some random "noise".
# The 'scale' (standard deviation) determines how "noisy" the data is.
embb_noise = np.random.normal(loc=0, scale=50, size=TOTAL_HOURS)
urllc_noise = np.random.normal(loc=0, scale=20, size=TOTAL_HOURS)

final_embb = embb_traffic + embb_noise
final_urllc = urllc_traffic + urllc_noise

# Ensure traffic doesn't go below a reasonable minimum
final_embb[final_embb < 0] = 0
final_urllc[final_urllc < 0] = 0

# --- 7. Create the final DataFrame ---
# Create a timestamp index for the 22-day period
timestamps = pd.date_range(start='2025-01-01', periods=TOTAL_HOURS, freq='H')

# Create the DataFrame
synthetic_dataset = pd.DataFrame({
    'timestamp': timestamps,
    'embb_demand': final_embb.astype(int),
    'urllc_demand': final_urllc.astype(int)
})

# --- 8. Save and Display ---
# Save to a CSV file to be used by your LSTM
synthetic_dataset.to_csv('synthetic_traffic_data.csv', index=False)

print("--- Synthetic Dataset Generated (first 10 rows) ---")
print(synthetic_dataset.head(10))

print(f"\nTotal hours generated: {len(synthetic_dataset)}")
print(f"Saved to 'synthetic_traffic_data.csv'")

# --- 9. (Optional) Plot the first few days to verify ---
plt.figure(figsize=(15, 6))
plt.plot(synthetic_dataset['timestamp'].head(HOURS_PER_DAY * 3), 
         synthetic_dataset['embb_demand'].head(HOURS_PER_DAY * 3), 
         label='Synthetic eMBB Demand')
plt.plot(synthetic_dataset['timestamp'].head(HOURS_PER_DAY * 3), 
         synthetic_dataset['urllc_demand'].head(HOURS_PER_DAY * 3), 
         label='Synthetic URLLC Demand', linestyle='--')
plt.title('Synthetic Traffic (First 3 Days)')
plt.xlabel('Time')
plt.ylabel('Traffic (Mbps)')
plt.legend()
plt.grid(True)
plt.show()