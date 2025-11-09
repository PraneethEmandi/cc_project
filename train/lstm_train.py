import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.optimizers import Nadam
import os
import joblib

# --- 1. Define Model Parameters ---
SEQUENCE_LENGTH = 24 # Use last 24 hours of data to predict the next 1 hour
BATCH_SIZE = 32      # Optimal batch size from paper (Fig 5c)
EPOCHS = 50          # Number of times to train on the full dataset

# --- 2. Helper Function to Create Time-Series Sequences ---
def create_sequences(data, seq_length):
    """
    Converts a 1D array of time-series data into a 2D array of
    [sequences, target_value] pairs.
    """
    xs, ys = [], []
    for i in range(len(data) - seq_length):
        # x = the last 'seq_length' hours
        x = data[i:(i + seq_length)]
        # y = the next hour
        y = data[i + seq_length]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

# --- 3. Function to Build the LSTM Model (Algorithm 3) ---
def build_lstm_model(seq_length):
    """
    Builds and compiles the LSTM model using the paper's optimal settings.
    """
    model = Sequential()
    
    # Add an LSTM layer. 50 units is a good starting point.
    # We must use 'relu' activation as specified in Fig 5b.
    model.add(LSTM(50,
                   activation='relu',  # Optimal activation from paper (Fig 5b)
                   input_shape=(seq_length, 1)))
    
    # Add a standard output layer to predict the single next value
    model.add(Dense(1))
    
    # Compile the model using the paper's optimal optimizer and loss
    model.compile(
        optimizer='nadam',  # Optimal optimizer from paper (Fig 5a)
        loss='mean_absolute_error' # Loss function from paper (Algorithm 3, line 11)
    )
    
    return model

# --- 4. Main Training Function ---
def train_models():
    # Create directories if they don't exist
    os.makedirs('models', exist_ok=True)
    os.makedirs('train', exist_ok=True)

    # Load the synthetic dataset
    try:
        df = pd.read_csv('data/synthetic_traffic_data.csv')
    except FileNotFoundError:
        print("Error: 'data/synthetic_traffic_data.csv' not found.")
        print("Please run the data/syn_data_creation.py script first.")
        return
        
    print("Loaded data/synthetic_traffic_data.csv")

    # --- Train eMBB Model ---
    print("\n--- Processing eMBB ---")
    
    # A. Preprocess eMBB data
    scaler_embb = MinMaxScaler(feature_range=(0, 1))
    embb_scaled = scaler_embb.fit_transform(df[['embb_demand']])
    
    # B. Save the scaler
    joblib.dump(scaler_embb, 'train/scaler_embb.joblib')
    print("Saved eMBB scaler to 'train/scaler_embb.joblib'")

    # C. Create sequences
    X_embb, y_embb = create_sequences(embb_scaled, SEQUENCE_LENGTH)
    
    # D. Build model
    model_embb = build_lstm_model(SEQUENCE_LENGTH)
    print(model_embb.summary())
    
    # E. Train model
    print("Training eMBB predictor...")
    model_embb.fit(X_embb, y_embb,
                   batch_size=BATCH_SIZE, # From paper
                   epochs=EPOCHS,
                   validation_split=0.1, # Use 10% of data for validation
                   verbose=1)
                   
    # F. Save model
    model_embb.save('models/embb_predictor.keras')
    print("Saved eMBB model to 'models/embb_predictor.keras'")

    # --- Train URLLC Model ---
    print("\n--- Processing URLLC ---")
    
    # A. Preprocess URLLC data
    scaler_urllc = MinMaxScaler(feature_range=(0, 1))
    urllc_scaled = scaler_urllc.fit_transform(df[['urllc_demand']])
    
    # B. Save the scaler
    joblib.dump(scaler_urllc, 'train/scaler_urllc.joblib')
    print("Saved URLLC scaler to 'train/scaler_urllc.joblib'")

    # C. Create sequences
    X_urllc, y_urllc = create_sequences(urllc_scaled, SEQUENCE_LENGTH)
    
    # D. Build model
    model_urllc = build_lstm_model(SEQUENCE_LENGTH)
    print(model_urllc.summary())
    
    # E. Train model
    print("Training URLLC predictor...")
    model_urllc.fit(X_urllc, y_urllc,
                    batch_size=BATCH_SIZE, # From paper
                    epochs=EPOCHS,
                    validation_split=0.1,
                    verbose=1)
                    
    # F. Save model
    model_urllc.save('models/urllc_predictor.keras')
    print("Saved URLLC model to 'models/urllc_predictor.keras'")

    print("\n✅ All models and scalers trained and saved!")

# --- Run the training ---
if __name__ == "__main__":
    train_models()