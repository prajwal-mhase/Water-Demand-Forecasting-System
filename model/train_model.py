import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import pickle
import os

# Load dataset
file_path = os.path.join("..", "data", "cleaned_global_water_consumption.csv")
df = pd.read_csv(file_path)

# Rename columns
df.rename(columns={
    'Year': 'date',
    'Total Water Consumption (Billion Cubic Meters)': 'consumption'
}, inplace=True)

# 🔥 Select ONE country (change if needed)
country_name = "Argentina"
df = df[df['Country'] == country_name]

# Convert year → datetime
df['date'] = pd.to_datetime(df['date'], format='%Y')

# Sort & index
df.sort_values('date', inplace=True)
df.set_index('date', inplace=True)

# Keep only target column
df = df[['consumption']]

# Fill missing values
df = df.ffill()
# Convert to numpy
data = df.values

# Normalize
scaler = MinMaxScaler()
data_scaled = scaler.fit_transform(data)

# Create dataset
def create_dataset(data, time_step=5):
    X, y = [], []
    for i in range(len(data) - time_step):
        X.append(data[i:i+time_step])
        y.append(data[i+time_step])
    return np.array(X), np.array(y)

time_step = 5
X, y = create_dataset(data_scaled, time_step)

# Build model
model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(time_step, 1)),
    LSTM(32),
    Dense(1)
])

model.compile(optimizer='adam', loss='mse')

# Train
model.fit(X, y, epochs=20, batch_size=8)

# Save model
model.save("water_model.keras")
# Save scaler
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("✅ Model trained and saved successfully!")