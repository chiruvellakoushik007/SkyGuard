
import pandas as pd
import numpy as np
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"

OUTPUT_DIR.mkdir(exist_ok=True)

# Load datasets
train_path = DATA_DIR / "weather_train.csv"
test_path = DATA_DIR / "weather_test.csv"

train_df = pd.read_csv(train_path)
test_df = pd.read_csv(test_path)

print("Datasets loaded successfully!")
print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)

# Select required columns
features = [
    "Formatted Date",
    "Temperature (C)",
    "Pressure (millibars)",
    "Humidity"
]

train_df = train_df[features].copy()
test_df = test_df[features].copy()

# Convert date
for df in [train_df, test_df]:
    df["Formatted Date"] = pd.to_datetime(
        df["Formatted Date"],
        utc=True,
        errors="coerce"
    )

# Convert sensor measurements to numeric
sensor_columns = [
    "Temperature (C)",
    "Pressure (millibars)",
    "Humidity"
]

for df in [train_df, test_df]:
    for col in sensor_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Remove missing and invalid dates
train_df = train_df.dropna(
    subset=["Formatted Date"] + sensor_columns
)

test_df = test_df.dropna(
    subset=["Formatted Date"] + sensor_columns
)

# Remove duplicate records
train_df = train_df.drop_duplicates()
test_df = test_df.drop_duplicates()

# Sort by date
train_df = train_df.sort_values("Formatted Date")
test_df = test_df.sort_values("Formatted Date")

# Save processed datasets
train_df.to_csv(
    OUTPUT_DIR / "weather_train_clean.csv",
    index=False
)

test_df.to_csv(
    OUTPUT_DIR / "weather_test_clean.csv",
    index=False
)

print("\nPreprocessing completed!")
print("Clean training shape:", train_df.shape)
print("Clean testing shape:", test_df.shape)

print("\nTraining sample:")
print(train_df.head())

print("\nTesting sample:")
print(test_df.head())
