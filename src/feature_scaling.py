
# ==========================================
# SKYGUARD - FEATURE SCALING
# ==========================================

import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# ==========================================
# 1. LOAD CLEANED DATASETS
# ==========================================

train_df = pd.read_csv(
    OUTPUT_DIR / "weather_train_clean.csv"
)

test_df = pd.read_csv(
    OUTPUT_DIR / "weather_test_clean.csv"
)

print("Cleaned datasets loaded successfully!")

# ==========================================
# 2. SELECT SENSOR FEATURES
# ==========================================

features = [
    "Temperature (C)",
    "Pressure (millibars)",
    "Humidity"
]

X_train = train_df[features].copy()
X_test = test_df[features].copy()

print("\nTraining features:", X_train.shape)
print("Testing features:", X_test.shape)

# ==========================================
# 3. INITIALIZE STANDARD SCALER
# ==========================================

scaler = StandardScaler()

# Fit ONLY on training data
X_train_scaled = scaler.fit_transform(X_train)

# Apply the same scaler to testing data
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrames
X_train_scaled = pd.DataFrame(
    X_train_scaled,
    columns=features
)

X_test_scaled = pd.DataFrame(
    X_test_scaled,
    columns=features
)

print("\nFeature scaling completed!")

# ==========================================
# 4. DISPLAY SCALED DATA
# ==========================================

print("\nScaled Training Data:")
print(X_train_scaled.head(10))

print("\nScaled Testing Data:")
print(X_test_scaled.head(10))

# ==========================================
# 5. VERIFY SCALING
# ==========================================

print("\nTraining Feature Means:")
print(X_train_scaled.mean())

print("\nTraining Feature Standard Deviations:")
print(X_train_scaled.std(ddof=0))

# ==========================================
# 6. SAVE SCALED DATASETS
# ==========================================

X_train_scaled.to_csv(
    OUTPUT_DIR / "SkyGuard_Train_Scaled.csv",
    index=False
)

X_test_scaled.to_csv(
    OUTPUT_DIR / "SkyGuard_Test_Scaled.csv",
    index=False
)

# ==========================================
# 7. SAVE SCALER MODEL
# ==========================================

joblib.dump(
    scaler,
    MODEL_DIR / "SkyGuard_Scaler.pkl"
)

print("\n================================")
print("SKYGUARD FEATURE SCALING DONE!")
print("================================")

print("Scaled training data saved!")
print("Scaled testing data saved!")
print("Scaler saved successfully!")
