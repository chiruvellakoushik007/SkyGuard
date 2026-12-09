
# ==========================================
# SKYGUARD - ANOMALY DETECTION
# ==========================================

import pandas as pd
import joblib

from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

# ==========================================
# 1. LOAD TESTING DATA
# ==========================================

X_test = pd.read_csv(
    DATA_DIR / "SkyGuard_Test_Scaled.csv"
)

print("Testing data loaded!")
print("Testing records:", len(X_test))

# ==========================================
# 2. LOAD TRAINED MODELS
# ==========================================

isolation_model = joblib.load(
    MODEL_DIR / "SkyGuard_Isolation_Forest.pkl"
)

lof_model = joblib.load(
    MODEL_DIR / "SkyGuard_LOF.pkl"
)

print("\nModels loaded successfully!")

# ==========================================
# 3. ISOLATION FOREST PREDICTION
# ==========================================

if_predictions = isolation_model.predict(X_test)

# Convert -1 to Anomaly and 1 to Normal
if_status = [
    "Anomaly" if value == -1 else "Normal"
    for value in if_predictions
]

# ==========================================
# 4. LOF PREDICTION
# ==========================================

lof_predictions = lof_model.predict(X_test)

lof_status = [
    "Anomaly" if value == -1 else "Normal"
    for value in lof_predictions
]

# ==========================================
# 5. CREATE RESULTS DATAFRAME
# ==========================================

results = pd.DataFrame({
    "Temperature (C)": X_test["Temperature (C)"],
    "Pressure (millibars)": X_test["Pressure (millibars)"],
    "Humidity": X_test["Humidity"],
    "Isolation_Forest_Prediction": if_predictions,
    "Isolation_Forest_Status": if_status,
    "LOF_Prediction": lof_predictions,
    "LOF_Status": lof_status
})

# ==========================================
# 6. DISPLAY SUMMARY
# ==========================================

print("\nISOLATION FOREST RESULTS")

print("Normal readings:",
      (results["Isolation_Forest_Status"] == "Normal").sum())

print("Anomalies detected:",
      (results["Isolation_Forest_Status"] == "Anomaly").sum())

print("\nLOF RESULTS")

print("Normal readings:",
      (results["LOF_Status"] == "Normal").sum())

print("Anomalies detected:",
      (results["LOF_Status"] == "Anomaly").sum())

# ==========================================
# 7. SAVE RESULTS
# ==========================================

results.to_csv(
    DATA_DIR / "SkyGuard_Anomaly_Results.csv",
    index=False
)

print("\nAnomaly detection completed!")
print("Results saved successfully!")

print("\nSample anomaly results:")

display_columns = results[
    results["Isolation_Forest_Status"] == "Anomaly"
]

print(display_columns.head(10).to_string(index=False))
