
# ==========================================
# SKYGUARD - MODEL TRAINING
# ==========================================

import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# ==========================================
# 1. LOAD SCALED TRAINING DATA
# ==========================================

X_train = pd.read_csv(
    OUTPUT_DIR / "SkyGuard_Train_Scaled.csv"
)

print("Training dataset loaded!")
print("Training shape:", X_train.shape)

# ==========================================
# 2. TRAIN ISOLATION FOREST
# ==========================================

print("\nTraining Isolation Forest...")

isolation_model = IsolationForest(
    n_estimators=100,
    contamination=0.03,
    random_state=42
)

isolation_model.fit(X_train)

print("Isolation Forest training completed!")

# Save model
joblib.dump(
    isolation_model,
    MODEL_DIR / "SkyGuard_Isolation_Forest.pkl"
)

# ==========================================
# 3. TRAIN LOCAL OUTLIER FACTOR
# ==========================================

print("\nTraining Local Outlier Factor...")

lof_model = LocalOutlierFactor(
    n_neighbors=20,
    contamination=0.03,
    novelty=True,
    n_jobs=-1
)

lof_model.fit(X_train)

print("LOF training completed!")

# Save model
joblib.dump(
    lof_model,
    MODEL_DIR / "SkyGuard_LOF.pkl"
)

# ==========================================
# 4. FINAL SUMMARY
# ==========================================

print("\n================================")
print("SKYGUARD MODEL TRAINING COMPLETE")
print("================================")

print("Isolation Forest model saved!")
print("LOF model saved!")
