
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

# ==========================================
# 2. LOAD DATA AND SAVED MODELS
# ==========================================

test_df = pd.read_csv(
    DATA_DIR / "weather_test_clean.csv"
)

scaler = joblib.load(
    MODEL_DIR / "SkyGuard_Scaler.pkl"
)

if_model = joblib.load(
    MODEL_DIR / "SkyGuard_Isolation_Forest.pkl"
)

lof_model = joblib.load(
    MODEL_DIR / "SkyGuard_LOF.pkl"
)

features = [
    "Temperature (C)",
    "Pressure (millibars)",
    "Humidity"
]

print("Datasets and models loaded successfully!")
print("Testing records:", len(test_df))

# ==========================================
# 3. CREATE FAULTY SENSOR DATA
# ==========================================

fault_data = test_df.copy().reset_index(drop=True)

fault_data["True_Anomaly"] = 0
fault_data["Fault_Type"] = "Normal"

rng = np.random.default_rng(42)

# Select 400 different records
selected = rng.choice(
    len(fault_data),
    size=400,
    replace=False
)

fault_groups = np.array_split(selected, 4)

# Temperature spike
fault_data.loc[
    fault_groups[0], "Temperature (C)"
] = 85

fault_data.loc[
    fault_groups[0], "True_Anomaly"
] = 1

fault_data.loc[
    fault_groups[0], "Fault_Type"
] = "Temperature Spike"

# Pressure drop
fault_data.loc[
    fault_groups[1], "Pressure (millibars)"
] = 500

fault_data.loc[
    fault_groups[1], "True_Anomaly"
] = 1

fault_data.loc[
    fault_groups[1], "Fault_Type"
] = "Pressure Drop"

# Frozen humidity
fault_data.loc[
    fault_groups[2], "Humidity"
] = 0.0

fault_data.loc[
    fault_groups[2], "True_Anomaly"
] = 1

fault_data.loc[
    fault_groups[2], "Fault_Type"
] = "Frozen Humidity"

# Sudden temperature jump
fault_data.loc[
    fault_groups[3], "Temperature (C)"
] += 35

fault_data.loc[
    fault_groups[3], "True_Anomaly"
] = 1

fault_data.loc[
    fault_groups[3], "Fault_Type"
] = "Temperature Jump"

y_true = fault_data["True_Anomaly"].to_numpy()

print("\nFault injection completed!")
print("Total records:", len(fault_data))
print("Injected faults:", y_true.sum())

print("\nFault distribution:")
print(fault_data["Fault_Type"].value_counts())

# ==========================================
# 4. SCALE FAULTY SENSOR DATA
# ==========================================

X_fault = fault_data[features]

X_fault_scaled = pd.DataFrame(
    scaler.transform(X_fault),
    columns=features
)

print("\nSensor data scaling completed!")

# ==========================================
# 5. ISOLATION FOREST PREDICTION
# ==========================================

if_predictions = if_model.predict(
    X_fault_scaled
)

if_binary = np.where(
    if_predictions == -1, 1, 0
)

print("\nIsolation Forest prediction completed!")

# ==========================================
# 6. LOF PREDICTION
# ==========================================

lof_predictions = lof_model.predict(
    X_fault_scaled
)

lof_binary = np.where(
    lof_predictions == -1, 1, 0
)

print("LOF prediction completed!")

# ==========================================
# 7. EVALUATION FUNCTION
# ==========================================

def evaluate_model(name, actual, predicted):

    print("\n" + "=" * 45)
    print(name)
    print("=" * 45)

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual, predicted, zero_division=0
    )

    recall = recall_score(
        actual, predicted, zero_division=0
    )

    f1 = f1_score(
        actual, predicted, zero_division=0
    )

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    print("\nClassification Report:")
    print(
        classification_report(
            actual,
            predicted,
            target_names=["Normal", "Fault"],
            zero_division=0
        )
    )

    return {
        "Algorithm": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }

# ==========================================
# 8. COMPARE BOTH MODELS
# ==========================================

if_results = evaluate_model(
    "Isolation Forest",
    y_true,
    if_binary
)

lof_results = evaluate_model(
    "Local Outlier Factor",
    y_true,
    lof_binary
)

comparison = pd.DataFrame([
    if_results,
    lof_results
])

print("\nFINAL MODEL COMPARISON")
print(comparison.round(4).to_string(index=False))

# ==========================================
# 9. CONFUSION MATRICES
# ==========================================

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, predictions, name in zip(
    axes,
    [if_binary, lof_binary],
    ["Isolation Forest", "LOF"]
):

    cm = confusion_matrix(y_true, predictions)

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Fault"],
        yticklabels=["Normal", "Fault"],
        ax=ax
    )

    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.suptitle("SkyGuard Model Confusion Matrices")
plt.tight_layout()

plt.savefig(
    DATA_DIR / "SkyGuard_Confusion_Matrices.png",
    dpi=300
)

plt.show()

# ==========================================
# 10. MODEL COMPARISON GRAPH
# ==========================================

comparison.set_index("Algorithm")[
    ["Accuracy", "Precision", "Recall", "F1 Score"]
].plot(
    kind="bar",
    figsize=(10, 6),
    ylim=(0, 1),
    rot=0
)

plt.title("SkyGuard Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Algorithm")
plt.legend(loc="lower right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    DATA_DIR / "SkyGuard_Model_Comparison.png",
    dpi=300
)

plt.show()

# ==========================================
# 11. SAVE FINAL EVALUATION RESULTS
# ==========================================

fault_data["Isolation_Forest_Prediction"] = if_binary
fault_data["LOF_Prediction"] = lof_binary

fault_data.to_csv(
    DATA_DIR / "SkyGuard_Final_Evaluation.csv",
    index=False
)

comparison.to_csv(
    DATA_DIR / "SkyGuard_Model_Evaluation.csv",
    index=False
)

print("\n===================================")
print("SKYGUARD EVALUATION COMPLETED!")
print("===================================")

print("Evaluation CSV saved!")
print("Model comparison saved!")
print("Confusion matrices saved!")
print("Performance graph saved!")
""""""""""""