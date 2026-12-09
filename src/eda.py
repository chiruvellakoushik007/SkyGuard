
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs"

# Load cleaned dataset
train_df = pd.read_csv(
    OUTPUT_DIR / "weather_train_clean.csv"
)

# Sensor columns
features = [
    "Temperature (C)",
    "Pressure (millibars)",
    "Humidity"
]

print("========== SKYGUARD EDA ==========")

# 1. Dataset information
print("\nDataset Shape:", train_df.shape)

print("\nDataset Information:")
print(train_df.info())

# 2. Statistical summary
print("\nSensor Statistics:")
print(train_df[features].describe())

# 3. Missing values
print("\nMissing Values:")
print(train_df[features].isnull().sum())

# 4. Duplicate records
print("\nDuplicate Records:")
print(train_df.duplicated().sum())

# 5. Check suspicious pressure readings
print("\nInvalid Pressure Readings:")
print((train_df["Pressure (millibars)"] <= 0).sum())

# 6. Visualize sensor distributions
sns.set_theme(style="whitegrid")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, column in enumerate(features):
    sns.histplot(
        train_df[column],
        kde=True,
        ax=axes[i]
    )

    axes[i].set_title(column + " Distribution")
    axes[i].set_xlabel(column)

plt.suptitle("SkyGuard - Weather Sensor Distributions")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sensor_distributions.png",
    dpi=300
)

plt.show()

# 7. Correlation heatmap
plt.figure(figsize=(8, 6))

correlation = train_df[features].corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("SkyGuard Sensor Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sensor_correlation.png",
    dpi=300
)

plt.show()

# 8. Boxplots for detecting unusual readings
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for i, column in enumerate(features):
    sns.boxplot(
        y=train_df[column],
        ax=axes[i]
    )

    axes[i].set_title(column + " Boxplot")

plt.suptitle("SkyGuard - Sensor Outlier Analysis")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "sensor_boxplots.png",
    dpi=300
)

plt.show()

print("\nEDA completed successfully!")
print("EDA graphs saved in outputs folder.")
