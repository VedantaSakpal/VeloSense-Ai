
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
DATA_PATH = Path("ml/data/ai4i2020.csv")
REPORT_PATH = Path("ml/reports")

REPORT_PATH.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(DATA_PATH)

print("=" * 60)
print("VELOSENSE AI - EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# 1. Dataset overview
print("\n1. DATASET SHAPE")
print(df.shape)

print("\n2. FIRST FIVE RECORDS")
print(df.head())

print("\n3. COLUMN NAMES")
print(df.columns.tolist())

print("\n4. DATA TYPES")
print(df.dtypes)

# 2. Missing values
print("\n5. MISSING VALUES")
print(df.isnull().sum())

# 3. Duplicate records
print("\n6. DUPLICATE RECORDS")
print(df.duplicated().sum())

# 4. Statistical summary
print("\n7. STATISTICAL SUMMARY")
print(df.describe(include="all"))

# 5. Machine failure distribution
target = "Machine failure"

print("\n8. FAILURE DISTRIBUTION")
print(df[target].value_counts())

print("\nFAILURE PERCENTAGE")
print(df[target].value_counts(normalize=True) * 100)

# 6. Failure visualization
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x=target)
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure (0 = No, 1 = Yes)")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(REPORT_PATH / "failure_distribution.png")
plt.show()

# 7. Numerical feature distributions
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()

df[numeric_cols].hist(figsize=(14, 10), bins=30)
plt.suptitle("Numerical Feature Distributions")
plt.tight_layout()
plt.savefig(REPORT_PATH / "feature_distributions.png")
plt.show()

# 8. Correlation analysis
plt.figure(figsize=(12, 9))
sns.heatmap(
    df[numeric_cols].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(REPORT_PATH / "correlation_heatmap.png")
plt.show()

# 9. Sensor values grouped by failure
sensor_cols = [
    col for col in [
        "Air temperature [K]",
        "Process temperature [K]",
        "Rotational speed [rpm]",
        "Torque [Nm]",
        "Tool wear [min]"
    ]
    if col in df.columns
]

for col in sensor_cols:
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x=target, y=col)
    plt.title(f"{col} vs Machine Failure")
    plt.tight_layout()

    filename = col.replace(" ", "_").replace("[", "").replace("]", "")
    plt.savefig(REPORT_PATH / f"{filename}.png")
    plt.show()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("Charts saved inside ml/reports/")
