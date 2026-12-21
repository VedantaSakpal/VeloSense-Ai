
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "ml" / "data" / "ai4i2020.csv"
ARTIFACT_DIR = PROJECT_ROOT / "ml" / "artifacts"
REPORT_DIR = PROJECT_ROOT / "ml" / "reports"

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load dataset
df = pd.read_csv(DATA_PATH)

df.columns = (
    df.columns.str.strip()
    .str.replace(r"\s*\[.*?\]", "", regex=True)
)

print("Dataset loaded:", df.shape)


# 2. Remove identifiers and failure-mode labels
drop_columns = [
    "UDI",
    "Product ID",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

df = df.drop(
    columns=[c for c in drop_columns if c in df.columns]
)


# 3. Prepare features
if "Type" in df.columns:
    df = pd.get_dummies(df, columns=["Type"], drop_first=False)

df = df.select_dtypes(include=[np.number])
df = df.replace([np.inf, -np.inf], np.nan)
df = df.fillna(df.median())

print("Features:", df.columns.tolist())


# 4. Split data
X_train, X_test = train_test_split(
    df,
    test_size=0.20,
    random_state=42
)


# 5. Scale features
scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 6. Train Isolation Forest
model = IsolationForest(
    n_estimators=200,
    contamination=0.02,
    random_state=42
)

model.fit(X_train_scaled)


# 7. Predict anomalies
predictions = model.predict(X_test_scaled)

# 1 = Normal, -1 = Anomaly
results = X_test.copy()
results["Anomaly"] = np.where(predictions == -1, 1, 0)

results["Anomaly Status"] = results["Anomaly"].map({
    0: "Normal",
    1: "Anomaly"
})

anomaly_count = int(results["Anomaly"].sum())
normal_count = len(results) - anomaly_count

print("\nANOMALY DETECTION RESULTS")
print("-------------------------")
print("Total test records:", len(results))
print("Normal records:", normal_count)
print("Anomalies detected:", anomaly_count)
print(
    "Anomaly percentage:",
    round(anomaly_count / len(results) * 100, 2), "%"
)


# 8. Save model and scaler
joblib.dump(
    model,
    ARTIFACT_DIR / "anomaly_model.pkl"
)

joblib.dump(
    scaler,
    ARTIFACT_DIR / "anomaly_scaler.pkl"
)

joblib.dump(
    X_train.columns.tolist(),
    ARTIFACT_DIR / "anomaly_feature_names.pkl"
)


# 9. Save anomaly results
results.to_csv(
    REPORT_DIR / "anomaly_detection_results.csv",
    index=False
)


# 10. Plot results
plt.figure(figsize=(8, 5))

plt.bar(
    ["Normal", "Anomaly"],
    [normal_count, anomaly_count]
)

plt.title("VeloSense AI - Anomaly Detection")
plt.ylabel("Number of Records")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "anomaly_detection.png",
    dpi=300
)

plt.show()

print("\nAnomaly detection completed successfully!")
