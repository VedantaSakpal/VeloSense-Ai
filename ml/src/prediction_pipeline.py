
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS = ROOT / "ml" / "artifacts"
DATA = ROOT / "ml" / "data" / "ai4i2020.csv"


def load_artifacts():
    required = [
        "best_failure_model.pkl",
        "preprocessor.pkl",
        "best_rul_model.pkl",
        "rul_feature_names.pkl",
        "anomaly_model.pkl",
        "anomaly_scaler.pkl",
        "anomaly_feature_names.pkl",
    ]

    missing = [
        name for name in required
        if not (ARTIFACTS / name).exists()
    ]

    if missing:
        raise FileNotFoundError(
            f"Missing model artifacts: {missing}. "
            "Train the required models first."
        )

    return {
        "failure": joblib.load(
            ARTIFACTS / "best_failure_model.pkl"
        ),
        "preprocessor": joblib.load(
            ARTIFACTS / "preprocessor.pkl"
        ),
        "rul": joblib.load(
            ARTIFACTS / "best_rul_model.pkl"
        ),
        "rul_features": joblib.load(
            ARTIFACTS / "rul_feature_names.pkl"
        ),
        "anomaly": joblib.load(
            ARTIFACTS / "anomaly_model.pkl"
        ),
        "anomaly_scaler": joblib.load(
            ARTIFACTS / "anomaly_scaler.pkl"
        ),
        "anomaly_features": joblib.load(
            ARTIFACTS / "anomaly_feature_names.pkl"
        ),
    }


def prepare_ai4i_features(row, feature_names):
    data = row.copy()

    if "Type" in data.index:
        data = pd.get_dummies(
            pd.DataFrame([data]),
            columns=["Type"]
        ).iloc[0]

    data = data.drop(
        labels=[
            col for col in [
                "UDI", "Product ID", "Machine failure",
                "TWF", "HDF", "PWF", "OSF", "RNF"
            ]
            if col in data.index
        ]
    )

    data = data.reindex(feature_names, fill_value=0)

    return data.to_frame().T


def predict_machine_health(sensor_data, artifacts):
    row = pd.Series(sensor_data)

    # Failure prediction
    failure_features = prepare_ai4i_features(
        row,
        artifacts["preprocessor"].feature_names_in_
    )

    failure_input = artifacts["preprocessor"].transform(
        failure_features
    )

    failure_model = artifacts["failure"]

    failure_prediction = int(
        failure_model.predict(failure_input)[0]
    )

    failure_probability = None

    if hasattr(failure_model, "predict_proba"):
        failure_probability = float(
            failure_model.predict_proba(failure_input)[0][1]
        )

    # Anomaly detection
    anomaly_features = prepare_ai4i_features(
        row,
        artifacts["anomaly_features"]
    )

    anomaly_input = artifacts["anomaly_scaler"].transform(
        anomaly_features
    )

    anomaly_prediction = int(
        artifacts["anomaly"].predict(anomaly_input)[0]
    )

    # RUL prediction
    # This is a separate NASA C-MAPSS turbofan model.
    # Only use it with compatible FD001 sensor features.
    rul = None

    rul_features = pd.DataFrame(
        [sensor_data]
    ).reindex(
        columns=artifacts["rul_features"],
        fill_value=0
    )

    if set(artifacts["rul_features"]).issubset(
        rul_features.columns
    ):
        rul = float(
            artifacts["rul"].predict(rul_features)[0]
        )

    return {
        "failure_prediction": failure_prediction,
        "failure_probability": failure_probability,
        "anomaly": (
            "Anomaly" if anomaly_prediction == -1
            else "Normal"
        ),
        "rul_estimate": rul,
    }


if __name__ == "__main__":
    artifacts = load_artifacts()

    # Example AI4I sensor record.
    # Replace these values with actual sensor measurements.
    sample = {
        "Type": "M",
        "Air temperature": 300.0,
        "Process temperature": 310.0,
        "Rotational speed": 1500,
        "Torque": 40.0,
        "Tool wear": 100,
    }

    result = predict_machine_health(
        sample,
        artifacts
    )

    print("\nVEL0SENSE AI - UNIFIED PREDICTION")
    print("=" * 45)

    for key, value in result.items():
        print(f"{key}: {value}")
