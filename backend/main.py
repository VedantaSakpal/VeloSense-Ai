
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "ml" / "artifacts"


# --------------------------------------------------
# 2. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="VeloSense AI API",
    description="Predictive Maintenance and Machine Health API",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Restrict this in production
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 3. LOAD MODELS
# --------------------------------------------------

models = {}


@app.on_event("startup")
def load_models():

    required_files = {
        "failure_model": "best_failure_model.pkl",
        "preprocessor": "preprocessor.pkl",
        "anomaly_model": "anomaly_model.pkl",
        "anomaly_scaler": "anomaly_scaler.pkl",
        "anomaly_features": "anomaly_feature_names.pkl",
    }

    for key, filename in required_files.items():

        path = ARTIFACTS / filename

        if not path.exists():
            raise RuntimeError(
                f"Missing model artifact: {filename}"
            )

        models[key] = joblib.load(path)


# --------------------------------------------------
# 4. INPUT VALIDATION
# --------------------------------------------------

class SensorInput(BaseModel):

    machine_type: str = Field(
        default="M",
        pattern="^[LMH]$"
    )

    air_temperature: float = Field(
        gt=0,
        le=500
    )

    process_temperature: float = Field(
        gt=0,
        le=600
    )

    rotational_speed: float = Field(
        gt=0,
        le=10000
    )

    torque: float = Field(
        ge=0,
        le=1000
    )

    tool_wear: float = Field(
        ge=0,
        le=10000
    )


# --------------------------------------------------
# 5. PREPARE FAILURE MODEL INPUT
# --------------------------------------------------

def prepare_failure_input(data):

    preprocessor = models["preprocessor"]

    input_data = pd.DataFrame([{
        "Type": data.machine_type,
        "Air temperature": data.air_temperature,
        "Process temperature": data.process_temperature,
        "Rotational speed": data.rotational_speed,
        "Torque": data.torque,
        "Tool wear": data.tool_wear,
        "Temperature Difference": (
            data.process_temperature - data.air_temperature
        )
    }])

    try:
        return preprocessor.transform(input_data)

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failure preprocessing error: {str(error)}"
        )


# --------------------------------------------------
# 6. PREPARE ANOMALY MODEL INPUT
# --------------------------------------------------

def prepare_anomaly_input(data):

    input_data = pd.DataFrame([{
        "Air temperature": data.air_temperature,
        "Process temperature": data.process_temperature,
        "Rotational speed": data.rotational_speed,
        "Torque": data.torque,
        "Tool wear": data.tool_wear,
        "Temperature Difference": (
            data.process_temperature - data.air_temperature
        ),
        "Type": data.machine_type
    }])

    input_data = pd.get_dummies(
        input_data,
        columns=["Type"]
    )

    feature_names = models["anomaly_features"]

    input_data = input_data.reindex(
        columns=feature_names,
        fill_value=0
    )

    return models["anomaly_scaler"].transform(input_data)


# --------------------------------------------------
# 7. MAINTENANCE RECOMMENDATION
# --------------------------------------------------

def maintenance_recommendation(data, failure, anomaly):

    recommendations = []

    temperature_difference = (
        data.process_temperature - data.air_temperature
    )

    if temperature_difference > 12:
        recommendations.append(
            "Inspect cooling system and temperature levels"
        )

    if data.rotational_speed < 1200:
        recommendations.append(
            "Inspect motor speed and drive system"
        )

    if data.torque > 55:
        recommendations.append(
            "Inspect machine load and torque"
        )

    if data.tool_wear > 180:
        recommendations.append(
            "Schedule tool inspection or replacement"
        )

    if failure == 1:
        recommendations.append(
            "Perform preventive maintenance inspection"
        )

    if anomaly:
        recommendations.append(
            "Investigate unusual sensor behaviour"
        )

    if not recommendations:
        recommendations.append(
            "Continue routine machine monitoring"
        )

    return recommendations


# --------------------------------------------------
# 8. ROOT API
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "project": "VeloSense AI",
        "message": "Predictive Maintenance API is running",
        "docs": "/docs"
    }


# --------------------------------------------------
# 9. HEALTH API
# --------------------------------------------------

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "models_loaded": len(models) == 5
    }


# --------------------------------------------------
# 10. MODEL INFORMATION API
# --------------------------------------------------

@app.get("/model-info")
def model_info():

    return {
        "failure_prediction": "Loaded" if "failure_model" in models else "Not loaded",
        "preprocessor": "Loaded" if "preprocessor" in models else "Not loaded",
        "anomaly_detection": "Loaded" if "anomaly_model" in models else "Not loaded",
        "rul_prediction": "Separate NASA C-MAPSS model; not used by this API"
    }


# --------------------------------------------------
# 11. PREDICTION API
# --------------------------------------------------

@app.post("/predict")
def predict(data: SensorInput):

    if not models:
        raise HTTPException(
            status_code=503,
            detail="ML models are not loaded"
        )

    try:

        # Failure prediction
        failure_input = prepare_failure_input(data)

        failure_model = models["failure_model"]

        failure = int(
            failure_model.predict(failure_input)[0]
        )

        probability = None

        if hasattr(failure_model, "predict_proba"):
            probability = float(
                failure_model.predict_proba(
                    failure_input
                )[0][1]
            )

        # Anomaly prediction
        anomaly_input = prepare_anomaly_input(data)

        anomaly_result = int(
            models["anomaly_model"].predict(
                anomaly_input
            )[0]
        )

        is_anomaly = anomaly_result == -1

        # Maintenance recommendation
        recommendations = maintenance_recommendation(
            data,
            failure,
            is_anomaly
        )

        return {
            "machine_health": (
                "Failure Risk" if failure else "No Failure Predicted"
            ),
            "failure_prediction": failure,
            "failure_probability": probability,
            "anomaly_status": (
                "Anomaly" if is_anomaly else "Normal"
            ),
            "maintenance_recommendations": recommendations
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
