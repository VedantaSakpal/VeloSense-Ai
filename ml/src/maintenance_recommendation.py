
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "ml" / "data" / "ai4i2020.csv"
REPORT_DIR = PROJECT_ROOT / "ml" / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# 1. Load dataset
df = pd.read_csv(DATA_PATH)

df.columns = (
    df.columns.str.strip()
    .str.replace(r"\s*\[.*?\]", "", regex=True)
)

# 2. Maintenance recommendation function
def generate_recommendation(row):

    recommendations = []

    air_temp = row["Air temperature"]
    process_temp = row["Process temperature"]
    rotational_speed = row["Rotational speed"]
    torque = row["Torque"]
    tool_wear = row["Tool wear"]

    temperature_difference = process_temp - air_temp

    # Temperature check
    if temperature_difference > 12:
        recommendations.append(
            "Inspect cooling system and temperature levels"
        )

    # Rotational speed check
    if rotational_speed < 1200:
        recommendations.append(
            "Inspect motor speed and drive system"
        )

    # Torque check
    if torque > 55:
        recommendations.append(
            "Inspect machine load and torque"
        )

    # Tool wear check
    if tool_wear > 180:
        recommendations.append(
            "Schedule tool inspection or replacement"
        )

    # Failure history from dataset
    if row.get("Machine failure", 0) == 1:
        recommendations.append(
            "Perform immediate preventive maintenance inspection"
        )

    if not recommendations:
        recommendations.append(
            "Machine operating within configured limits. Continue monitoring"
        )

    return " | ".join(recommendations)


# 3. Generate recommendations
df["Maintenance Recommendation"] = df.apply(
    generate_recommendation,
    axis=1
)

# 4. Assign priority
def get_priority(row):

    if row.get("Machine failure", 0) == 1:
        return "Critical"

    if (
        row["Tool wear"] > 180
        or row["Torque"] > 55
        or row["Process temperature"] - row["Air temperature"] > 12
    ):
        return "High"

    if row["Rotational speed"] < 1200:
        return "Medium"

    return "Low"


df["Maintenance Priority"] = df.apply(
    get_priority,
    axis=1
)


# 5. Save maintenance report
output_columns = [
    "Type",
    "Air temperature",
    "Process temperature",
    "Rotational speed",
    "Torque",
    "Tool wear",
    "Machine failure",
    "Maintenance Priority",
    "Maintenance Recommendation"
]

output_columns = [
    col for col in output_columns if col in df.columns
]

report = df[output_columns].copy()

output_path = REPORT_DIR / "maintenance_recommendations.csv"

report.to_csv(output_path, index=False)


# 6. Display results
print("\nVEL0SENSE AI - MAINTENANCE REPORT")
print("=" * 50)

print("\nPriority Summary:")
print(report["Maintenance Priority"].value_counts())

print("\nSample Recommendations:")
print(
    report[
        ["Maintenance Priority", "Maintenance Recommendation"]
    ].head(10).to_string(index=False)
)

print("\nReport saved at:", output_path)
print("\nMaintenance recommendation engine completed!")
