
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "ml" / "data" / "cmapss"
ARTIFACT_PATH = PROJECT_ROOT / "ml" / "artifacts"
REPORT_PATH = PROJECT_ROOT / "ml" / "reports"

ARTIFACT_PATH.mkdir(parents=True, exist_ok=True)
REPORT_PATH.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("VELOSENSE AI - REMAINING USEFUL LIFE PREDICTION")
print("=" * 65)


# ============================================================
# 2. DEFINE DATASET COLUMNS
# ============================================================

columns = (
    ["unit_number", "cycle"]
    + [f"op_setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


# ============================================================
# 3. LOAD NASA C-MAPSS DATASET
# ============================================================

train_df = pd.read_csv(
    DATA_PATH / "train_FD001.txt",
    sep=r"\s+",
    header=None
)

train_df = train_df.iloc[:, :26]
train_df.columns = columns

print("\nDataset loaded successfully!")
print("Dataset shape:", train_df.shape)
print("\nFirst five rows:")
print(train_df.head())


# ============================================================
# 4. GENERATE RUL TARGET
# ============================================================

# Find the last operating cycle for each engine.
max_cycles = train_df.groupby(
    "unit_number"
)["cycle"].max()

# Calculate remaining cycles for every observation.
train_df["RUL"] = (
    train_df["unit_number"].map(max_cycles)
    - train_df["cycle"]
)

# Cap RUL at 125 cycles to reduce the influence
# of early-life observations on the degradation model.
RUL_CAP = 125

train_df["RUL"] = train_df["RUL"].clip(
    upper=RUL_CAP
)

print("\nRUL target created successfully!")

print("\nRUL statistics:")
print(train_df["RUL"].describe())


# ============================================================
# 5. PREPARE FEATURES AND TARGET
# ============================================================

# Engine ID is used only for grouping, not prediction.
X = train_df.drop(
    columns=["unit_number", "RUL"]
)

y = train_df["RUL"]

groups = train_df["unit_number"]


# ============================================================
# 6. SPLIT BY ENGINE, NOT BY RANDOM ROW
# ============================================================

# This prevents readings from the same engine
# appearing in both training and validation sets.

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_indices, val_indices = next(
    splitter.split(X, y, groups=groups)
)

X_train = X.iloc[train_indices].copy()
X_val = X.iloc[val_indices].copy()

y_train = y.iloc[train_indices].copy()
y_val = y.iloc[val_indices].copy()

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))

print(
    "Training engines:",
    groups.iloc[train_indices].nunique()
)

print(
    "Validation engines:",
    groups.iloc[val_indices].nunique()
)


# ============================================================
# 7. REMOVE CONSTANT FEATURES
# ============================================================

# Some sensor channels do not change.
# Remove them using training data only.

constant_features = [
    column
    for column in X_train.columns
    if X_train[column].nunique() <= 1
]

X_train = X_train.drop(
    columns=constant_features
)

X_val = X_val.drop(
    columns=constant_features
)

feature_names = X_train.columns.tolist()

print("\nRemoved constant features:")
print(constant_features)

print("\nRemaining features:", len(feature_names))


# ============================================================
# 8. DEFINE REGRESSION MODELS
# ============================================================

models = {

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )
}


# ============================================================
# 9. TRAIN AND EVALUATE MODELS
# ============================================================

results = []
trained_models = {}

for name, model in models.items():

    print("\n" + "=" * 65)
    print("TRAINING:", name)
    print("=" * 65)

    model.fit(X_train, y_train)

    predictions = model.predict(X_val)

    # RUL cannot be negative.
    predictions = np.clip(
        predictions,
        0,
        RUL_CAP
    )

    mae = mean_absolute_error(
        y_val,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_val,
            predictions
        )
    )

    r2 = r2_score(
        y_val,
        predictions
    )

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = model

    print(f"\nMAE: {mae:.2f} cycles")
    print(f"RMSE: {rmse:.2f} cycles")
    print(f"R2 Score: {r2:.4f}")

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        ARTIFACT_PATH / f"rul_{filename}.pkl"
    )


# ============================================================
# 10. COMPARE MODELS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE",
    ascending=True
)

print("\n" + "=" * 65)
print("RUL MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

results_df.to_csv(
    REPORT_PATH / "rul_model_comparison.csv",
    index=False
)


# ============================================================
# 11. SELECT BEST MODEL
# ============================================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    ARTIFACT_PATH / "best_rul_model.pkl"
)

joblib.dump(
    feature_names,
    ARTIFACT_PATH / "rul_feature_names.pkl"
)

print("\nBest RUL model:", best_model_name)


# ============================================================
# 12. ACTUAL VS PREDICTED GRAPH
# ============================================================

best_predictions = np.clip(
    best_model.predict(X_val),
    0,
    RUL_CAP
)

plt.figure(figsize=(9, 6))

plt.scatter(
    y_val,
    best_predictions,
    alpha=0.5
)

plt.plot(
    [0, RUL_CAP],
    [0, RUL_CAP],
    linestyle="--"
)

plt.xlabel("Actual RUL (cycles)")
plt.ylabel("Predicted RUL (cycles)")
plt.title("VeloSense AI - Actual vs Predicted RUL")

plt.tight_layout()

plt.savefig(
    REPORT_PATH / "rul_actual_vs_predicted.png",
    dpi=300
)

plt.close()


# ============================================================
# 13. FEATURE IMPORTANCE
# ============================================================

if hasattr(best_model, "feature_importances_"):

    importance = pd.DataFrame({
        "Feature": feature_names,
        "Importance": best_model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    )

    print("\nTop 10 RUL Features:")
    print(importance.head(10).to_string(index=False))

    importance.head(15).sort_values(
        by="Importance"
    ).plot(
        x="Feature",
        y="Importance",
        kind="barh",
        legend=False,
        figsize=(9, 6)
    )

    plt.title("RUL - Feature Importance")
    plt.xlabel("Importance")
    plt.tight_layout()

    plt.savefig(
        REPORT_PATH / "rul_feature_importance.png",
        dpi=300
    )

    plt.close()

    importance.to_csv(
        REPORT_PATH / "rul_feature_importance.csv",
        index=False
    )


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("RUL MODEL TRAINING COMPLETED!")
print("=" * 65)

print("\nBest model:", best_model_name)

print("\nSaved models:")
print("- rul_random_forest.pkl")
print("- rul_xgboost.pkl")
print("- best_rul_model.pkl")

print("\nSaved reports:")
print("- rul_model_comparison.csv")
print("- rul_actual_vs_predicted.png")
print("- rul_feature_importance.png")

print("\nVeloSense AI RUL prediction is ready!")

print("=" * 65)
