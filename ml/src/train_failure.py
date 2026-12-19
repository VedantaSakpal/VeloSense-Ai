
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "ml" / "data" / "processed"
ARTIFACT_PATH = PROJECT_ROOT / "ml" / "artifacts"
REPORT_PATH = PROJECT_ROOT / "ml" / "reports"

ARTIFACT_PATH.mkdir(parents=True, exist_ok=True)
REPORT_PATH.mkdir(parents=True, exist_ok=True)


print("=" * 65)
print("VELOSENSE AI - FAILURE PREDICTION MODEL TRAINING")
print("=" * 65)


# ============================================================
# 2. LOAD PREPROCESSED DATA
# ============================================================

X_train = np.load(DATA_PATH / "X_train.npy")
X_test = np.load(DATA_PATH / "X_test.npy")

y_train = np.load(DATA_PATH / "y_train.npy")
y_test = np.load(DATA_PATH / "y_test.npy")

print("\nDataset loaded successfully!")

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(pd.Series(y_train).value_counts())

print("\nTesting target distribution:")
print(pd.Series(y_test).value_counts())


# ============================================================
# 3. DEFINE MACHINE LEARNING MODELS
# ============================================================

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
        tree_method="hist"
    )
}


# ============================================================
# 4. TRAIN AND EVALUATE MODELS
# ============================================================

results = []
trained_models = {}

for name, model in models.items():

    print("\n" + "=" * 65)
    print(f"TRAINING: {name}")
    print("=" * 65)

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)
    y_probability = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)

    precision = precision_score(
        y_test,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_test,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_test,
        y_pred,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test,
        y_probability
    )

    pr_auc = average_precision_score(
        y_test,
        y_probability
    )

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": roc_auc,
        "PR AUC": pr_auc
    })

    trained_models[name] = model

    # Print results
    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC AUC:   {roc_auc:.4f}")
    print(f"PR AUC:    {pr_auc:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            zero_division=0
        )
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Failure", "Failure"],
        yticklabels=["No Failure", "Failure"]
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        REPORT_PATH / f"{filename}_confusion_matrix.png"
    )

    plt.close()

    # Save individual model
    joblib.dump(
        model,
        ARTIFACT_PATH / f"{filename}.pkl"
    )


# ============================================================
# 5. COMPARE ALL MODELS
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="PR AUC",
    ascending=False
)

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

results_df.to_csv(
    REPORT_PATH / "model_comparison.csv",
    index=False
)


# ============================================================
# 6. SELECT BEST MODEL
# ============================================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

best_model_filename = (
    best_model_name.lower().replace(" ", "_") + ".pkl"
)

# Save selected model separately
joblib.dump(
    best_model,
    ARTIFACT_PATH / "best_failure_model.pkl"
)

print("\nBest model based on PR AUC:")
print(best_model_name)

print(
    "Best PR AUC:",
    round(results_df.iloc[0]["PR AUC"], 4)
)


# ============================================================
# 7. MODEL COMPARISON GRAPH
# ============================================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC AUC",
    "PR AUC"
]

results_plot = results_df.set_index("Model")[metrics]

results_plot.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("VeloSense AI - Model Performance Comparison")
plt.ylabel("Score")
plt.xlabel("Machine Learning Models")
plt.ylim(0, 1.05)
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    REPORT_PATH / "model_comparison.png"
)

plt.close()


# ============================================================
# 8. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("MODEL TRAINING COMPLETED SUCCESSFULLY!")
print("=" * 65)

print("\nSaved models:")

print("- logistic_regression.pkl")
print("- random_forest.pkl")
print("- xgboost.pkl")
print("- best_failure_model.pkl")

print("\nSaved reports:")

print("- model_comparison.csv")
print("- model_comparison.png")
print("- Individual confusion matrices")

print("\nBest model:", best_model_name)

print("\nVeloSense AI is ready for the next ML stage!")

print("=" * 65)
