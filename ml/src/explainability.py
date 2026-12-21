
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "ml" / "data" / "processed"
ARTIFACT_PATH = PROJECT_ROOT / "ml" / "artifacts"
REPORT_PATH = PROJECT_ROOT / "ml" / "reports"

REPORT_PATH.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("VELOSENSE AI - SHAP EXPLAINABILITY")
print("=" * 65)


# ============================================================
# 2. LOAD DATA AND TRAINED MODEL
# ============================================================

X_train = np.load(DATA_PATH / "X_train.npy")
X_test = np.load(DATA_PATH / "X_test.npy")
y_test = np.load(DATA_PATH / "y_test.npy")

best_model = joblib.load(
    ARTIFACT_PATH / "best_failure_model.pkl"
)

feature_names = joblib.load(
    ARTIFACT_PATH / "feature_names.pkl"
)

feature_names = list(feature_names)

print("\nModel loaded successfully!")
print("Model type:", type(best_model).__name__)
print("Training shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Number of features:", len(feature_names))


# ============================================================
# 3. SELECT A SMALL SAMPLE
# ============================================================

# SHAP explanations can be computationally expensive.
# Use a small background sample and test sample.

rng = np.random.default_rng(42)

background_size = min(100, len(X_train))
explanation_size = min(100, len(X_test))

background_indices = rng.choice(
    len(X_train),
    size=background_size,
    replace=False
)

X_background = X_train[background_indices]

X_explain = X_test[:explanation_size]

print("\nBackground sample:", X_background.shape)
print("Explanation sample:", X_explain.shape)


# ============================================================
# 4. CREATE SHAP EXPLAINER
# ============================================================

print("\nCreating SHAP explainer...")

if isinstance(
    best_model,
    (RandomForestClassifier, XGBClassifier)
):

    explainer = shap.TreeExplainer(best_model)

elif isinstance(best_model, LogisticRegression):

    explainer = shap.LinearExplainer(
        best_model,
        X_background
    )

else:

    raise TypeError(
        "Unsupported model type for this SHAP script: "
        f"{type(best_model).__name__}"
    )


# ============================================================
# 5. CALCULATE SHAP VALUES
# ============================================================

print("\nCalculating SHAP values...")

raw_explanation = explainer(X_explain)

shap_values = np.asarray(raw_explanation.values)
base_values = np.asarray(raw_explanation.base_values)

# For binary classification, select the positive class
# if SHAP returns values for multiple classes.

if shap_values.ndim == 3:

    shap_values = shap_values[:, :, 1]

    if base_values.ndim == 2:
        base_values = base_values[:, 1]

# Build a consistent SHAP Explanation object
explanation = shap.Explanation(
    values=shap_values,
    base_values=base_values,
    data=X_explain,
    feature_names=feature_names
)

print("SHAP values calculated successfully!")
print("SHAP shape:", shap_values.shape)


# ============================================================
# 6. GLOBAL FEATURE IMPORTANCE
# ============================================================

print("\nGenerating global feature importance...")

shap.summary_plot(
    shap_values,
    X_explain,
    feature_names=feature_names,
    plot_type="bar",
    max_display=15,
    show=False
)

plt.title("VeloSense AI - SHAP Feature Importance")
plt.tight_layout()

plt.savefig(
    REPORT_PATH / "shap_feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 7. SHAP BEESWARM PLOT
# ============================================================

print("\nGenerating SHAP beeswarm plot...")

shap.plots.beeswarm(
    explanation,
    max_display=15,
    show=False
)

plt.title("VeloSense AI - SHAP Beeswarm")
plt.tight_layout()

plt.savefig(
    REPORT_PATH / "shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 8. LOCAL EXPLANATION
# ============================================================

print("\nGenerating individual prediction explanation...")

sample_index = 0

shap.plots.waterfall(
    explanation[sample_index],
    max_display=15,
    show=False
)

plt.title("VeloSense AI - Individual Failure Explanation")
plt.tight_layout()

plt.savefig(
    REPORT_PATH / "shap_waterfall.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ============================================================
# 9. DISPLAY TOP FEATURES
# ============================================================

mean_importance = np.abs(shap_values).mean(axis=0)

importance_order = np.argsort(
    mean_importance
)[::-1]

print("\nTop 10 Important Features:")

for index in importance_order[:10]:

    print(
        f"{feature_names[index]}: "
        f"{mean_importance[index]:.6f}"
    )


# ============================================================
# 10. DISPLAY INDIVIDUAL PREDICTION
# ============================================================

sample = X_explain[sample_index].reshape(1, -1)

prediction = best_model.predict(sample)[0]

probability = best_model.predict_proba(sample)[0][1]

print("\nIndividual Prediction:")
print("------------------------------")

print(
    "Actual result:",
    int(y_test[sample_index])
)

print(
    "Predicted result:",
    int(prediction)
)

print(
    f"Failure probability: {probability * 100:.2f}%"
)

if prediction == 1:
    print("Result: Failure predicted")
else:
    print("Result: No failure predicted")


# ============================================================
# 11. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("SHAP EXPLAINABILITY COMPLETED!")
print("=" * 65)

print("\nSaved SHAP reports:")

print("- shap_feature_importance.png")
print("- shap_beeswarm.png")
print("- shap_waterfall.png")

print("\nVeloSense AI can now explain model predictions!")

print("=" * 65)
