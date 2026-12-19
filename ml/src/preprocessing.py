
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTENC


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "ml" / "data" / "ai4i2020.csv"

PROCESSED_PATH = PROJECT_ROOT / "ml" / "data" / "processed"
ARTIFACT_PATH = PROJECT_ROOT / "ml" / "artifacts"

PROCESSED_PATH.mkdir(parents=True, exist_ok=True)
ARTIFACT_PATH.mkdir(parents=True, exist_ok=True)


print("=" * 60)
print("VELOSENSE AI - DATA PREPROCESSING")
print("=" * 60)


# ============================================================
# 2. LOAD DATASET
# ============================================================

df = pd.read_csv(DATA_PATH)

print("\nOriginal dataset shape:", df.shape)


# ============================================================
# 3. CLEAN COLUMN NAMES
# ============================================================

df.columns = df.columns.str.strip()

# Remove units such as [K], [rpm], [Nm], [min]
df.columns = df.columns.str.replace(
    r"\s*\[.*?\]",
    "",
    regex=True
)

print("\nCleaned column names:")
print(df.columns.tolist())


# ============================================================
# 4. CHECK MISSING VALUES
# ============================================================

print("\nMissing values before cleaning:")
print(df.isnull().sum())

df = df.drop_duplicates()

# Fill missing numerical values with median
numerical_columns = df.select_dtypes(
    include=np.number
).columns

for column in numerical_columns:
    df[column] = df[column].fillna(df[column].median())

# Fill missing categorical values with mode
categorical_columns = df.select_dtypes(
    include=["object"]
).columns

for column in categorical_columns:
    if df[column].isnull().any():
        df[column] = df[column].fillna(
            df[column].mode()[0]
        )

print("\nMissing values after cleaning:")
print(df.isnull().sum())


# ============================================================
# 5. FEATURE ENGINEERING
# ============================================================

df["Temperature Difference"] = (
    df["Process temperature"] -
    df["Air temperature"]
)

print("\nNew feature created: Temperature Difference")


# ============================================================
# 6. REMOVE IDENTIFIERS AND DATA LEAKAGE
# ============================================================

# UDI and Product ID are identifiers.
# Failure mode columns reveal information about the target.
columns_to_drop = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

df = df.drop(
    columns=columns_to_drop,
    errors="ignore"
)

print("\nRemoved identifier and leakage columns.")


# ============================================================
# 7. DEFINE FEATURES AND TARGET
# ============================================================

TARGET = "Machine failure"

if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' was not found. "
        f"Available columns: {df.columns.tolist()}"
    )

X = df.drop(columns=[TARGET])
y = df[TARGET].astype(int)

categorical_features = ["Type"]

numerical_features = [
    column for column in X.columns
    if column not in categorical_features
]

print("\nFeatures:", X.columns.tolist())
print("Target:", TARGET)

print("\nOriginal target distribution:")
print(y.value_counts())


# ============================================================
# 8. TRAIN TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ============================================================
# 9. CREATE PREPROCESSING PIPELINE
# ============================================================

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            StandardScaler(),
            numerical_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ]
)

# Fit only on original training data
preprocessor.fit(X_train)


# ============================================================
# 10. HANDLE CLASS IMBALANCE USING SMOTENC
# ============================================================

categorical_index = X_train.columns.get_loc("Type")

smote = SMOTENC(
    categorical_features=[categorical_index],
    random_state=42
)

X_train_resampled, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)

print("\nClass distribution after SMOTENC:")
print(y_train_balanced.value_counts())


# ============================================================
# 11. TRANSFORM TRAINING AND TESTING DATA
# ============================================================

X_train_processed = preprocessor.transform(
    X_train_resampled
)

X_test_processed = preprocessor.transform(
    X_test
)

# Convert sparse matrices into NumPy arrays
if hasattr(X_train_processed, "toarray"):
    X_train_processed = X_train_processed.toarray()

if hasattr(X_test_processed, "toarray"):
    X_test_processed = X_test_processed.toarray()

X_train_processed = np.asarray(X_train_processed)
X_test_processed = np.asarray(X_test_processed)

y_train_balanced = np.asarray(y_train_balanced)
y_test = np.asarray(y_test)


# ============================================================
# 12. SAVE PROCESSED DATA
# ============================================================

np.save(
    PROCESSED_PATH / "X_train.npy",
    X_train_processed
)

np.save(
    PROCESSED_PATH / "X_test.npy",
    X_test_processed
)

np.save(
    PROCESSED_PATH / "y_train.npy",
    y_train_balanced
)

np.save(
    PROCESSED_PATH / "y_test.npy",
    y_test
)


# ============================================================
# 13. SAVE PREPROCESSING ARTIFACTS
# ============================================================

joblib.dump(
    preprocessor,
    ARTIFACT_PATH / "preprocessor.pkl"
)

feature_names = preprocessor.get_feature_names_out()

joblib.dump(
    feature_names,
    ARTIFACT_PATH / "feature_names.pkl"
)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("PREPROCESSING COMPLETED SUCCESSFULLY!")
print("=" * 60)

print("\nFinal dataset shapes:")

print("X_train:", X_train_processed.shape)
print("X_test:", X_test_processed.shape)

print("y_train:", y_train_balanced.shape)
print("y_test:", y_test.shape)

print("\nSaved files:")
print("- ml/data/processed/X_train.npy")
print("- ml/data/processed/X_test.npy")
print("- ml/data/processed/y_train.npy")
print("- ml/data/processed/y_test.npy")

print("- ml/artifacts/preprocessor.pkl")
print("- ml/artifacts/feature_names.pkl")

print("\nVeloSense AI preprocessing is ready for model training!")
print("=" * 60)
