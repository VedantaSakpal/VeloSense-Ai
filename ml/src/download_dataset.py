
import pandas as pd
from ucimlrepo import fetch_ucirepo

print("Downloading AI4I 2020 dataset...")

dataset = fetch_ucirepo(id=601)

features = dataset.data.features
targets = dataset.data.targets

data = pd.concat([features, targets], axis=1)

data.to_csv("ml/data/ai4i2020.csv", index=False)

print("\nDataset downloaded successfully!")
print("Shape:", data.shape)
print("\nColumns:")
print(data.columns.tolist())

print("\nFirst five rows:")
print(data.head())

print("\nMissing values:")
print(data.isnull().sum())