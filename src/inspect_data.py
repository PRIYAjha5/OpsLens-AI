"""Print simple quality checks for the synthetic incident dataset."""

from pathlib import Path

import pandas as pd


# Locate the data folder from this file so the script works from any directory.
project_folder = Path(__file__).resolve().parents[1]
csv_file = project_folder / "data" / "historical_incidents.csv"

incidents = pd.read_csv(csv_file)

print("Sample synthetic incident records:")
print(incidents.head())

print("\nDataset size (rows, columns):")
print(incidents.shape)

print("\nMissing values in each column:")
print(incidents.isnull().sum())

print("\nNumber of duplicate rows:")
print(incidents.duplicated().sum())

print("\nIncidents in each category:")
print(incidents["category"].value_counts().sort_index())

print("\nIncidents at each priority:")
print(incidents["priority"].value_counts().sort_index())
