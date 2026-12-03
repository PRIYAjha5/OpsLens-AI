"""Clean incident text and create TF-IDF train/test data for later models."""

import hashlib
from pathlib import Path
import re

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
DEFAULT_CSV_FILE = PROJECT_FOLDER / "data" / "historical_incidents.csv"


def clean_description(description):
    """Lowercase text, replace punctuation with spaces, and tidy whitespace."""
    text = str(description).lower()
    text = re.sub(r"[^\w\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_incidents(csv_file=DEFAULT_CSV_FILE):
    """Load the CSV, report its quality, and prepare its descriptions."""
    incidents = pd.read_csv(csv_file)

    required_columns = {"description", "category", "priority"}
    missing_columns = required_columns - set(incidents.columns)
    if missing_columns:
        raise ValueError(
            "The CSV is missing required columns: {}".format(
                ", ".join(sorted(missing_columns))
            )
        )

    # Show these checks before cleaning so data issues remain visible.
    print("Missing values in each column:")
    print(incidents.isnull().sum())
    print("\nDuplicate rows:")
    print(incidents.duplicated().sum())
    print("\nCategory counts:")
    print(incidents["category"].value_counts(dropna=False).sort_index())
    print("\nPriority counts:")
    print(incidents["priority"].value_counts(dropna=False).sort_index())

    # A missing description is retained as empty text rather than deleting its row.
    incidents["description"] = incidents["description"].fillna("").map(clean_description)

    # A row without a target label cannot teach a supervised model. Stop clearly
    # instead of silently dropping that row or guessing its correct label.
    missing_targets = incidents[["category", "priority"]].isnull().any(axis=1)
    if missing_targets.any():
        row_numbers = (incidents.index[missing_targets] + 2).tolist()
        raise ValueError(
            "Missing category or priority labels in CSV row(s): {}. "
            "Add the correct labels before splitting the data.".format(row_numbers)
        )

    return incidents


def _choose_stratification(category_labels, priority_labels, test_rows, train_rows):
    """Choose the stratification rule used by the train/test split."""
    combined_labels = category_labels.astype(str) + "__" + priority_labels.astype(str)
    combined_counts = combined_labels.value_counts()

    if (
        len(combined_counts) > 0
        and combined_counts.min() >= 2
        and test_rows >= len(combined_counts)
        and train_rows >= len(combined_counts)
    ):
        return combined_labels, "category and priority together"

    category_counts = category_labels.value_counts()
    if (
        len(category_counts) > 0
        and category_counts.min() >= 2
        and test_rows >= len(category_counts)
        and train_rows >= len(category_counts)
    ):
        return category_labels, "category only"

    return None, "not possible for this dataset size"


def _dataset_label(csv_file):
    """Return a portable path label without storing a machine-specific path."""
    csv_file = Path(csv_file)
    try:
        return str(csv_file.resolve().relative_to(PROJECT_FOLDER))
    except ValueError:
        return csv_file.name


def get_reproducibility_metadata(
    csv_file=DEFAULT_CSV_FILE, test_size=0.2, random_state=42
):
    """Describe the data and exact deterministic test rows without fitting a model."""
    csv_file = Path(csv_file)
    incidents = pd.read_csv(csv_file)
    required_columns = {"description", "category", "priority"}
    missing_columns = required_columns - set(incidents.columns)
    if missing_columns:
        raise ValueError(
            "The CSV is missing required columns: {}".format(
                ", ".join(sorted(missing_columns))
            )
        )
    if incidents[["category", "priority"]].isnull().values.any():
        raise ValueError("Category and priority labels must be complete to split the data.")

    total_rows = len(incidents)
    test_rows = int(total_rows * test_size)
    train_rows = total_rows - test_rows
    stratify_labels, stratification_used = _choose_stratification(
        incidents["category"],
        incidents["priority"],
        test_rows,
        train_rows,
    )

    if "incident_id" in incidents.columns:
        row_id_column = "incident_id"
        row_ids = incidents[row_id_column].astype(str)
    else:
        # CSV row numbers (starting at 2 to account for the header) are stable IDs.
        row_id_column = "csv_row_number"
        row_ids = pd.Series(range(2, total_rows + 2), index=incidents.index).astype(str)

    _, test_ids = train_test_split(
        row_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_labels,
    )

    return {
        "dataset_file": _dataset_label(csv_file),
        "dataset_sha256": hashlib.sha256(csv_file.read_bytes()).hexdigest(),
        "dataset_rows": total_rows,
        "row_id_column": row_id_column,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "test_row_ids": [str(row_id) for row_id in test_ids.tolist()],
        "test_size": test_size,
        "random_state": random_state,
        "stratification": stratification_used,
    }


def split_and_vectorize(incidents, test_size=0.2, random_state=42):
    """Split descriptions and labels, then fit TF-IDF using training text only."""
    # Keep the two target columns separate for the two future prediction models.
    descriptions = incidents["description"]
    category_labels = incidents["category"]
    priority_labels = incidents["priority"]

    test_rows = int(len(incidents) * test_size)
    train_rows = len(incidents) - test_rows
    stratify_labels, stratification_used = _choose_stratification(
        category_labels,
        priority_labels,
        test_rows,
        train_rows,
    )

    if "incident_id" in incidents.columns:
        row_ids = incidents["incident_id"].astype(str)
    else:
        row_ids = pd.Series(
            range(2, len(incidents) + 2), index=incidents.index
        ).astype(str)

    (text_train, text_test, category_train, category_test,
     priority_train, priority_test, train_row_ids, test_row_ids) = train_test_split(
        descriptions,
        category_labels,
        priority_labels,
        row_ids,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_labels,
    )

    # Fit on training data only. The test set is transformed with that same fit.
    vectorizer = TfidfVectorizer()
    features_train = vectorizer.fit_transform(text_train)
    features_test = vectorizer.transform(text_test)

    print("\nStratification: {}".format(stratification_used))
    print("Training feature shape:", features_train.shape)
    print("Testing feature shape:", features_test.shape)
    print("Category training labels:", category_train.shape)
    print("Category testing labels:", category_test.shape)
    print("Priority training labels:", priority_train.shape)
    print("Priority testing labels:", priority_test.shape)

    return {
        "X_train": features_train,
        "X_test": features_test,
        "y_category_train": category_train,
        "y_category_test": category_test,
        "y_priority_train": priority_train,
        "y_priority_test": priority_test,
        "vectorizer": vectorizer,
        "train_row_ids": [str(row_id) for row_id in train_row_ids.tolist()],
        "test_row_ids": [str(row_id) for row_id in test_row_ids.tolist()],
        "stratification": stratification_used,
    }


def prepare_data(csv_file=DEFAULT_CSV_FILE, test_size=0.2, random_state=42):
    """Load and prepare data in one call; suitable for later project steps."""
    incidents = load_incidents(csv_file)
    data = split_and_vectorize(incidents, test_size, random_state)
    if "incident_id" in incidents.columns:
        row_id_column = "incident_id"
    else:
        row_id_column = "csv_row_number"
    data["reproducibility"] = {
        "dataset_file": _dataset_label(csv_file),
        "dataset_sha256": hashlib.sha256(Path(csv_file).read_bytes()).hexdigest(),
        "dataset_rows": len(incidents),
        "row_id_column": row_id_column,
        "train_rows": len(data["train_row_ids"]),
        "test_rows": len(data["test_row_ids"]),
        "test_row_ids": data["test_row_ids"],
        "test_size": test_size,
        "random_state": random_state,
        "stratification": data["stratification"],
    }
    return data


if __name__ == "__main__":
    prepare_data()
