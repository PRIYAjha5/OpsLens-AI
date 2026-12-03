"""Train and evaluate the V1 Logistic Regression incident classifiers."""

import json
from pathlib import Path

import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# Reuse the existing split and TF-IDF pipeline; do not build a second one here.
from preprocess import prepare_data


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
MODELS_FOLDER = PROJECT_FOLDER / "models"


def evaluate_classifier(model, features_test, labels_test, label_name):
    """Calculate common multiclass metrics from actual test predictions."""
    predictions = model.predict(features_test)
    label_names = sorted(labels_test.unique())

    # Macro averaging calculates each class's score separately, then gives
    # every class equal weight in the final precision, recall, and F1 scores.
    metrics = {
        "accuracy": float(accuracy_score(labels_test, predictions)),
        "precision_macro": float(
            precision_score(labels_test, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(labels_test, predictions, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(labels_test, predictions, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            labels_test, predictions, labels=label_names
        ).tolist(),
        "confusion_matrix_labels": label_names,
        "classification_report": classification_report(
            labels_test,
            predictions,
            labels=label_names,
            output_dict=True,
            zero_division=0,
        ),
    }

    print("\n{} evaluation".format(label_name))
    print("Accuracy: {:.4f}".format(metrics["accuracy"]))
    print("Macro precision: {:.4f}".format(metrics["precision_macro"]))
    print("Macro recall: {:.4f}".format(metrics["recall_macro"]))
    print("Macro F1-score: {:.4f}".format(metrics["f1_macro"]))
    print("Confusion matrix (labels {}):".format(label_names))
    print(metrics["confusion_matrix"])
    print("Classification report:")
    print(
        classification_report(
            labels_test,
            predictions,
            labels=label_names,
            zero_division=0,
        )
    )
    return metrics


def main():
    """Run the full V1 train, evaluate, and save process."""
    MODELS_FOLDER.mkdir(parents=True, exist_ok=True)
    data = prepare_data()

    # Both models use the same TF-IDF training features and only training labels.
    category_model = LogisticRegression(max_iter=1000, random_state=42)
    category_model.fit(data["X_train"], data["y_category_train"])

    priority_model = LogisticRegression(max_iter=1000, random_state=42)
    priority_model.fit(data["X_train"], data["y_priority_train"])

    results = {
        "version": "V1",
        "model": "LogisticRegression",
        "dataset": "synthetic educational sample data",
        "test_size": 0.2,
        "random_state": 42,
        "reproducibility": data["reproducibility"],
        "averaging": "macro (each class has equal weight)",
        "category": evaluate_classifier(
            category_model,
            data["X_test"],
            data["y_category_test"],
            "Category classifier",
        ),
        "priority": evaluate_classifier(
            priority_model,
            data["X_test"],
            data["y_priority_test"],
            "Priority classifier",
        ),
    }

    # Save the vectorizer too, so future descriptions can be converted the
    # same way as the descriptions used to train these models.
    category_model_file = MODELS_FOLDER / "v1_category_logistic_regression.joblib"
    priority_model_file = MODELS_FOLDER / "v1_priority_logistic_regression.joblib"
    vectorizer_file = MODELS_FOLDER / "v1_tfidf_vectorizer.joblib"
    results_file = MODELS_FOLDER / "v1_evaluation.json"

    joblib.dump(category_model, category_model_file)
    joblib.dump(priority_model, priority_model_file)
    joblib.dump(data["vectorizer"], vectorizer_file)

    with results_file.open("w", encoding="utf-8") as json_file:
        json.dump(results, json_file, indent=2)

    print("\nSaved category model:", category_model_file)
    print("Saved priority model:", priority_model_file)
    print("Saved TF-IDF vectorizer:", vectorizer_file)
    print("Saved evaluation results:", results_file)
    print("\nThe dataset is synthetic educational data; these scores do not represent real-world performance.")


if __name__ == "__main__":
    main()
