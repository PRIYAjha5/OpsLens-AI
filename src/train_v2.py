"""Train V2 model experiments and compare them with the saved V1 baseline."""

import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB

# Reuse the V1 metric function and existing preprocessing pipeline.
from preprocess import prepare_data
from train_v1 import evaluate_classifier


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
MODELS_FOLDER = PROJECT_FOLDER / "models"
V1_RESULTS_FILE = MODELS_FOLDER / "v1_evaluation.json"


def best_model_summary(results, task_name):
    """Find the model or tied models with the highest measured macro F1."""
    scores = {
        model_name: model_results[task_name]["f1_macro"]
        for model_name, model_results in results.items()
    }
    best_score = max(scores.values())
    best_models = [name for name, score in scores.items() if score == best_score]
    return best_score, best_models


def write_comparison_report(results):
    """Write a readable comparison table using saved evaluation results."""
    lines = [
        "# OpsLens AI V1 and V2 Model Comparison",
        "",
        "Scores below come from actual predictions on the same 20% test split.",
        "Precision, recall, and F1 use macro averaging (equal weight per class).",
        "",
        "## Category prediction",
        "",
        "| Model | Accuracy | Macro precision | Macro recall | Macro F1 |",
        "|---|---:|---:|---:|---:|",
    ]

    for model_name, model_results in results.items():
        metrics = model_results["category"]
        lines.append(
            "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                model_name,
                metrics["accuracy"],
                metrics["precision_macro"],
                metrics["recall_macro"],
                metrics["f1_macro"],
            )
        )

    lines.extend(
        [
            "",
            "## Priority prediction",
            "",
            "| Model | Accuracy | Macro precision | Macro recall | Macro F1 |",
            "|---|---:|---:|---:|---:|",
        ]
    )

    for model_name, model_results in results.items():
        metrics = model_results["priority"]
        lines.append(
            "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                model_name,
                metrics["accuracy"],
                metrics["precision_macro"],
                metrics["recall_macro"],
                metrics["f1_macro"],
            )
        )

    for task_name, readable_name in [
        ("category", "Category"),
        ("priority", "Priority"),
    ]:
        score, model_names = best_model_summary(results, task_name)
        if len(model_names) == 1:
            summary = "{} has the highest measured macro F1 ({:.4f}).".format(
                model_names[0], score
            )
        else:
            summary = "{} are tied for the highest measured macro F1 ({:.4f}).".format(
                ", ".join(model_names), score
            )
        lines.extend(["", "{} result: {}".format(readable_name, summary)])

    lines.extend(
        [
            "",
            "## Dataset note",
            "",
            "The dataset is synthetic educational sample data. These scores do not "
            "represent expected real-world performance.",
            "",
        ]
    )

    report_file = MODELS_FOLDER / "v2_comparison.md"
    report_file.write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved comparison report:", report_file)


def main():
    """Train and evaluate V2 classifiers on the V1 train/test split."""
    if not V1_RESULTS_FILE.exists():
        raise FileNotFoundError(
            "Run src/train_v1.py first; its saved results define the comparison split."
        )

    with V1_RESULTS_FILE.open(encoding="utf-8") as json_file:
        v1_results = json.load(json_file)

    if v1_results.get("version") != "V1":
        raise ValueError("The saved baseline results are not marked as V1.")

    # Read the baseline's split settings so V1 and V2 test the same examples.
    test_size = v1_results["test_size"]
    random_state = v1_results["random_state"]
    data = prepare_data(test_size=test_size, random_state=random_state)

    # Keep V1 metrics as saved and untouched; train only the two new V2 models.
    results_by_model = {
        "Logistic Regression (V1)": {
            "category": v1_results["category"],
            "priority": v1_results["priority"],
        }
    }

    model_builders = {
        "Random Forest (V2)": lambda: RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
        ),
        "Multinomial Naive Bayes (V2)": lambda: MultinomialNB(),
    }

    model_file_names = {
        "Random Forest (V2)": "v2_random_forest",
        "Multinomial Naive Bayes (V2)": "v2_multinomial_naive_bayes",
    }

    for model_name, build_model in model_builders.items():
        print("\nTraining {}...".format(model_name))
        category_model = build_model()
        category_model.fit(data["X_train"], data["y_category_train"])

        priority_model = build_model()
        priority_model.fit(data["X_train"], data["y_priority_train"])

        results_by_model[model_name] = {
            "category": evaluate_classifier(
                category_model,
                data["X_test"],
                data["y_category_test"],
                "{} category classifier".format(model_name),
            ),
            "priority": evaluate_classifier(
                priority_model,
                data["X_test"],
                data["y_priority_test"],
                "{} priority classifier".format(model_name),
            ),
        }

        base_name = model_file_names[model_name]
        category_file = MODELS_FOLDER / (base_name + "_category.joblib")
        priority_file = MODELS_FOLDER / (base_name + "_priority.joblib")
        joblib.dump(category_model, category_file)
        joblib.dump(priority_model, priority_file)
        print("Saved category model:", category_file)
        print("Saved priority model:", priority_file)

    v2_results = {
        "version": "V2 experiments with V1 baseline comparison",
        "dataset": "synthetic educational sample data",
        "test_size": test_size,
        "random_state": random_state,
        "reproducibility": data["reproducibility"],
        "averaging": "macro (each class has equal weight)",
        "models": results_by_model,
    }

    results_file = MODELS_FOLDER / "v2_evaluation.json"
    with results_file.open("w", encoding="utf-8") as json_file:
        json.dump(v2_results, json_file, indent=2)
    print("\nSaved V2 evaluation results:", results_file)

    write_comparison_report(results_by_model)

    print("\nBest model by measured macro F1:")
    for task_name in ("category", "priority"):
        score, model_names = best_model_summary(results_by_model, task_name)
        print("{}: {} ({:.4f})".format(task_name, ", ".join(model_names), score))

    print(
        "\nThe dataset is synthetic educational data; these scores do not "
        "represent real-world performance."
    )


if __name__ == "__main__":
    main()
