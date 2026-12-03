"""Tune V3 models using training-only cross-validation, then evaluate once."""

import json
from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold

# Reuse the existing data split/TF-IDF code and common evaluation function.
from preprocess import prepare_data
from train_v1 import evaluate_classifier


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
MODELS_FOLDER = PROJECT_FOLDER / "models"
V1_RESULTS_FILE = MODELS_FOLDER / "v1_evaluation.json"
V2_RESULTS_FILE = MODELS_FOLDER / "v2_evaluation.json"


def load_previous_results():
    """Read earlier experiment settings and results without modifying them."""
    for results_file in (V1_RESULTS_FILE, V2_RESULTS_FILE):
        if not results_file.exists():
            raise FileNotFoundError(
                "Missing {}. Complete V1 and V2 before running V3.".format(
                    results_file.name
                )
            )

    with V1_RESULTS_FILE.open(encoding="utf-8") as json_file:
        v1_results = json.load(json_file)
    with V2_RESULTS_FILE.open(encoding="utf-8") as json_file:
        v2_results = json.load(json_file)

    # V2 stores the same split settings used by V1. Verify this before reusing it.
    for setting in ("test_size", "random_state"):
        if v1_results.get(setting) != v2_results.get(setting):
            raise ValueError(
                "V1 and V2 use different {} values; a fair V3 comparison "
                "cannot be made.".format(setting)
            )

    return v1_results, v2_results


def tune_task(features_train, labels_train, task_name, cv_splitter):
    """Compare small Logistic Regression and Random Forest parameter grids."""
    model_grids = {
        "logistic_regression": (
            LogisticRegression(max_iter=1000, random_state=42),
            {
                "C": [0.1, 1.0, 10.0],
                "class_weight": [None, "balanced"],
            },
        ),
        "random_forest": (
            RandomForestClassifier(random_state=42),
            {
                "n_estimators": [100, 200],
                "max_depth": [None, 20],
                "min_samples_leaf": [1, 2],
            },
        ),
    }

    searches = {}
    tuning_details = {}

    for model_name, (model, parameter_grid) in model_grids.items():
        print("\nTuning {} for {}...".format(model_name, task_name))
        search = GridSearchCV(
            estimator=model,
            param_grid=parameter_grid,
            scoring="f1_macro",
            cv=cv_splitter,
            refit=True,
            n_jobs=1,
            return_train_score=False,
        )

        # GridSearchCV receives training features and training labels only.
        search.fit(features_train, labels_train)
        searches[model_name] = search

        # Keep each candidate's actual cross-validation score for the report.
        candidate_results = []
        for index, parameters in enumerate(search.cv_results_["params"]):
            candidate_results.append(
                {
                    "parameters": parameters,
                    "mean_cv_macro_f1": float(
                        search.cv_results_["mean_test_score"][index]
                    ),
                    "std_cv_macro_f1": float(
                        search.cv_results_["std_test_score"][index]
                    ),
                }
            )

        tuning_details[model_name] = {
            "best_parameters": search.best_params_,
            "best_cv_macro_f1": float(search.best_score_),
            "candidates": candidate_results,
        }
        print("Best parameters:", search.best_params_)
        print("Best cross-validation macro F1: {:.4f}".format(search.best_score_))

    # Choose the algorithm by training-fold macro F1, never by test performance.
    selected_name = max(
        searches,
        key=lambda model_name: searches[model_name].best_score_,
    )
    selected_search = searches[selected_name]
    print("Selected for {}: {}".format(task_name, selected_name))

    return selected_name, selected_search, tuning_details


def write_comparison_report(all_results, tuning_details, selected_models, cv_folds):
    """Create a Markdown summary of test metrics and training-only tuning."""
    lines = [
        "# OpsLens AI V1, V2, and V3 Model Comparison",
        "",
        "All test metrics use the same held-out split. V3 hyperparameters and "
        "selected algorithms were chosen using training data only.",
        "Precision, recall, and F1 use macro averaging (equal weight per class).",
        "",
    ]

    for task_name, readable_name in [
        ("category", "Category prediction"),
        ("priority", "Priority prediction"),
    ]:
        lines.extend(
            [
                "## {}".format(readable_name),
                "",
                "| Version / model | Accuracy | Macro precision | Macro recall | Macro F1 |",
                "|---|---:|---:|---:|---:|",
            ]
        )

        for model_name, model_results in all_results.items():
            metrics = model_results[task_name]
            lines.append(
                "| {} | {:.4f} | {:.4f} | {:.4f} | {:.4f} |".format(
                    model_name,
                    metrics["accuracy"],
                    metrics["precision_macro"],
                    metrics["recall_macro"],
                    metrics["f1_macro"],
                )
            )

        selected_algorithm = selected_models[task_name]
        selected_tuning = tuning_details[task_name][selected_algorithm]
        lines.extend(
            [
                "",
                "V3 selected **{}** using {}-fold training-only cross-validation "
                "macro F1 of **{:.4f}**. Best parameters: `{}`.".format(
                    selected_algorithm,
                    cv_folds,
                    selected_tuning["best_cv_macro_f1"],
                    json.dumps(selected_tuning["best_parameters"], sort_keys=True),
                ),
                "",
                "### V3 cross-validation search results",
                "",
                "| Algorithm | Parameters | Mean CV macro F1 | Standard deviation |",
                "|---|---|---:|---:|",
            ]
        )

        for algorithm_name, algorithm_details in tuning_details[task_name].items():
            for candidate in algorithm_details["candidates"]:
                lines.append(
                    "| {} | `{}` | {:.4f} | {:.4f} |".format(
                        algorithm_name,
                        json.dumps(candidate["parameters"], sort_keys=True),
                        candidate["mean_cv_macro_f1"],
                        candidate["std_cv_macro_f1"],
                    )
                )
        lines.append("")

    lines.extend(
        [
            "## Dataset note",
            "",
            "The dataset is synthetic educational sample data. Its scores do not "
            "demonstrate real-world performance.",
            "",
        ]
    )

    report_file = MODELS_FOLDER / "v3_comparison.md"
    report_file.write_text("\n".join(lines), encoding="utf-8")
    print("\nSaved comparison report:", report_file)


def main():
    """Run both task-specific searches, final test evaluations, and saves."""
    MODELS_FOLDER.mkdir(parents=True, exist_ok=True)
    v1_results, v2_results = load_previous_results()

    test_size = v1_results["test_size"]
    random_state = v1_results["random_state"]
    data = prepare_data(test_size=test_size, random_state=random_state)

    cv_folds = 5
    cv_splitter = StratifiedKFold(
        n_splits=cv_folds,
        shuffle=True,
        random_state=random_state,
    )

    category_algorithm, category_search, category_tuning = tune_task(
        data["X_train"],
        data["y_category_train"],
        "category prediction",
        cv_splitter,
    )
    priority_algorithm, priority_search, priority_tuning = tune_task(
        data["X_train"],
        data["y_priority_train"],
        "priority prediction",
        cv_splitter,
    )

    selected_models = {
        "category": category_algorithm,
        "priority": priority_algorithm,
    }
    tuning_details = {
        "category": category_tuning,
        "priority": priority_tuning,
    }

    # These estimators were refit on all training examples by GridSearchCV.
    category_model = category_search.best_estimator_
    priority_model = priority_search.best_estimator_

    # Evaluate the selected models on the held-out test data only after tuning.
    v3_test_results = {
        "category": evaluate_classifier(
            category_model,
            data["X_test"],
            data["y_category_test"],
            "V3 selected category model ({})".format(category_algorithm),
        ),
        "priority": evaluate_classifier(
            priority_model,
            data["X_test"],
            data["y_priority_test"],
            "V3 selected priority model ({})".format(priority_algorithm),
        ),
    }

    # Add V1, V2, and V3 test metrics into the same in-memory comparison.
    all_results = {
        "Logistic Regression (V1)": {
            "category": v1_results["category"],
            "priority": v1_results["priority"],
        },
        "Random Forest (V2)": {
            "category": v2_results["models"]["Random Forest (V2)"]["category"],
            "priority": v2_results["models"]["Random Forest (V2)"]["priority"],
        },
        "Multinomial Naive Bayes (V2)": {
            "category": v2_results["models"]["Multinomial Naive Bayes (V2)"]["category"],
            "priority": v2_results["models"]["Multinomial Naive Bayes (V2)"]["priority"],
        },
        "Tuned models (V3; selected per task)": {
            "category": v3_test_results["category"],
            "priority": v3_test_results["priority"],
        },
    }

    # Save separate V3 models so V1/V2 artifacts remain untouched.
    category_model_file = MODELS_FOLDER / (
        "v3_category_{}.joblib".format(category_algorithm)
    )
    priority_model_file = MODELS_FOLDER / (
        "v3_priority_{}.joblib".format(priority_algorithm)
    )
    vectorizer_file = MODELS_FOLDER / "v3_tfidf_vectorizer.joblib"
    joblib.dump(category_model, category_model_file)
    joblib.dump(priority_model, priority_model_file)
    joblib.dump(data["vectorizer"], vectorizer_file)

    v3_results = {
        "version": "V3 tuned models",
        "dataset": "synthetic educational sample data",
        "test_size": test_size,
        "random_state": random_state,
        "reproducibility": data["reproducibility"],
        "cross_validation": {
            "folds": cv_folds,
            "scoring": "f1_macro",
            "selection_data": "training split only",
        },
        "averaging": "macro (each class has equal weight)",
        "selected_models": selected_models,
        "tuning_details": tuning_details,
        "test_evaluation": v3_test_results,
        "comparison": all_results,
        "saved_models": {
            "category": category_model_file.name,
            "priority": priority_model_file.name,
            "vectorizer": vectorizer_file.name,
        },
    }

    results_file = MODELS_FOLDER / "v3_evaluation.json"
    with results_file.open("w", encoding="utf-8") as json_file:
        json.dump(v3_results, json_file, indent=2)
    print("\nSaved V3 tuning and evaluation results:", results_file)

    write_comparison_report(all_results, tuning_details, selected_models, cv_folds)
    print("\nV3 selected category model:", category_algorithm)
    print("V3 selected priority model:", priority_algorithm)
    print(
        "\nThe dataset is synthetic educational data; these scores do not "
        "demonstrate real-world performance."
    )


if __name__ == "__main__":
    main()
