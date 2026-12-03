"""Read saved evaluation JSON files and render the Streamlit dashboard."""

import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st

from src.preprocess import DEFAULT_CSV_FILE, get_reproducibility_metadata
from src.ui import apply_global_styles


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
DEFAULT_MODELS_FOLDER = PROJECT_FOLDER / "models"
EVALUATION_FILES = {
    "V1": "v1_evaluation.json",
    "V2": "v2_evaluation.json",
    "V3": "v3_evaluation.json",
}
METRICS = [
    ("accuracy", "Accuracy", None),
    ("precision_macro", "Macro Precision", None),
    ("recall_macro", "Macro Recall", None),
    ("f1_macro", "Macro F1-score", None),
    ("precision_weighted", "Weighted Precision", "precision"),
    ("recall_weighted", "Weighted Recall", "recall"),
    ("f1_weighted", "Weighted F1-score", "f1-score"),
]


def load_evaluations(models_folder=DEFAULT_MODELS_FOLDER):
    """Load whatever V1/V2/V3 evaluation JSON files are available."""
    models_folder = Path(models_folder)
    evaluations = {}
    messages = {}

    for version, filename in EVALUATION_FILES.items():
        evaluation_file = models_folder / filename
        if not evaluation_file.is_file():
            messages[version] = "{} was not found.".format(filename)
            continue

        try:
            with evaluation_file.open(encoding="utf-8") as json_file:
                data = json.load(json_file)
            if not isinstance(data, dict):
                messages[version] = "{} does not contain a JSON object.".format(
                    filename
                )
                continue
            evaluations[version] = data
        except (OSError, ValueError):
            messages[version] = "{} could not be read as valid JSON.".format(filename)

    return evaluations, messages


def _metric_value(metrics, key):
    """Return a finite numeric metric, or None when it is missing/invalid."""
    value = metrics.get(key) if isinstance(metrics, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def _comparison_metric(metrics, key, report_key=None):
    """Read a saved aggregate metric, falling back to its report average."""
    direct_value = _metric_value(metrics, key)
    if direct_value is not None:
        return direct_value

    report = metrics.get("classification_report", {})
    if not isinstance(report, dict):
        return None
    average_name = "weighted avg" if report_key else "macro avg"
    average = report.get(average_name, {})
    if not isinstance(average, dict):
        return None
    value = average.get(report_key or key.removesuffix("_macro"))
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value):
        return None
    return float(value)


def _format_percentage(value):
    """Format a 0–1 score consistently as a percentage."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "Unavailable"
    if not math.isfinite(value):
        return "Unavailable"
    return "{:.2f}%".format(value * 100)


def _format_support(value):
    """Format the class support as a count, not a percentage."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return "Unavailable"
    return str(int(value)) if float(value).is_integer() else str(value)


def _version_rows(evaluations, task_name):
    """Normalize the actual V1, V2, and V3 JSON shapes for one task."""
    rows = []
    v1 = evaluations.get("V1", {})
    v2_models = evaluations.get("V2", {}).get("models", {})
    v1_metrics = v1.get(task_name)
    if not isinstance(v1_metrics, dict) and isinstance(v2_models, dict):
        # V2's saved comparison also contains the V1 baseline metrics.
        v1_baseline = v2_models.get("Logistic Regression (V1)", {})
        v1_metrics = (
            v1_baseline.get(task_name) if isinstance(v1_baseline, dict) else None
        )
    if isinstance(v1_metrics, dict):
        algorithm = v1.get("model")
        algorithm_labels = {
            "LogisticRegression": "Logistic Regression",
            "Logistic Regression": "Logistic Regression",
        }
        algorithm = algorithm_labels.get(algorithm, algorithm or "algorithm unavailable")
        rows.append(
            {
                "label": "V1 — {}".format(algorithm),
                "metrics": v1_metrics,
                "version": "V1",
            }
        )

    if isinstance(v2_models, dict):
        for model_name, model_results in v2_models.items():
            # V2's file also repeats V1 baseline metrics; the V1 file is the source
            # for the baseline row, so avoid showing that same row twice.
            if "(V1)" in model_name or "V1" in model_name:
                continue
            task_metrics = model_results.get(task_name) if isinstance(model_results, dict) else None
            if isinstance(task_metrics, dict):
                rows.append(
                    {
                        "label": model_name,
                        "metrics": task_metrics,
                        "version": "V2",
                    }
                )

    v3 = evaluations.get("V3", {})
    v3_metrics = v3.get("test_evaluation", {}).get(task_name)
    if not isinstance(v3_metrics, dict):
        # The saved V3 artifact also has a comparison block. Use its V3 row only
        # as a fallback when test_evaluation is absent or incomplete.
        comparison = v3.get("comparison", {})
        if isinstance(comparison, dict):
            for name, model_results in comparison.items():
                if "V3" not in name and "Tuned" not in name:
                    continue
                candidate = model_results.get(task_name) if isinstance(model_results, dict) else None
                if isinstance(candidate, dict):
                    v3_metrics = candidate
                    break

    if isinstance(v3_metrics, dict):
        selected_models = v3.get("selected_models", {})
        selected_algorithm = (
            selected_models.get(task_name) if isinstance(selected_models, dict) else None
        )
        readable_algorithm = (
            selected_algorithm.replace("_", " ").title()
            if isinstance(selected_algorithm, str)
            else "selected algorithm unavailable"
        )
        rows.append(
            {
                "label": "V3 — Tuned {}".format(readable_algorithm),
                "metrics": v3_metrics,
                "version": "V3",
            }
        )

    return rows


def _show_confusion_matrices(rows, task_title):
    """Display each saved confusion matrix with labels from its JSON result."""
    st.subheader("{} confusion matrices".format(task_title))
    found_matrix = False

    for row in rows:
        metrics = row["metrics"]
        matrix = metrics.get("confusion_matrix")
        if not isinstance(matrix, list):
            continue

        found_matrix = True
        labels = metrics.get("confusion_matrix_labels")
        with st.expander(row["label"]):
            if not isinstance(labels, list) or len(labels) != len(matrix):
                st.info(
                    "This saved matrix has no matching class labels; the raw "
                    "matrix values are shown without assigning labels."
                )
                st.write(matrix)
                continue

            try:
                matrix_table = pd.DataFrame(matrix, index=labels, columns=labels)
                st.caption("Rows are actual labels; columns are predicted labels.")
                st.dataframe(matrix_table, width="stretch")
            except (ValueError, TypeError):
                st.info("This saved confusion matrix has an invalid shape.")
                st.write(matrix)

    if not found_matrix:
        st.info("No confusion matrix is available for this task.")


def _render_classification_reports(rows, task_title):
    """Show saved class-by-class measures and both aggregate averages."""
    st.subheader("Per-class results and averages")
    for row in rows:
        metrics = row["metrics"]
        report = metrics.get("classification_report")
        labels = metrics.get("confusion_matrix_labels", [])
        with st.expander(row["label"] + " — " + task_title):
            if not isinstance(report, dict) or not labels:
                st.info("No per-class classification report was saved for this model.")
                continue

            report_rows = []
            for label in labels:
                class_metrics = report.get(label)
                if not isinstance(class_metrics, dict):
                    continue
                report_rows.append(
                    {
                        "Class": label,
                        "Precision": _format_percentage(class_metrics.get("precision")),
                        "Recall": _format_percentage(class_metrics.get("recall")),
                        "F1-score": _format_percentage(class_metrics.get("f1-score")),
                        "Support (test examples)": _format_support(class_metrics.get("support")),
                    }
                )

            for average_name, display_name in (
                ("macro avg", "Macro average"),
                ("weighted avg", "Weighted average"),
            ):
                average_metrics = report.get(average_name)
                if not isinstance(average_metrics, dict):
                    continue
                report_rows.append(
                    {
                        "Class": display_name,
                        "Precision": _format_percentage(average_metrics.get("precision")),
                        "Recall": _format_percentage(average_metrics.get("recall")),
                        "F1-score": _format_percentage(average_metrics.get("f1-score")),
                        "Support (test examples)": _format_support(average_metrics.get("support")),
                    }
                )

            if report_rows:
                st.dataframe(pd.DataFrame(report_rows), hide_index=True, width="stretch")
            else:
                st.info("The saved classification report has no class-level scores.")


def _render_task_section(evaluations, task_name, task_title):
    """Show one task's metric comparison, chart, and confusion matrices."""
    st.header(task_title)
    rows = _version_rows(evaluations, task_name)

    if not rows:
        st.info("No evaluation results are available for this task yet.")
        return

    table_rows = []
    chart_rows = []
    for row in rows:
        table_row = {"Model version / algorithm": row["label"]}
        macro_f1 = _comparison_metric(row["metrics"], "f1_macro")
        chart_row = {
            "Model version / algorithm": row["label"],
            "Macro F1-score (%)": None if macro_f1 is None else macro_f1 * 100,
        }
        for metric_key, readable_name, report_key in METRICS:
            value = _comparison_metric(row["metrics"], metric_key, report_key)
            table_row[readable_name] = _format_percentage(value)
        table_rows.append(table_row)
        if chart_row["Macro F1-score (%)"] is not None:
            chart_rows.append(chart_row)

    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")
    missing_metrics = [
        row["label"]
        for row in rows
        if any(
            _comparison_metric(row["metrics"], key, report_key) is None
            for key, _, report_key in METRICS
        )
    ]
    if missing_metrics:
        st.caption(
            "Unavailable means that metric was missing or invalid in the saved "
            "evaluation JSON for: {}.".format(", ".join(missing_metrics))
        )

    available_f1 = [
        (row["label"], _comparison_metric(row["metrics"], "f1_macro"))
        for row in rows
    ]
    available_f1 = [(label, score) for label, score in available_f1 if score is not None]
    if available_f1:
        best_score = max(score for _, score in available_f1)
        tied_models = [
            label
            for label, score in available_f1
            if math.isclose(score, best_score, rel_tol=0.0, abs_tol=1e-12)
        ]
        st.info(
            "Top held-out macro F1: {} — {} {}.".format(
                _format_percentage(best_score),
                "tied between" if len(tied_models) > 1 else "achieved by",
                ", ".join(tied_models),
            )
        )

    if chart_rows:
        chart_data = pd.DataFrame(chart_rows).set_index("Model version / algorithm")
        st.subheader("Macro F1 comparison (%)")
        st.bar_chart(
            chart_data,
            horizontal=True,
            color="#2563EB",
            x_label="Macro F1-score (%)",
            y_label="Model version / algorithm",
        )
    else:
        st.info("No numeric metrics are available to chart for this task.")

    _render_classification_reports(rows, task_title)
    _show_confusion_matrices(rows, task_title)


def _render_v3_tuning(evaluations):
    """Display V3 selected algorithms, hyperparameters, and CV scores."""
    st.header("V3 tuning details")
    v3 = evaluations.get("V3")
    if not isinstance(v3, dict):
        st.info("V3 tuning details are unavailable because its evaluation file is missing.")
        return

    cv_info = v3.get("cross_validation", {})
    if isinstance(cv_info, dict) and cv_info:
        folds = cv_info.get("folds")
        scoring = cv_info.get("scoring")
        if folds is not None or scoring:
            st.caption(
                "Saved cross-validation settings: {} folds; scoring: {}.".format(
                    folds if folds is not None else "unavailable",
                    scoring if scoring else "unavailable",
                )
            )

    selected_models = v3.get("selected_models", {})
    tuning_details = v3.get("tuning_details", {})
    for task_name, task_title in (
        ("category", "Category prediction"),
        ("priority", "Priority prediction"),
    ):
        task_tuning = tuning_details.get(task_name) if isinstance(tuning_details, dict) else None
        if not isinstance(task_tuning, dict) or not task_tuning:
            st.info("{}: no tuning details were saved.".format(task_title))
            continue

        selected = selected_models.get(task_name) if isinstance(selected_models, dict) else None
        if selected:
            st.markdown(
                "**{} selected algorithm:** {}".format(
                    task_title,
                    selected.replace("_", " ").title(),
                )
            )

        algorithm_rows = []
        for algorithm_name, details in task_tuning.items():
            if not isinstance(details, dict):
                continue
            algorithm_rows.append(
                {
                    "Algorithm": algorithm_name.replace("_", " ").title(),
                    "Best CV macro F1": _format_percentage(
                        details.get("best_cv_macro_f1")
                        if isinstance(details.get("best_cv_macro_f1"), (int, float))
                        else None
                    ),
                    "Best parameters": json.dumps(
                        details.get("best_parameters", "Unavailable"),
                        sort_keys=True,
                    ),
                }
            )
        if algorithm_rows:
            st.dataframe(pd.DataFrame(algorithm_rows), hide_index=True, width="stretch")

        # Candidate scores were saved for each hyperparameter combination.
        candidate_rows = []
        for algorithm_name, details in task_tuning.items():
            candidates = details.get("candidates", []) if isinstance(details, dict) else []
            if not isinstance(candidates, list):
                continue
            for candidate in candidates:
                if not isinstance(candidate, dict):
                    continue
                candidate_rows.append(
                    {
                        "Algorithm": algorithm_name.replace("_", " ").title(),
                        "Parameters": json.dumps(
                            candidate.get("parameters", "Unavailable"),
                            sort_keys=True,
                        ),
                        "Mean CV macro F1": candidate.get(
                            "mean_cv_macro_f1", "Unavailable"
                        ),
                        "CV standard deviation": candidate.get(
                            "std_cv_macro_f1", "Unavailable"
                        ),
                    }
                )
        if candidate_rows:
            for candidate_row in candidate_rows:
                for score_column in (
                    "Mean CV macro F1",
                    "CV standard deviation",
                ):
                    candidate_row[score_column] = _format_percentage(
                        candidate_row[score_column]
                        if isinstance(candidate_row[score_column], (int, float))
                        else None
                    )
            with st.expander("{} hyperparameter candidates".format(task_title)):
                st.dataframe(
                    pd.DataFrame(candidate_rows),
                    hide_index=True,
                    width="stretch",
                )


def _render_reproducibility(evaluations):
    """Show dataset hash, split settings, and the exact deterministic test IDs."""
    st.header("Reproducibility information")
    saved_metadata = {
        version: data.get("reproducibility")
        for version, data in evaluations.items()
        if isinstance(data.get("reproducibility"), dict)
    }

    split_source = next(iter(evaluations.values()), {})
    test_size = split_source.get("test_size", 0.2)
    random_state = split_source.get("random_state", 42)

    common_keys = (
        "dataset_file",
        "dataset_sha256",
        "dataset_rows",
        "row_id_column",
        "train_rows",
        "test_rows",
        "test_row_ids",
        "test_size",
        "random_state",
        "stratification",
    )
    saved_values_match = bool(saved_metadata) and all(
        all(metadata.get(key) == next(iter(saved_metadata.values())).get(key) for key in common_keys)
        for metadata in saved_metadata.values()
    )

    if saved_values_match and len(saved_metadata) == len(evaluations):
        metadata = next(iter(saved_metadata.values()))
        provenance_note = "Recorded by the model training pipeline."
    else:
        try:
            metadata = get_reproducibility_metadata(
                DEFAULT_CSV_FILE,
                test_size=test_size,
                random_state=random_state,
            )
        except (OSError, ValueError) as error:
            st.warning("Reproducibility metadata could not be prepared: {}".format(error))
            return

        provenance_note = (
            "Reconstructed from the current CSV and the saved split settings. "
            "The existing evaluation files do not contain a historical dataset "
            "fingerprint, so this cannot prove which exact CSV snapshot was used then."
        )
        st.warning(provenance_note)
        if saved_metadata:
            st.warning(
                "Saved reproducibility metadata is missing from some versions or "
                "does not match across versions. The details below describe the current CSV."
            )

    st.caption(provenance_note if saved_values_match else "Current dataset details")
    st.code(metadata.get("dataset_sha256", "Unavailable"), language=None)
    st.caption("SHA-256 fingerprint of the CSV file bytes.")

    split_rows = [
        {"Setting": "Dataset file", "Value": str(metadata.get("dataset_file", "Unavailable"))},
        {"Setting": "Dataset rows", "Value": str(metadata.get("dataset_rows", "Unavailable"))},
        {"Setting": "Training rows", "Value": str(metadata.get("train_rows", "Unavailable"))},
        {"Setting": "Test rows", "Value": str(metadata.get("test_rows", "Unavailable"))},
        {"Setting": "Test fraction", "Value": "{:.0f}%".format(float(metadata.get("test_size", 0)) * 100)},
        {"Setting": "Random state", "Value": str(metadata.get("random_state", "Unavailable"))},
        {"Setting": "Stratification", "Value": str(metadata.get("stratification", "Unavailable"))},
        {"Setting": "Row ID column", "Value": str(metadata.get("row_id_column", "Unavailable"))},
    ]
    st.dataframe(pd.DataFrame(split_rows), hide_index=True, width="stretch")

    test_row_ids = metadata.get("test_row_ids")
    if isinstance(test_row_ids, list):
        with st.expander("Test-set row IDs ({} rows)".format(len(test_row_ids))):
            st.dataframe(
                pd.DataFrame({metadata.get("row_id_column", "Row ID"): test_row_ids}),
                hide_index=True,
                width="stretch",
            )


def render_evaluation_dashboard(models_folder=None):
    """Render the evaluation dashboard using saved files only; never train."""
    apply_global_styles()
    if models_folder is None:
        models_folder = DEFAULT_MODELS_FOLDER
    st.title("Model Evaluation")
    st.markdown(
        '<p class="ops-subtitle">Review how the saved models classify incident categories and estimate incident priority.</p>',
        unsafe_allow_html=True,
    )
    st.info(
        "OpsLens AI evaluates two separate tasks: predicting an incident category "
        "and predicting an incident priority. The saved test results come from "
        "synthetic educational data. Even perfect scores here do not prove real-world accuracy."
    )

    evaluations, messages = load_evaluations(models_folder)
    for version, message in messages.items():
        st.warning("{} evaluation data unavailable: {}".format(version, message))

    if not evaluations:
        st.info("No evaluation files are available to display.")
        return

    with st.expander("How to read these metrics", expanded=False):
        st.markdown(
            "- **Accuracy:** the share of all test incidents classified correctly.\n"
            "- **Precision:** of the incidents predicted as a class, the share that "
            "really belonged to that class.\n"
            "- **Recall:** of the incidents actually in a class, the share the model found.\n"
            "- **F1-score:** combines precision and recall into one score.\n"
            "- **Macro average:** calculates a score per class, then weights every "
            "class equally.\n"
            "- **Weighted average:** combines class scores while giving larger test "
            "classes more weight.\n"
            "- **Support:** how many test incidents belong to a class.\n"
            "- **Confusion matrix:** rows are actual classes and columns are predicted "
            "classes. Correct predictions are on the diagonal.\n"
            "- **Tied models:** models with the same highest macro F1 have equal "
            "measured performance on this test set."
        )

    category_tab, priority_tab = st.tabs(
        ["Category Prediction", "Priority Prediction"]
    )
    with category_tab:
        _render_task_section(evaluations, "category", "Incident category prediction")
    with priority_tab:
        _render_task_section(evaluations, "priority", "Incident priority prediction")

    with st.expander("Advanced model and reproducibility details", expanded=False):
        _render_v3_tuning(evaluations)
        st.divider()
        _render_reproducibility(evaluations)
