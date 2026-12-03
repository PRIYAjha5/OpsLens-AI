"""Automated tests for OpsLens AI. Groq calls are mocked in every test."""

import json
import os
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from groq import APIConnectionError, APITimeoutError, APIStatusError

from src import dashboard, database, evaluation_dashboard, incident_views, prediction, root_cause
from src.preprocess import (
    clean_description,
    get_reproducibility_metadata,
    prepare_data,
)


PROJECT_FOLDER = Path(__file__).resolve().parents[1]


class TestPreprocessingAndInput(unittest.TestCase):
    def test_description_is_lowercase_punctuation_cleaned_and_trimmed(self):
        self.assertEqual(
            clean_description("  VPN--Connection!   FAILS. "),
            "vpn connection fails",
        )

    def test_empty_and_punctuation_only_descriptions_are_rejected(self):
        self.assertIsNotNone(prediction.validate_description("  "))
        self.assertIsNotNone(prediction.validate_description("!!! ..."))

    def test_short_description_is_rejected_and_valid_description_is_accepted(self):
        self.assertIn("at least 10 characters", prediction.validate_description("DB down"))
        self.assertIsNone(
            prediction.validate_description("Database connection has failed")
        )


class TestSavedModels(unittest.TestCase):
    def test_saved_v3_models_load_and_predict_both_labels(self):
        models = prediction.load_v3_models()
        self.assertEqual(
            set(models), {"category_model", "priority_model", "vectorizer"}
        )

        examples = {
            "Network": "The office VPN disconnects and users cannot reach internal services.",
            "Database": "The customer database connection times out during order processing.",
            "Auth": "Employees cannot sign in because single sign-on rejects their passwords.",
            "UI": "The dashboard is blank and its save button does not respond.",
        }
        for expected_category, description in examples.items():
            category, priority = prediction.predict_incident(
                description,
                models["category_model"],
                models["priority_model"],
                models["vectorizer"],
            )
            self.assertEqual(category, expected_category)
            self.assertIn(priority, {"P1", "P2", "P3", "P4"})

    def test_missing_model_artifacts_raise_a_clear_error(self):
        with tempfile.TemporaryDirectory() as temporary_folder:
            missing_file = Path(temporary_folder) / "missing.joblib"
            with patch.object(prediction, "CATEGORY_MODEL_FILE", missing_file):
                with patch.object(prediction, "PRIORITY_MODEL_FILE", missing_file):
                    with patch.object(prediction, "VECTORIZER_FILE", missing_file):
                        with self.assertRaisesRegex(FileNotFoundError, "not found"):
                            prediction.load_v3_models()

    def test_corrupt_model_error_does_not_expose_loader_details(self):
        with patch.object(
            prediction.joblib,
            "load",
            side_effect=ValueError("PRIVATE_PICKLE_LOADER_DETAIL"),
        ):
            with self.assertRaises(prediction.ModelArtifactError) as raised:
                prediction.load_v3_models()

        self.assertIn("could not be loaded", str(raised.exception))
        self.assertIn("corrupted", str(raised.exception))
        self.assertNotIn("PRIVATE_PICKLE_LOADER_DETAIL", str(raised.exception))


class TestSQLiteDatabase(unittest.TestCase):
    def test_missing_database_is_created_and_table_initialized(self):
        with tempfile.TemporaryDirectory() as temporary_folder:
            database_file = Path(temporary_folder) / "nested" / "incidents.db"
            self.assertFalse(database_file.exists())

            database.initialize_database(database_file)

            self.assertTrue(database_file.is_file())
            with sqlite3.connect(str(database_file)) as connection:
                columns = [
                    row[1]
                    for row in connection.execute("PRAGMA table_info(incidents)")
                ]
            self.assertEqual(
                columns,
                [
                    "id",
                    "description",
                    "predicted_category",
                    "predicted_priority",
                    "created_at",
                ],
            )

    def test_incidents_save_and_are_returned_newest_first(self):
        with tempfile.TemporaryDirectory() as temporary_folder:
            database_file = Path(temporary_folder) / "incidents.db"
            first_id = database.save_incident(
                "First test incident", "Network", "P2", database_file
            )
            second_id = database.save_incident(
                "Second test incident", "Database", "P1", database_file
            )

            incidents = database.get_all_incidents(database_file)

            self.assertEqual(len(incidents), 2)
            self.assertEqual(incidents[0]["id"], second_id)
            self.assertGreater(second_id, first_id)
            self.assertEqual(incidents[0]["predicted_category"], "Database")


class TestDashboardData(unittest.TestCase):
    def test_empty_database_metrics_are_zero_with_complete_chart_categories(self):
        result = dashboard.calculate_dashboard_data([])
        self.assertEqual((result["total"], result["p1"], result["p2"]), (0, 0, 0))
        self.assertEqual(list(result["category_counts"].index), dashboard.CATEGORY_ORDER)
        self.assertEqual(list(result["priority_counts"].index), dashboard.PRIORITY_ORDER)
        self.assertTrue((result["category_counts"] == 0).all())
        self.assertTrue((result["priority_counts"] == 0).all())

    def test_dashboard_counts_are_calculated_from_saved_incident_rows(self):
        rows = [
            {"predicted_category": "Network", "predicted_priority": "P1"},
            {"predicted_category": "Database", "predicted_priority": "P2"},
            {"predicted_category": "Network", "predicted_priority": "P2"},
        ]
        result = dashboard.calculate_dashboard_data(rows)
        self.assertEqual((result["total"], result["p1"], result["p2"]), (3, 1, 2))
        self.assertEqual(result["category_counts"]["Network"], 2)
        self.assertEqual(result["category_counts"]["Database"], 1)

    def test_recent_incidents_table_limits_rows_and_escapes_long_descriptions(self):
        rows = [
            {
                "description": "<script>alert('x')</script> " + ("database timeout " * 20),
                "predicted_category": "Database",
                "predicted_priority": "P1",
                "created_at": "2026-12-03 10:00:00",
            }
            for _ in range(6)
        ]

        table_html = dashboard.build_recent_incidents_html(rows)

        self.assertEqual(table_html.count("<tr>"), 6)  # Header plus five incidents.
        self.assertIn("&lt;script&gt;", table_html)
        self.assertNotIn("<script>", table_html)
        self.assertIn("…", table_html)
        self.assertIn("#FEE2E2", table_html)

    def test_dashboard_submit_button_navigates_to_submission_page(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(PROJECT_FOLDER / "app.py")).run()
        self.assertFalse(app.exception)
        self.assertEqual([item.value for item in app.title], ["Incident Overview"])
        self.assertEqual(len(app.text_input), 0)
        app.button[0].click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.sidebar.radio[0].value, "Submit Incident")


class TestIncidentSubmissionPresentation(unittest.TestCase):
    def test_root_cause_response_is_split_into_labeled_sections(self):
        response = (
            "1. Possible root cause: DNS failure.\n"
            "2. Technical explanation: Name lookup did not complete.\n"
            "3. Recommended troubleshooting steps: Check resolver logs.\n"
            "4. Suggested solution: Restore the resolver configuration."
        )

        sections = incident_views.split_root_cause_sections(response)

        self.assertEqual(
            list(sections),
            [
                "Possible root cause",
                "Technical explanation",
                "Recommended troubleshooting steps",
                "Suggested solution",
            ],
        )
        self.assertEqual(sections["Possible root cause"], "DNS failure.")


class TestIncidentHistoryPresentation(unittest.TestCase):
    def test_category_and_priority_filters_combine(self):
        incidents = [
            {"id": 1, "predicted_category": "Network", "predicted_priority": "P1"},
            {"id": 2, "predicted_category": "Network", "predicted_priority": "P2"},
            {"id": 3, "predicted_category": "Database", "predicted_priority": "P1"},
        ]

        filtered = incident_views.filter_history_incidents(
            incidents, category="Network", priority="P1"
        )

        self.assertEqual([incident["id"] for incident in filtered], [1])
        self.assertEqual(incident_views.filter_history_incidents(incidents), incidents)

    def test_history_table_includes_details_and_escapes_saved_text(self):
        table = incident_views.build_history_table_html(
            [
                {
                    "id": 14,
                    "description": "<script>" + ("network outage " * 20),
                    "predicted_category": "Network",
                    "predicted_priority": "P1",
                    "created_at": "2026-12-03 10:00:00",
                }
            ]
        )

        self.assertIn("#14", table)
        self.assertIn("Read full description", table)
        self.assertIn("&lt;script&gt;", table)
        self.assertNotIn("<script>", table)
        self.assertIn("#FEE2E2", table)


class TestGroqRootCause(unittest.TestCase):
    def setUp(self):
        self.request = httpx.Request(
            "POST", "https://api.groq.com/openai/v1/chat/completions"
        )

    @staticmethod
    def mock_completion(content):
        message = SimpleNamespace(content=content)
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])

    def test_missing_key_returns_safe_configuration_error(self):
        # An explicitly empty process variable takes precedence over local .env.
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
            with self.assertRaises(root_cause.MissingGroqAPIKeyError) as raised:
                root_cause.generate_root_cause("VPN is offline", "Network", "P1")
        self.assertIn("GROQ_API_KEY", str(raised.exception))

    def test_successful_response_uses_the_documented_model(self):
        completion = self.mock_completion(
            "Possible root cause: DNS failure.\n"
            "Technical explanation: hostname resolution failed.\n"
            "Recommended troubleshooting steps: check resolver logs.\n"
            "Suggested solution: repair the resolver configuration."
        )
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=unittest.mock.Mock(return_value=completion))
            )
        )
        with patch.dict(os.environ, {"GROQ_API_KEY": "unit-test-only-token"}):
            with patch.object(root_cause, "Groq", return_value=client) as groq_factory:
                result = root_cause.generate_root_cause(
                    "VPN cannot resolve internal services", "Network", "P2"
                )

        self.assertIn("Possible root cause", result)
        self.assertEqual(
            groq_factory.return_value.chat.completions.create.call_args.kwargs[
                "model"
            ],
            root_cause.GROQ_MODEL,
        )
        self.assertEqual(root_cause.GROQ_MODEL, "llama-3.3-70b-versatile")

    def test_timeout_connection_and_status_errors_are_sanitized(self):
        failures = [
            (APITimeoutError(request=self.request), "timed out"),
            (APIConnectionError(request=self.request), "could not be reached"),
            (
                APIStatusError(
                    "PRIVATE_TEST_ERROR_DETAILS",
                    response=httpx.Response(401, request=self.request),
                    body={},
                ),
                "returned an error",
            ),
        ]
        for api_error, safe_message in failures:
            with self.subTest(error_type=type(api_error).__name__):
                client = SimpleNamespace(
                    chat=SimpleNamespace(
                        completions=SimpleNamespace(
                            create=unittest.mock.Mock(side_effect=api_error)
                        )
                    )
                )
                with patch.dict(
                    os.environ, {"GROQ_API_KEY": "unit-test-only-token"}
                ):
                    with patch.object(root_cause, "Groq", return_value=client):
                        with self.assertRaises(root_cause.RootCauseError) as raised:
                            root_cause.generate_root_cause(
                                "VPN is offline", "Network", "P1"
                            )
                self.assertIn(safe_message, str(raised.exception))
                self.assertNotIn("PRIVATE_TEST_ERROR_DETAILS", str(raised.exception))
                self.assertNotIn("unit-test-only-token", str(raised.exception))

    def test_empty_llm_response_is_reported(self):
        client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=unittest.mock.Mock(return_value=SimpleNamespace(choices=[]))
                )
            )
        )
        with patch.dict(os.environ, {"GROQ_API_KEY": "unit-test-only-token"}):
            with patch.object(root_cause, "Groq", return_value=client):
                with self.assertRaisesRegex(root_cause.RootCauseError, "empty response"):
                    root_cause.generate_root_cause("VPN is offline", "Network", "P1")


class TestEvaluationArtifacts(unittest.TestCase):
    def test_actual_evaluation_files_and_task_metrics_load(self):
        evaluations, messages = evaluation_dashboard.load_evaluations()
        self.assertEqual(set(evaluations), {"V1", "V2", "V3"})
        self.assertEqual(messages, {})
        self.assertEqual(len(evaluation_dashboard._version_rows(evaluations, "category")), 4)
        self.assertEqual(len(evaluation_dashboard._version_rows(evaluations, "priority")), 4)
        self.assertEqual(
            evaluations["V3"]["selected_models"],
            {"category": "logistic_regression", "priority": "logistic_regression"},
        )

    def test_saved_classification_reports_supply_macro_and_weighted_scores(self):
        evaluations, _ = evaluation_dashboard.load_evaluations()
        priority_rows = evaluation_dashboard._version_rows(evaluations, "priority")
        naive_bayes = next(
            row for row in priority_rows if "Naive Bayes" in row["label"]
        )
        self.assertEqual(
            evaluation_dashboard._comparison_metric(
                naive_bayes["metrics"], "precision_weighted", "precision"
            ),
            naive_bayes["metrics"]["classification_report"]["weighted avg"][
                "precision"
            ],
        )
        self.assertEqual(evaluation_dashboard._format_percentage(1.0), "100.00%")
        self.assertEqual(
            evaluation_dashboard._format_percentage(
                naive_bayes["metrics"]["f1_macro"]
            ),
            "97.91%",
        )

    def test_evaluation_page_shows_class_reports_weighted_scores_and_ties(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(PROJECT_FOLDER / "app.py")).run()
        app.sidebar.radio[0].set_value("Model Evaluation").run()
        self.assertFalse(app.exception)

        comparison_tables = [
            table.value
            for table in app.dataframe
            if "Model version / algorithm" in table.value.columns
        ]
        self.assertEqual(len(comparison_tables), 2)
        self.assertIn("Weighted Precision", comparison_tables[0].columns)
        self.assertEqual(comparison_tables[1].iloc[2]["Accuracy"], "97.50%")
        for table in comparison_tables:
            for column in table.columns[1:]:
                self.assertTrue(
                    table[column].map(
                        lambda value: value == "Unavailable"
                        or (isinstance(value, str) and value.endswith("%"))
                    ).all()
                )

        class_tables = [
            table.value
            for table in app.dataframe
            if "Support (test examples)" in table.value.columns
        ]
        self.assertEqual(len(class_tables), 8)
        self.assertEqual(class_tables[0].iloc[0]["Precision"], "100.00%")
        self.assertIn("Macro average", class_tables[0]["Class"].tolist())
        self.assertIn("Weighted average", class_tables[0]["Class"].tolist())

        confusion_tables = [
            table.value
            for table in app.dataframe
            if "Model version / algorithm" not in table.value.columns
            and "Support (test examples)" not in table.value.columns
            and len(table.value.columns) == 4
            and set(table.value.columns).issubset({"Auth", "Database", "Network", "UI", "P1", "P2", "P3", "P4"})
        ]
        self.assertEqual(len(confusion_tables), 8)

        cv_tables = [
            table.value
            for table in app.dataframe
            if "Mean CV macro F1" in table.value.columns
        ]
        self.assertEqual(len(cv_tables), 2)
        self.assertTrue(
            cv_tables[0]["Mean CV macro F1"].map(
                lambda value: isinstance(value, str) and value.endswith("%")
            ).all()
        )

        page_messages = " ".join(item.value for item in app.info)
        self.assertIn("tied between", page_messages)
        self.assertIn("synthetic educational data", page_messages)
        self.assertEqual(
            [tab.label for tab in app.tabs],
            ["Category Prediction", "Priority Prediction"],
        )
        self.assertTrue(
            any(
                "Advanced model and reproducibility details" in item.label
                for item in app.expander
            )
        )
        self.assertTrue(
            any("historical dataset fingerprint" in item.value for item in app.warning)
        )
        self.assertTrue(any("Test-set row IDs" in item.label for item in app.expander))

    def test_reproducibility_metadata_matches_the_shared_deterministic_split(self):
        data = prepare_data()
        metadata = get_reproducibility_metadata()
        self.assertEqual(data["test_row_ids"], metadata["test_row_ids"])
        self.assertEqual(metadata["dataset_rows"], 200)
        self.assertEqual(metadata["train_rows"], 160)
        self.assertEqual(metadata["test_rows"], 40)
        self.assertEqual(metadata["test_size"], 0.2)
        self.assertEqual(metadata["random_state"], 42)
        self.assertEqual(metadata["stratification"], "category and priority together")
        self.assertEqual(len(metadata["dataset_sha256"]), 64)

    def test_missing_files_and_metrics_are_reported_without_inventing_values(self):
        with tempfile.TemporaryDirectory() as temporary_folder:
            evaluations, messages = evaluation_dashboard.load_evaluations(
                temporary_folder
            )
            self.assertEqual(evaluations, {})
            self.assertEqual(set(messages), {"V1", "V2", "V3"})

            partial_v1 = {
                "version": "V1",
                "model": "LogisticRegression",
                "category": {"accuracy": 0.75},
            }
            (Path(temporary_folder) / "v1_evaluation.json").write_text(
                json.dumps(partial_v1), encoding="utf-8"
            )
            evaluations, messages = evaluation_dashboard.load_evaluations(
                temporary_folder
            )
            rows = evaluation_dashboard._version_rows(evaluations, "category")
            self.assertEqual(evaluation_dashboard._metric_value(rows[0]["metrics"], "accuracy"), 0.75)
            self.assertIsNone(
                evaluation_dashboard._metric_value(rows[0]["metrics"], "f1_macro")
            )
            self.assertEqual(set(messages), {"V2", "V3"})


class TestSecurityConfiguration(unittest.TestCase):
    def test_env_is_ignored_and_example_contains_only_a_placeholder(self):
        ignore_rules = (PROJECT_FOLDER / ".gitignore").read_text(encoding="utf-8")
        self.assertIn(".env", ignore_rules.splitlines())
        self.assertIn(".env.*", ignore_rules.splitlines())
        self.assertIn("!.env.example", ignore_rules.splitlines())
        self.assertIn(".venv/", ignore_rules.splitlines())
        self.assertIn("venv/", ignore_rules.splitlines())
        self.assertIn("__pycache__/", ignore_rules.splitlines())
        self.assertIn("*.py[cod]", ignore_rules.splitlines())
        self.assertIn("secrets.toml", ignore_rules.splitlines())
        self.assertIn("*.pem", ignore_rules.splitlines())
        self.assertIn("*.key", ignore_rules.splitlines())
        example = (PROJECT_FOLDER / ".env.example").read_text(encoding="utf-8")
        self.assertIn("GROQ_API_KEY=your_groq_api_key_here", example.splitlines())
        self.assertIn("data/incidents.db", ignore_rules.splitlines())
        self.assertIn("*.db", ignore_rules.splitlines())
        self.assertIn("*.sqlite", ignore_rules.splitlines())
        self.assertIn("*.sqlite-*", ignore_rules.splitlines())
        self.assertIn("*.sqlite3", ignore_rules.splitlines())
        self.assertIn("*.sqlite3-*", ignore_rules.splitlines())
        self.assertIn(".streamlit/secrets.toml", ignore_rules.splitlines())
        streamlit_config = (PROJECT_FOLDER / ".streamlit" / "config.toml").read_text(
            encoding="utf-8"
        )
        self.assertIn("showSidebarNavigation = false", streamlit_config)
        self.assertFalse((PROJECT_FOLDER / "src" / "auth.py").exists())

        files_to_check = [
            PROJECT_FOLDER / "app.py",
            PROJECT_FOLDER / "README.md",
            PROJECT_FOLDER / ".env.example",
        ]
        files_to_check.extend((PROJECT_FOLDER / "pages").glob("*.py"))
        for path in files_to_check:
            contents = path.read_text(encoding="utf-8").lower()
            with self.subTest(filename=path.name):
                self.assertNotIn("opslens_username", contents)
                self.assertNotIn("opslens_password_hash", contents)
        for path in (PROJECT_FOLDER / "pages").glob("*.py"):
            contents = path.read_text(encoding="utf-8").lower()
            with self.subTest(filename=path.name):
                self.assertNotIn("require_authentication", contents)

    def test_source_and_documentation_have_no_groq_secret_pattern(self):
        key_pattern = re.compile(r"gsk_[A-Za-z0-9]{20,}")
        files_to_scan = [PROJECT_FOLDER / "app.py", PROJECT_FOLDER / "README.md"]
        files_to_scan.extend((PROJECT_FOLDER / "src").glob("*.py"))
        files_to_scan.extend((PROJECT_FOLDER / "pages").glob("*.py"))
        for path in files_to_scan:
            with self.subTest(filename=path.name):
                self.assertIsNone(key_pattern.search(path.read_text(encoding="utf-8")))


class TestEndToEndStreamlitWorkflow(unittest.TestCase):
    def test_direct_dashboard_submit_prediction_root_cause_history_evaluation(self):
        from streamlit.testing.v1 import AppTest

        with tempfile.TemporaryDirectory() as temporary_folder:
            database_file = Path(temporary_folder) / "e2e_incidents.db"

            def save_to_test_database(description, category, priority):
                return database.save_incident(
                    description,
                    category,
                    priority,
                    database_file,
                )

            def read_test_database():
                return database.get_all_incidents(database_file)

            completion = SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                "Possible root cause: a gateway configuration issue.\n\n"
                                "Technical explanation: the gateway may be dropping traffic.\n\n"
                                "Recommended troubleshooting steps: check gateway logs.\n\n"
                                "Suggested solution: correct the gateway route."
                            )
                        )
                    )
                ]
            )
            mock_client = SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(
                        create=unittest.mock.Mock(return_value=completion)
                    )
                )
            )

            with patch.dict(
                os.environ,
                {
                    "GROQ_API_KEY": "unit-test-only-token",
                },
            ):
                with patch.object(
                    incident_views, "save_incident", side_effect=save_to_test_database
                ):
                    with patch.object(
                        incident_views, "get_all_incidents", side_effect=read_test_database
                    ):
                        with patch.object(
                            dashboard, "get_all_incidents", side_effect=read_test_database
                        ), patch.object(root_cause, "Groq", return_value=mock_client):
                            app = AppTest.from_file(
                                str(PROJECT_FOLDER / "app.py")
                            ).run()
                            self.assertFalse(app.exception)
                            self.assertEqual(
                                [item.value for item in app.title],
                                ["Incident Overview"],
                            )
                            self.assertEqual(len(app.text_input), 0)
                            self.assertEqual(len(app.sidebar.radio), 1)
                            self.assertFalse(
                                any(button.label == "Logout" for button in app.sidebar.button)
                            )
                            self.assertEqual(
                                app.sidebar.radio[0].options,
                                [
                                    "Dashboard",
                                    "Submit Incident",
                                    "Incident History",
                                    "Model Evaluation",
                                    "About / Help",
                                ],
                            )
                            self.assertEqual(
                                [metric.value for metric in app.metric], ["0", "0", "0"]
                            )
                            self.assertTrue(
                                any(
                                    "No incidents have been submitted" in item.value
                                    for item in app.info
                                )
                            )

                            app.sidebar.radio[0].set_value("Submit Incident").run()
                            app.text_area[0].set_value(
                                "The office VPN disconnects and cannot reach internal services."
                            )
                            app.button[0].click().run()
                            self.assertFalse(app.exception)
                            self.assertIn(
                                "Network", [metric.value for metric in app.metric]
                            )
                            self.assertTrue(
                                any("Incident saved" in item.value for item in app.success)
                            )
                            self.assertTrue(
                                any(
                                    "Root Cause Analysis" in item.value
                                    for item in app.subheader
                                )
                            )
                            self.assertTrue(
                                any(
                                    "not a confirmed diagnosis" in item.value
                                    for item in app.warning
                                )
                            )
                            visible_text = " ".join(
                                str(getattr(element, "value", ""))
                                for element in app
                            )
                            self.assertNotIn("unit-test-only-token", visible_text)

                            app.sidebar.radio[0].set_value("Dashboard").run()
                            self.assertFalse(app.exception)
                            self.assertEqual(
                                [metric.value for metric in app.metric], ["1", "1", "0"]
                            )

                            saved = database.get_all_incidents(database_file)
                            self.assertEqual(len(saved), 1)
                            self.assertEqual(saved[0]["predicted_category"], "Network")

                            app.sidebar.radio[0].set_value("Incident History").run()
                            self.assertFalse(app.exception)
                            self.assertTrue(
                                any("Incident ID" in item.value for item in app.markdown)
                            )
                            self.assertTrue(
                                any("#1" in item.value for item in app.markdown)
                            )

                            app.sidebar.radio[0].set_value("Model Evaluation").run()
                            self.assertFalse(app.exception)
                            self.assertTrue(
                                any(
                                    "Incident category prediction" in item.value
                                    for item in app.header
                                )
                            )
                            self.assertTrue(
                                any(
                                    "Incident priority prediction" in item.value
                                    for item in app.header
                                )
                            )

                            app.sidebar.radio[0].set_value("About / Help").run()
                            self.assertTrue(
                                any("About OpsLens AI" in item.value for item in app.title)
                            )
                            about_text = " ".join(item.value for item in app.markdown)
                            self.assertIn("TF-IDF", about_text)
                            about_notices = " ".join(item.value for item in app.info)
                            self.assertIn("synthetic educational", about_notices)
                            self.assertFalse(app.exception)


if __name__ == "__main__":
    unittest.main()
