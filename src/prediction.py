"""Reusable helpers for validating incidents and predicting their labels."""

from pathlib import Path

import joblib

from src.preprocess import clean_description


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
MODELS_FOLDER = PROJECT_FOLDER / "models"
MIN_DESCRIPTION_LENGTH = 10

# These names were checked against the model files already saved in models/.
CATEGORY_MODEL_FILE = MODELS_FOLDER / "v3_category_logistic_regression.joblib"
PRIORITY_MODEL_FILE = MODELS_FOLDER / "v3_priority_logistic_regression.joblib"
VECTORIZER_FILE = MODELS_FOLDER / "v3_tfidf_vectorizer.joblib"


class ModelArtifactError(Exception):
    """Raised when a saved V3 model artifact exists but cannot be loaded."""


def validate_description(description):
    """Return an error message for empty/short text, or None if it is usable."""
    cleaned_text = clean_description(description or "")

    if not cleaned_text:
        return "Please enter an incident description."

    if len(cleaned_text) < MIN_DESCRIPTION_LENGTH:
        return "Please enter a longer description (at least 10 characters)."

    return None


def load_v3_models():
    """Load the saved V3 category model, priority model, and TF-IDF vectorizer."""
    required_files = [
        CATEGORY_MODEL_FILE,
        PRIORITY_MODEL_FILE,
        VECTORIZER_FILE,
    ]
    missing_files = [str(path) for path in required_files if not path.is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Required V3 model file(s) were not found: {}".format(
                ", ".join(missing_files)
            )
        )

    model_files = {
        "category_model": CATEGORY_MODEL_FILE,
        "priority_model": PRIORITY_MODEL_FILE,
        "vectorizer": VECTORIZER_FILE,
    }
    loaded_models = {}
    for model_name, model_file in model_files.items():
        try:
            loaded_models[model_name] = joblib.load(model_file)
        except Exception:
            # Avoid exposing low-level pickle/library details to app users.
            raise ModelArtifactError(
                "Saved V3 model file '{}' could not be loaded. It may be corrupted "
                "or incompatible with the installed library versions.".format(
                    model_file.name
                )
            ) from None

    return loaded_models


def predict_incident(description, category_model, priority_model, vectorizer):
    """Clean text as in training, transform it, then predict both labels."""
    validation_error = validate_description(description)
    if validation_error:
        raise ValueError(validation_error)

    # Keep prediction-time text cleaning identical to the training cleaner.
    cleaned_text = clean_description(description)
    text_features = vectorizer.transform([cleaned_text])

    category = category_model.predict(text_features)[0]
    priority = priority_model.predict(text_features)[0]
    return category, priority
