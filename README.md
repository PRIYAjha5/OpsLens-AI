# OpsLens AI

OpsLens AI is a beginner-friendly college project for classifying technical incidents and keeping a simple incident history. It uses trained machine-learning models to predict an incident category and priority. When a Groq API key is configured, it can also generate a possible root-cause explanation.

The application currently runs without login or user authentication. Opening `app.py` takes you directly to the Dashboard, and all pages are available from the sidebar navigation.

## Features

- Direct access to the dashboard and all application pages (no login required)
- About / Help page describing predictions, TF-IDF, and synthetic evaluation data
- Incident submission with category and priority predictions
- Optional AI-generated root-cause analysis
- SQLite storage and incident history
- Model evaluation dashboard for the saved V1, V2, and V3 experiments
- Training and data inspection scripts

## Technology stack

- Python 3.9.6 in the local QA environment; Python 3.12 is the recommended Community Cloud runtime
- Streamlit for the web interface
- Pandas, NumPy, and scikit-learn for data handling and machine learning
- TF-IDF for converting incident descriptions to numeric text features
- Joblib for saving and loading models
- SQLite through Python's built-in `sqlite3` module
- Groq Python SDK and `python-dotenv` for optional root-cause analysis

## Project structure

```text
OpsLens-AI/
├── app.py                         # Main Streamlit app and navigation
├── data/
│   ├── historical_incidents.csv   # Synthetic educational training dataset
│   └── incidents.db               # Local-only SQLite history; created automatically
├── models/                        # Saved V3 models and V1/V2/V3 evaluation results
├── pages/                         # Streamlit page entry points
├── .streamlit/
│   └── config.toml                # Shared theme and single-nav setting
├── src/
│   ├── about.py                  # About and Help content
│   ├── config.py                 # Safe Streamlit Secrets lookup
│   ├── database.py                # SQLite create, save, and read helpers
│   ├── data_preprocessing.py      # Legacy placeholder; active logic is below
│   ├── evaluation_dashboard.py    # Reads saved evaluation JSON for the UI
│   ├── incident_views.py          # Shared incident form and history views
│   ├── model_training.py          # Legacy placeholder; training scripts below
│   ├── prediction.py              # V3 model loading and predictions
│   ├── preprocess.py              # Text cleaning, split, and TF-IDF
│   ├── root_cause.py              # Optional Groq root-cause analysis
│   ├── train_v1.py                # Baseline Logistic Regression experiment
│   ├── train_v2.py                # Random Forest and Naive Bayes experiments
│   ├── train_v3.py                # Training-only CV tuning experiment
│   └── ui.py                      # Shared theme, layout, and priority colors
├── tests/                         # Automated tests
├── .env.example                   # Placeholder settings; no real credentials
└── requirements.txt               # Python package requirements
```

The main app has one sidebar navigation menu. The files in `pages/` are directly accessible Streamlit page entry points and have no authentication checks.
The local database file `data/incidents.db`, virtual environment, caches, and local secret files are excluded from Git. The synthetic CSV is also used by the evaluation page to reconstruct reproducibility information when older saved reports lack it.

## Install

From the project folder, create and activate a virtual environment, then install the dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, activate with:

```powershell
.venv\Scripts\Activate.ps1
```

## Configure optional Groq analysis

If you do not already have a local `.env`, copy `.env.example` to `.env`. Set the Groq API key only if you want AI root-cause analysis:

```text
GROQ_API_KEY=your_groq_api_key
```

The app reads local values with `python-dotenv` and can also read Streamlit Secrets. `.env` is ignored by Git; do not share or commit it. The analysis uses Groq's `llama-3.3-70b-versatile` chat model. If the key is missing or the service is unavailable, ML predictions and incident history continue to work, but root-cause analysis is unavailable.

## Run the application

```bash
.venv/bin/streamlit run app.py
```

On Windows, after activating `.venv`, run:

```powershell
streamlit run app.py
```

The app opens directly on the Dashboard. Use the sidebar to visit **Submit Incident**, **Incident History**, and **Model Evaluation**. Anyone who can open the app can use these pages because authentication is currently disabled.

## Run automated tests

Tests use Python's built-in `unittest` framework. Groq requests are mocked; no real API key or network access is needed:

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## GitHub and Streamlit Community Cloud preparation

The repository has a root-level `app.py` entry point, root-level pinned `requirements.txt`, and `.streamlit/config.toml`. Community Cloud reads the requirements file beside the app entry point, and the local config hides Streamlit's automatic page menu so the app's single custom sidebar navigation is used. The saved `.joblib` artifacts total about 2.5 MB.

Required app files are `app.py`, `.streamlit/config.toml`, `requirements.txt`, the imported modules in `src/`, the page entry points in `pages/`, all three evaluation JSON files, the three V3 model/vectorizer files, and `data/historical_incidents.csv` for reproducibility details. The V1/V2 model binaries, comparison Markdown reports, tests, and training/inspection scripts are not needed to serve predictions or render the evaluation dashboard; they may remain in the repository for the educational portfolio. Do not include `.env`, `.streamlit/secrets.toml`, `data/incidents.db`, `.venv/`, or cache files.

To create and push a GitHub repository when you are ready:

```bash
git init
git add .
git commit -m "Prepare OpsLens AI project"
git branch -M main
git remote add origin https://github.com/USERNAME/REPOSITORY.git
git push -u origin main
```

Before committing, review `git status` and confirm `.env`, `.venv/`, `data/incidents.db`, and cache files are ignored. Never add a secrets file or a real credential to the repository.

To deploy later on Streamlit Community Cloud:

1. Push the reviewed project to a GitHub repository.
2. In Community Cloud, create an app from that repository and select `app.py` as the entry point.
3. In Advanced settings, select Python 3.12 (the Community Cloud default at the time of writing).
4. If you want Groq analysis, add the following TOML key in the app's **Secrets** settings. Enter the API key only in the Cloud secrets field; do not commit it.

   ```toml
   GROQ_API_KEY = "your_groq_api_key"
   ```

5. Save the settings and start the app.

The pinned requirements installed successfully in a fresh temporary virtual environment using the available local Python 3.9.6 interpreter, and the automated tests passed there. Python 3.12 is not installed in the local environment, so loading the model artifacts in that specific runtime still needs a smoke test. Deployment has not been performed.

### Cloud storage limitation

Community Cloud does not guarantee persistence of files written to the app's local filesystem. A new deployment creates a fresh, empty `data/incidents.db`; records in your local database are not transferred because that file is ignored by Git. Deployed incident history may reset after an app restart or redeploy. Use a hosted database before relying on persistent deployed history. The SQLite schema and application behavior are unchanged by this deployment preparation.

## Model experiments

- **V1 baseline:** separate Logistic Regression classifiers for category and priority.
- **V2 experiments:** Random Forest and Multinomial Naive Bayes compared with the V1 baseline.
- **V3 optimization:** Logistic Regression and Random Forest tuned with 5-fold cross-validation on training data; the selected model for each task is evaluated on the held-out test split.

The evaluation dashboard reads the existing files in `models/`; it does not retrain models.

### Saved test-set results

Macro F1 scores copied from the saved evaluation JSON files:

| Task | Logistic Regression (V1) | Random Forest (V2) | Multinomial Naive Bayes (V2) | Selected tuned model (V3) |
|---|---:|---:|---:|---:|
| Category | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Priority | 1.0000 | 1.0000 | 0.9791 | 1.0000 |

V3 selected Logistic Regression for both tasks. The saved V3 cross-validation macro F1 scores were 1.0000 for category and 1.0000 for priority. The category search selected `C=0.1`; the priority search selected `C=1.0`; both selected `class_weight=None`.

## Data and result limitations

`data/historical_incidents.csv` contains 200 **synthetic educational records**, not real company incidents. Its descriptions use regular patterns, and the test set is small. The high scores above do not establish real-world accuracy or generalization. Use a larger, varied, appropriately labeled real dataset before drawing conclusions about operational performance.

The root-cause output is an AI-generated possibility, not a confirmed diagnosis. Check it against logs, monitoring, and other evidence before acting on it.
