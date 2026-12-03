# OpsLens AI V1, V2, and V3 Model Comparison

All test metrics use the same held-out split. V3 hyperparameters and selected algorithms were chosen using training data only.
Precision, recall, and F1 use macro averaging (equal weight per class).

## Category prediction

| Version / model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression (V1) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest (V2) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Multinomial Naive Bayes (V2) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Tuned models (V3; selected per task) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

V3 selected **logistic_regression** using 5-fold training-only cross-validation macro F1 of **1.0000**. Best parameters: `{"C": 0.1, "class_weight": null}`.

### V3 cross-validation search results

| Algorithm | Parameters | Mean CV macro F1 | Standard deviation |
|---|---|---:|---:|
| logistic_regression | `{"C": 0.1, "class_weight": null}` | 1.0000 | 0.0000 |
| logistic_regression | `{"C": 0.1, "class_weight": "balanced"}` | 1.0000 | 0.0000 |
| logistic_regression | `{"C": 1.0, "class_weight": null}` | 1.0000 | 0.0000 |
| logistic_regression | `{"C": 1.0, "class_weight": "balanced"}` | 1.0000 | 0.0000 |
| logistic_regression | `{"C": 10.0, "class_weight": null}` | 1.0000 | 0.0000 |
| logistic_regression | `{"C": 10.0, "class_weight": "balanced"}` | 1.0000 | 0.0000 |
| random_forest | `{"max_depth": null, "min_samples_leaf": 1, "n_estimators": 100}` | 0.9875 | 0.0154 |
| random_forest | `{"max_depth": null, "min_samples_leaf": 1, "n_estimators": 200}` | 0.9812 | 0.0154 |
| random_forest | `{"max_depth": null, "min_samples_leaf": 2, "n_estimators": 100}` | 0.9812 | 0.0154 |
| random_forest | `{"max_depth": null, "min_samples_leaf": 2, "n_estimators": 200}` | 0.9812 | 0.0154 |
| random_forest | `{"max_depth": 20, "min_samples_leaf": 1, "n_estimators": 100}` | 0.9875 | 0.0154 |
| random_forest | `{"max_depth": 20, "min_samples_leaf": 1, "n_estimators": 200}` | 0.9812 | 0.0154 |
| random_forest | `{"max_depth": 20, "min_samples_leaf": 2, "n_estimators": 100}` | 0.9812 | 0.0154 |
| random_forest | `{"max_depth": 20, "min_samples_leaf": 2, "n_estimators": 200}` | 0.9812 | 0.0154 |

## Priority prediction

| Version / model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression (V1) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest (V2) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Multinomial Naive Bayes (V2) | 0.9750 | 0.9808 | 0.9792 | 0.9791 |
| Tuned models (V3; selected per task) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

V3 selected **logistic_regression** using 5-fold training-only cross-validation macro F1 of **1.0000**. Best parameters: `{"C": 1.0, "class_weight": null}`.

### V3 cross-validation search results

| Algorithm | Parameters | Mean CV macro F1 | Standard deviation |
|---|---|---:|---:|
| logistic_regression | `{"C": 0.1, "class_weight": null}` | 0.9875 | 0.0154 |
| logistic_regression | `{"C": 0.1, "class_weight": "balanced"}` | 0.9875 | 0.0154 |
| logistic_regression | `{"C": 1.0, "class_weight": null}` | 1.0000 | 0.0000 |
| logistic_regression | `{"C": 1.0, "class_weight": "balanced"}` | 1.0000 | 0.0000 |
| logistic_regression | `{"C": 10.0, "class_weight": null}` | 1.0000 | 0.0000 |
| logistic_regression | `{"C": 10.0, "class_weight": "balanced"}` | 1.0000 | 0.0000 |
| random_forest | `{"max_depth": null, "min_samples_leaf": 1, "n_estimators": 100}` | 0.9683 | 0.0492 |
| random_forest | `{"max_depth": null, "min_samples_leaf": 1, "n_estimators": 200}` | 0.9621 | 0.0467 |
| random_forest | `{"max_depth": null, "min_samples_leaf": 2, "n_estimators": 100}` | 0.9621 | 0.0467 |
| random_forest | `{"max_depth": null, "min_samples_leaf": 2, "n_estimators": 200}` | 0.9551 | 0.0602 |
| random_forest | `{"max_depth": 20, "min_samples_leaf": 1, "n_estimators": 100}` | 0.9683 | 0.0492 |
| random_forest | `{"max_depth": 20, "min_samples_leaf": 1, "n_estimators": 200}` | 0.9681 | 0.0496 |
| random_forest | `{"max_depth": 20, "min_samples_leaf": 2, "n_estimators": 100}` | 0.9621 | 0.0467 |
| random_forest | `{"max_depth": 20, "min_samples_leaf": 2, "n_estimators": 200}` | 0.9551 | 0.0602 |

## Dataset note

The dataset is synthetic educational sample data. Its scores do not demonstrate real-world performance.
