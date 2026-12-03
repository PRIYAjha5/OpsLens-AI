# OpsLens AI V1 and V2 Model Comparison

Scores below come from actual predictions on the same 20% test split.
Precision, recall, and F1 use macro averaging (equal weight per class).

## Category prediction

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression (V1) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest (V2) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Multinomial Naive Bayes (V2) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |

## Priority prediction

| Model | Accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|
| Logistic Regression (V1) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Random Forest (V2) | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| Multinomial Naive Bayes (V2) | 0.9750 | 0.9808 | 0.9792 | 0.9791 |

Category result: Logistic Regression (V1), Random Forest (V2), Multinomial Naive Bayes (V2) are tied for the highest measured macro F1 (1.0000).

Priority result: Logistic Regression (V1), Random Forest (V2) are tied for the highest measured macro F1 (1.0000).

## Dataset note

The dataset is synthetic educational sample data. These scores do not represent expected real-world performance.
