# Model Selection and Final Test Evaluation

## 1. Objective

Select a Logistic Regression model using validation data and
evaluate the selected model once on the untouched test dataset.

This is a diabetes-risk classification experiment using CDC
BRFSS 2023 data. Predictions are not clinical diagnoses.

## 2. Validation-based model selection

Two candidates were evaluated:

| Candidate | Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Balanced Logistic Regression | 0.60 | 0.3650 | 0.6590 | 0.4698 |
| Unweighted Logistic Regression | 0.20 | 0.3679 | 0.6538 | 0.4708 |

The unweighted candidate had a marginally higher F1 score.
The balanced candidate had slightly higher recall.

The balanced model at threshold 0.60 was selected because
the project prioritizes identifying positive cases in a
screening-oriented risk assessment experiment.

The model and threshold were locked before test evaluation.

## 3. Final test evaluation

- Model: Balanced Logistic Regression
- Artifact: artifacts/models/baseline_logistic_regression.joblib
- Threshold: 0.60
- Dataset: data/splits/test.csv
- Test records: 62,774
- Model predictors: 19
- Additional input columns excluded by preprocessing:
  _LLCPWT, _STSTR, _PSU

| Metric | Test result |
|---|---:|
| Accuracy | 0.7874 |
| Precision | 0.3655 |
| Recall | 0.6632 |
| F1 | 0.4713 |
| ROC AUC | 0.8263 |
| PR AUC | 0.4292 |

### Confusion matrix

| | Predicted negative | Predicted positive |
|---|---:|---:|
| Actual negative | 43,481 | 10,325 |
| Actual positive | 3,020 | 5,948 |

## 4. Interpretation

The model identified 5,948 positive cases in the test set
and missed 3,020 positive cases at the selected threshold.

Test performance was broadly consistent with validation
performance. The final holdout results were not used to
change the selected model or threshold.

## 5. Decision and limitations

The balanced Logistic Regression model with threshold 0.60
is the selected project candidate.

This selection reflects the project's stated recall-oriented
objective, not clinical validation or proof of deployment
readiness. Further work would be required before any real
healthcare use, including external validation, calibration,
fairness assessment and clinical review.

## 6. Reproducibility

Final metrics are stored in:

reports/final_test_metrics.json

The selected model artifact is:

artifacts/models/baseline_logistic_regression.joblib
