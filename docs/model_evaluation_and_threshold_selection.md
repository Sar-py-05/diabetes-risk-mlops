# Model Evaluation and Threshold Selection

## 1. Objective

Evaluate the balanced and unweighted Logistic Regression models using the validation dataset and compare classification performance across multiple probability thresholds.

The objective is to understand the precision-recall trade-off and identify candidate operating points before final model selection.

## 2. Evaluation Dataset

- Dataset: BRFSS 2023 prepared dataset
- Split: Validation
- Validation records: 62,774
- Features: 19
- Positive class: Self-reported diabetes diagnosis
- Test dataset: Reserved for final evaluation

## 3. Model Configurations

Two Logistic Regression configurations were evaluated:

1. Balanced: `class_weight="balanced"`
2. Unweighted: `class_weight=None`

Both configurations use the same training and validation splits and preprocessing pipeline.

## 4. Threshold Evaluation

Thresholds evaluated:

0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80

Metrics:

- Accuracy
- Precision
- Recall
- F1 score
- True positives
- True negatives
- False positives
- False negatives

## 5. Results

| Model | Best Tested Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Balanced | 0.60 | 0.3650 | 0.6590 | 0.4698 |
| Unweighted | 0.20 | 0.3679 | 0.6538 | 0.4708 |

The unweighted model achieved the highest F1 score among the tested operating points, but the difference was marginal.

The two configurations showed similar ROC-AUC and PR-AUC, indicating comparable ranking performance.

### Ranking Performance

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| Balanced | 0.8263 | 0.4290 |
| Unweighted | 0.8262 | 0.4307 |

The ranking metrics are nearly identical. This suggests that class weighting primarily changes the model's operating characteristics rather than materially improving its ability to rank positive cases.

## 6. Interpretation

The balanced model provides stronger recall at the default threshold of 0.50, while the unweighted model provides higher accuracy and precision but substantially lower recall at that threshold.

Changing the classification threshold changes the trade-off between false positives and false negatives.

Accuracy alone is insufficient for evaluating this imbalanced classification problem.

## 7. Candidate Selection Considerations

The unweighted model at threshold 0.20 and balanced model at threshold 0.60 are candidate operating points based on F1 score.

No final model or threshold has been approved yet.

A production threshold would require an explicitly defined business objective, stakeholder acceptance criteria, and consideration of the relative costs of false positives and false negatives.

The threshold grid is exploratory; the best result among the eight tested values is not necessarily the global optimum.

## 8. Reproducibility Artifacts

- `scripts/analyze_thresholds.py`
- `reports/threshold_analysis.csv`
- `reports/threshold_analysis.json`
- `reports/threshold_precision_recall.png`
- `reports/threshold_f1_comparison.png`

## 9. Next Steps

1. Select a candidate model and threshold using validation results.
2. Freeze the model configuration and threshold.
3. Evaluate once on the untouched test dataset.
4. Package the selected pipeline for inference.
