# Improvement 1

## Change

Replace logistic regression with a stronger non-linear shared model (`HistGradientBoostingClassifier`) while keeping the same hourly dataset, target, and split.

## Comparison Table

| Stage | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Previous | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.763327 | 0.139714 | 0.500000 | 0.136786 | 0.440171 | 0.208713 |
| Current | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.500000 | 0.651163 | 0.019943 | 0.038701 |

## Did It Help?

- `roc_auc` improved from `0.7633` to `0.8052` (`+0.0419`)
- `pr_auc` improved from `0.1397` to `0.1995` (`+0.0598`)
- `precision_at_threshold` improved from `0.1368` to `0.6512` (`+0.5144`)
- `recall_at_threshold` decreased from `0.4402` to `0.0199` (`-0.4202`)
- `f1_at_threshold` decreased from `0.2087` to `0.0387` (`-0.1700`)

## Notes

- Previous model: `logistic_regression`
- Current model: `hist_gradient_boosting`
- Current threshold: `0.500`
