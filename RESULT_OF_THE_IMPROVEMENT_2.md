# Improvement 2

## Change

Tune the decision threshold for the stronger model on a validation slice (`2025-07-01` to `2025-08-31`) instead of keeping the default `0.5` threshold.

## Comparison Table

| Stage | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Previous | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.500000 | 0.651163 | 0.019943 | 0.038701 |
| Current | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.175000 | 0.278332 | 0.218661 | 0.244914 |

## Did It Help?

- `roc_auc` stayed the same from `0.8052` to `0.8052` (`+0.0000`)
- `pr_auc` stayed the same from `0.1995` to `0.1995` (`+0.0000`)
- `precision_at_threshold` decreased from `0.6512` to `0.2783` (`-0.3728`)
- `recall_at_threshold` improved from `0.0199` to `0.2187` (`+0.1987`)
- `f1_at_threshold` improved from `0.0387` to `0.2449` (`+0.2062`)

## Notes

- Previous model: `hist_gradient_boosting`
- Current model: `hist_gradient_boosting_tuned_threshold`
- Current threshold: `0.175`
