# Improvement 3

## Change

Add `oblast` identity as a categorical feature to the stronger model, then tune the decision threshold on validation again.

## Comparison Table

| Stage | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Previous | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.175000 | 0.278332 | 0.218661 | 0.244914 |
| Current | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.175000 | 0.278332 | 0.218661 | 0.244914 |

## Did It Help?

- `roc_auc` stayed the same from `0.8052` to `0.8052` (`+0.0000`)
- `pr_auc` stayed the same from `0.1995` to `0.1995` (`+0.0000`)
- `precision_at_threshold` stayed the same from `0.2783` to `0.2783` (`+0.0000`)
- `recall_at_threshold` stayed the same from `0.2187` to `0.2187` (`+0.0000`)
- `f1_at_threshold` stayed the same from `0.2449` to `0.2449` (`+0.0000`)

## Notes

- Previous model: `hist_gradient_boosting_tuned_threshold`
- Current model: `hist_gradient_boosting_tuned_threshold_with_oblast_identity`
- Current threshold: `0.175`
