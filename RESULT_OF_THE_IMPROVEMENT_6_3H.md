# Improvement 6: 3-Hour Horizon

## Change

Keep the same features and model family, but redefine the target to predict whether a new alert starts within the next 3 hours instead of the next 1 hour.

## Comparison Table

| Stage | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 2 reference | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.175000 | 0.278332 | 0.218661 | 0.244914 |
| Current experiment | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.809326 | 0.394814 | 0.275000 | 0.421993 | 0.408602 | 0.415190 |

## Effect

- `roc_auc` improved from `0.8052` to `0.8093` (`+0.0041`)
- `pr_auc` improved from `0.1995` to `0.3948` (`+0.1953`)
- `precision_at_threshold` improved from `0.2783` to `0.4220` (`+0.1437`)
- `recall_at_threshold` improved from `0.2187` to `0.4086` (`+0.1899`)
- `f1_at_threshold` improved from `0.2449` to `0.4152` (`+0.1703`)

## Notes

- Reference horizon: 1 hour
- Candidate horizon: 3 hours
