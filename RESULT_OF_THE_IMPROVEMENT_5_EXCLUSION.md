# Improvement 5: Exclusion Experiment

## Change

Exclude selected eastern/frontline oblasts from the target set and retrain the Version 2 model on the remaining oblasts.

## Comparison Table

| Stage | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 2 reference | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.175000 | 0.278332 | 0.218661 | 0.244914 |
| Current experiment | 563255.000000 | 27835.000000 | 0.060765 | 0.028849 | 0.713355 | 0.067811 | 0.100000 | 0.104712 | 0.099626 | 0.102106 |

## Effect

- `roc_auc` decreased from `0.8052` to `0.7134` (`-0.0918`)
- `pr_auc` decreased from `0.1995` to `0.0678` (`-0.1317`)
- `precision_at_threshold` decreased from `0.2783` to `0.1047` (`-0.1736`)
- `recall_at_threshold` decreased from `0.2187` to `0.0996` (`-0.1190`)
- `f1_at_threshold` decreased from `0.2449` to `0.1021` (`-0.1428`)

## Notes

- Excluded oblasts: Donetska oblast, Luhanska oblast, Kharkivska oblast, Zaporizka oblast, Khersonska oblast, Sumska oblast
- Remaining oblasts: 19
