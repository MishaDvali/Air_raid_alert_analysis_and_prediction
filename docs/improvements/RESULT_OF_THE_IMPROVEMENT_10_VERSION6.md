# Improvement 10: Final Version 6 Round

## Goal

Test the final three ideas on this dataset:

1. stronger seasonality representation
2. finer 30-minute snapshots
3. recency-weighted training

## Candidate Table

| name | freq_minutes | target_horizon_hours | feature_count | use_recency_weights | threshold | test_roc_auc | test_pr_auc | test_precision | test_recall | test_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30min_plus_seasonality | 30 | 3 | 18 | False | 0.300000 | 0.813044 | 0.422965 | 0.457010 | 0.386784 | 0.418975 |
| v4_reference | 60 | 3 | 16 | False | 0.275000 | 0.808671 | 0.406191 | 0.417207 | 0.422240 | 0.419708 |
| seasonality_only | 60 | 3 | 18 | False | 0.300000 | 0.811401 | 0.404082 | 0.435652 | 0.394178 | 0.413879 |
| 30min_plus_seasonality_plus_recency_weights | 30 | 3 | 18 | True | 0.050000 | 0.500000 | 0.104158 | 0.104158 | 1.000000 | 0.188666 |
| 30min_plus_seasonality_plus_local_1h | 30 | 3 | 19 | True | 0.050000 | 0.500000 | 0.104158 | 0.104158 | 1.000000 | 0.188666 |

## Reference vs Best Candidate

| Stage | name | freq_minutes | feature_count | use_recency_weights | threshold | test_roc_auc | test_pr_auc | test_precision | test_recall | test_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference | v4_reference | 60 | 16 | False | 0.275000 | 0.808671 | 0.406191 | 0.417207 | 0.422240 | 0.419708 |
| Best | 30min_plus_seasonality | 30 | 18 | False | 0.300000 | 0.813044 | 0.422965 | 0.457010 | 0.386784 | 0.418975 |
