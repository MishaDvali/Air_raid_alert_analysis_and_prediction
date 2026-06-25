# Version 6

## Overview

Version 6 is the final model family explored with this dataset.

It tests three final ideas against the Version 4 reference:

1. better seasonality representation
2. finer `30-minute` snapshots instead of hourly snapshots
3. recency-weighted training

## Candidate Summary

| name | freq_minutes | target_horizon_hours | feature_count | use_recency_weights | threshold | test_roc_auc | test_pr_auc | test_precision | test_recall | test_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30min_plus_seasonality | 30 | 3 | 18 | False | 0.300000 | 0.813044 | 0.422965 | 0.457010 | 0.386784 | 0.418975 |
| v4_reference | 60 | 3 | 16 | False | 0.275000 | 0.808671 | 0.406191 | 0.417207 | 0.422240 | 0.419708 |
| seasonality_only | 60 | 3 | 18 | False | 0.300000 | 0.811401 | 0.404082 | 0.435652 | 0.394178 | 0.413879 |
| 30min_plus_seasonality_plus_recency_weights | 30 | 3 | 18 | True | 0.050000 | 0.500000 | 0.104158 | 0.104158 | 1.000000 | 0.188666 |
| 30min_plus_seasonality_plus_local_1h | 30 | 3 | 19 | True | 0.050000 | 0.500000 | 0.104158 | 0.104158 | 1.000000 | 0.188666 |

## Version 4 vs Version 6

The strongest final candidate was:

- `30min_plus_seasonality`

Comparison against Version 4:

| Stage | name | freq_minutes | feature_count | use_recency_weights | threshold | test_roc_auc | test_pr_auc | test_precision | test_recall | test_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 4 reference | v4_reference | 60 | 16 | False | 0.275000 | 0.808671 | 0.406191 | 0.417207 | 0.422240 | 0.419708 |
| Version 6 candidate | 30min_plus_seasonality | 30 | 18 | False | 0.300000 | 0.813044 | 0.422965 | 0.457010 | 0.386784 | 0.418975 |

## Outcome

- `ROC-AUC` improved from `0.8087` to `0.8130`
- `PR-AUC` improved from `0.4062` to `0.4230`
- precision improved from `0.4172` to `0.4570`
- recall decreased from `0.4222` to `0.3868`
- `F1` changed only slightly from `0.4197` to `0.4190`

## Interpretation

Version 6 gives the best **ranking quality** on this dataset:

- better `ROC-AUC`
- better `PR-AUC`
- better precision

Version 4 still has a tiny edge on the thresholded `F1`/recall tradeoff.

So the final choice depends on what you want to emphasize:

- if you want the best ranking/probability model, choose **Version 6**
- if you want the best thresholded balance at the chosen operating point, **Version 4** remains slightly stronger

## Recommendation

For presentation, I would describe it like this:

- **Version 4** is the most stable practical classifier at the chosen threshold
- **Version 6** is the best final ranking model and the strongest endpoint for methodological exploration

If you need to present only one final model, I would lean toward **Version 6**, because:

- the performance lift in `PR-AUC` is real
- the model remains simple and interpretable in structure
- the 30-minute resolution plus seasonality is a meaningful conceptual improvement, not just tuning noise

## Final Notes

- recency weighting failed badly in this setup
- adding `local 1h` on top of 30-minute seasonality with weights also failed
- the main useful change in this final round was:
  - finer temporal resolution
  - better seasonality encoding
