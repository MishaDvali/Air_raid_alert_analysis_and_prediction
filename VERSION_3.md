# Version 3

## Overview

Version 3 adopts the best follow-up experiment after Version 2.

Winning experiment: `3-hour horizon`

## Experiment Summary

| experiment | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 2 reference | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.175000 | 0.278332 | 0.218661 | 0.244914 |
| Exclude frontline/eastern oblasts | 563255.000000 | 27835.000000 | 0.060765 | 0.028849 | 0.713355 | 0.067811 | 0.100000 | 0.104712 | 0.099626 | 0.102106 |
| 3-hour horizon | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.809326 | 0.394814 | 0.275000 | 0.421993 | 0.408602 | 0.415190 |

## Version 2 vs Version 3

| Stage | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 2 | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.175000 | 0.278332 | 0.218661 | 0.244914 |
| Version 3 | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.809326 | 0.394814 | 0.275000 | 0.421993 | 0.408602 | 0.415190 |

## Outcome

- `roc_auc` improved from `0.8052` to `0.8093` (`+0.0041`)
- `pr_auc` improved from `0.1995` to `0.3948` (`+0.1953`)
- `precision_at_threshold` improved from `0.2783` to `0.4220` (`+0.1437`)
- `recall_at_threshold` improved from `0.2187` to `0.4086` (`+0.1899`)
- `f1_at_threshold` improved from `0.2449` to `0.4152` (`+0.1703`)
