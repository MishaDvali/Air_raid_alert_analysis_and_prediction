# Version 2

## Overview

Version 2 takes the original logistic-regression baseline and applies three consecutive improvements:

1. stronger non-linear model
2. validation-based threshold tuning
3. oblast identity as an additional categorical feature

In practice, Improvement 3 did not change the measured test performance, so the real gains came from Improvements 1 and 2.

## All Improvements Table

| label | model | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Initial baseline | logistic_regression | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.763327 | 0.139714 | 0.500000 | 0.136786 | 0.440171 | 0.208713 |
| Improvement 1 | hist_gradient_boosting | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.500000 | 0.651163 | 0.019943 | 0.038701 |
| Improvement 2 | hist_gradient_boosting_tuned_threshold | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.175000 | 0.278332 | 0.218661 | 0.244914 |
| Improvement 3 | hist_gradient_boosting_tuned_threshold_with_oblast_identity | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.175000 | 0.278332 | 0.218661 | 0.244914 |

## Initial Baseline vs Version 2

Initial model: `logistic_regression`

Version 2 model: `hist_gradient_boosting_tuned_threshold_with_oblast_identity`

Best threshold used in Version 2: `0.175`

| Stage | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Initial baseline | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.763327 | 0.139714 | 0.500000 | 0.136786 | 0.440171 | 0.208713 |
| Version 2 | 741125.000000 | 36625.000000 | 0.081177 | 0.038334 | 0.805204 | 0.199485 | 0.175000 | 0.278332 | 0.218661 | 0.244914 |

## Outcome

- `roc_auc` improved from `0.7633` to `0.8052` (`+0.0419`)
- `pr_auc` improved from `0.1397` to `0.1995` (`+0.0598`)
- `precision_at_threshold` improved from `0.1368` to `0.2783` (`+0.1415`)
- `recall_at_threshold` decreased from `0.4402` to `0.2187` (`-0.2215`)
- `f1_at_threshold` improved from `0.2087` to `0.2449` (`+0.0362`)

## Recommendation

Use Version 2 as the main showcased result, but describe the effective improvement story honestly:

- Improvement 1 gave the large ranking-quality gain
- Improvement 2 made the stronger model much more usable at the decision threshold
- Improvement 3 did not add measurable value on this test set
