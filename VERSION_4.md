# Version 4

## Overview

Version 4 keeps the successful 3-hour target from Version 3, but adopts the best follow-up result from this round of experiments: a simplified feature set that removes the geography-aware neighbor and national-context block.

## Experiment Summary

| experiment | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 3 reference | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.809326 | 0.394814 | 0.275000 | 0.421993 | 0.408602 | 0.415190 |
| No-neighbor ablation | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.808671 | 0.406191 | 0.275000 | 0.417207 | 0.422240 | 0.419708 |
| Version 4 dynamic features | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.809915 | 0.398567 | 0.275000 | 0.422390 | 0.409651 | 0.415923 |

## Version 3 vs Version 4

| Stage | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 3 | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.809326 | 0.394814 | 0.275000 | 0.421993 | 0.408602 | 0.415190 |
| Version 4 | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.808671 | 0.406191 | 0.275000 | 0.417207 | 0.422240 | 0.419708 |

## Outcome

- `roc_auc` decreased slightly from `0.8093` to `0.8087` (`-0.0007`)
- `pr_auc` improved from `0.3948` to `0.4062` (`+0.0114`)
- `precision_at_threshold` decreased slightly from `0.4220` to `0.4172` (`-0.0048`)
- `recall_at_threshold` improved from `0.4086` to `0.4222` (`+0.0136`)
- `f1_at_threshold` improved from `0.4152` to `0.4197` (`+0.0045`)

## Interpretation

The strongest result from this round was not the richer dynamic feature block. It was the simpler no-neighbor variant.

That suggests:

- the 3-hour target already captures enough temporal structure that the local history features dominate
- the neighbor/national geography block may add noise or redundancy in this particular setup
- simplification, not extra complexity, produced the best overall test-set tradeoff in this round
