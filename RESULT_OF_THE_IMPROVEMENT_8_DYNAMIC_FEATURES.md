# Improvement 8: Dynamic Short-Term Features

## Change

Keep the 3-hour target, but add richer short-term dynamic features such as `alerts_started_last_1h`, neighbor starts in the last hour, and 30-minute active-count deltas.

## Comparison Table

| Stage | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.809326 | 0.394814 | 0.275000 | 0.421993 | 0.408602 | 0.415190 |
| Current | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.809915 | 0.398567 | 0.275000 | 0.422390 | 0.409651 | 0.415923 |

## Effect

- `roc_auc` improved from `0.8093` to `0.8099` (`+0.0006`)
- `pr_auc` improved from `0.3948` to `0.3986` (`+0.0038`)
- `precision_at_threshold` improved from `0.4220` to `0.4224` (`+0.0004`)
- `recall_at_threshold` improved from `0.4086` to `0.4097` (`+0.0010`)
- `f1_at_threshold` improved from `0.4152` to `0.4159` (`+0.0007`)

## Notes

- Reference: Version 3 feature set
- Candidate: Version 3 plus short-term dynamic features
