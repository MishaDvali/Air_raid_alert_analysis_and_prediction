# Improvement 7: Neighbor Ablation

## Change

Remove the geography-aware neighbor and national-context feature block while keeping the 3-hour target and the same model family.

## Comparison Table

| Stage | train_rows | test_rows | positive_rate_train | positive_rate_test | roc_auc | pr_auc | threshold | precision_at_threshold | recall_at_threshold | f1_at_threshold |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.809326 | 0.394814 | 0.275000 | 0.421993 | 0.408602 | 0.415190 |
| Current | 741125.000000 | 36625.000000 | 0.213300 | 0.104109 | 0.808671 | 0.406191 | 0.275000 | 0.417207 | 0.422240 | 0.419708 |

## Effect

- `roc_auc` decreased from `0.8093` to `0.8087` (`-0.0007`)
- `pr_auc` improved from `0.3948` to `0.4062` (`+0.0114`)
- `precision_at_threshold` decreased from `0.4220` to `0.4172` (`-0.0048`)
- `recall_at_threshold` improved from `0.4086` to `0.4222` (`+0.0136`)
- `f1_at_threshold` improved from `0.4152` to `0.4197` (`+0.0045`)

## Notes

- Reference: Version 3 feature set with neighbor features
- Candidate: same setup without direct/ring2/national neighbor context features
