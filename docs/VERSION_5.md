# Version 5

## Overview

Version 5 keeps the simplified 3-hour setup from Version 4 and makes only small model-level refinements through a lightweight hyperparameter search.

Important: none of the lightweight tuning candidates beat Version 4 on the held-out test set overall, so Version 5 should be treated as an exploration round, not the new default production version.

Winning candidate: `shallower_tree`

## Candidate Summary

| name | learning_rate | max_depth | max_iter | min_samples_leaf | l2_regularization | threshold | validation_roc_auc | validation_pr_auc | validation_precision | validation_recall | validation_f1 | test_roc_auc | test_pr_auc | test_precision | test_recall | test_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| shallower_tree | 0.050000 | 4 | 300 | 40 | 0.100000 | 0.300000 | 0.768008 | 0.490037 | 0.426354 | 0.574530 | 0.489474 | 0.809155 | 0.402745 | 0.446078 | 0.381852 | 0.411474 |
| stronger_regularization | 0.050000 | 6 | 250 | 40 | 1.000000 | 0.325000 | 0.762321 | 0.488902 | 0.452932 | 0.516585 | 0.482668 | 0.809955 | 0.406983 | 0.473684 | 0.351692 | 0.403672 |
| lower_lr_more_trees | 0.030000 | 6 | 400 | 40 | 0.100000 | 0.275000 | 0.763318 | 0.488884 | 0.397437 | 0.615559 | 0.483015 | 0.811165 | 0.407164 | 0.422373 | 0.423813 | 0.423092 |
| v4_reference | 0.050000 | 6 | 250 | 40 | 0.100000 | 0.275000 | 0.761872 | 0.487455 | 0.395247 | 0.613694 | 0.480822 | 0.808671 | 0.406191 | 0.417207 | 0.422240 | 0.419708 |
| larger_leaf | 0.050000 | 6 | 250 | 80 | 0.100000 | 0.275000 | 0.761176 | 0.486971 | 0.396447 | 0.615292 | 0.482201 | 0.807943 | 0.406906 | 0.421956 | 0.425387 | 0.423665 |
| deeper_tree | 0.050000 | 8 | 250 | 30 | 0.100000 | 0.300000 | 0.757951 | 0.481946 | 0.410197 | 0.565872 | 0.475620 | 0.810763 | 0.406616 | 0.448107 | 0.384999 | 0.414163 |

## Version 4 vs Version 5

| Stage | test_roc_auc | test_pr_auc | threshold | test_precision | test_recall | test_f1 |
| --- | --- | --- | --- | --- | --- | --- |
| Version 4 reference | 0.808671 | 0.406191 | 0.275000 | 0.417207 | 0.422240 | 0.419708 |
| Version 5 | 0.809155 | 0.402745 | 0.300000 | 0.446078 | 0.381852 | 0.411474 |

## Outcome

- `test_roc_auc`: `0.8087` -> `0.8092`
- `test_pr_auc`: `0.4062` -> `0.4027`
- `test_precision`: `0.4172` -> `0.4461`
- `test_recall`: `0.4222` -> `0.3819`
- `test_f1`: `0.4197` -> `0.4115`

## Conclusion

The tuning round changed the tradeoff, but did not improve the overall test-set quality of the Version 4 reference:

- `ROC-AUC` rose slightly
- precision rose
- but `PR-AUC` and `F1` got worse

So the best current model remains **Version 4**, not Version 5.
