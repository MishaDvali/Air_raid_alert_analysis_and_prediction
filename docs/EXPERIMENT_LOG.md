# Experiment Log

## Baseline

- Version 1: hourly datapoints, 1-hour target, logistic regression baseline.

## Version 2

- Improvement 1: replaced logistic regression with `HistGradientBoostingClassifier`.
- Improvement 2: tuned the probability threshold on validation.
- Improvement 3: tried adding oblast identity, which did not improve results.

## Version 3

- Improvement 4: per-oblast evaluation showed weakness was not simply an east-vs-west issue.
- Improvement 5: excluding selected frontline/eastern oblasts made performance much worse.
- Improvement 6: changing the target to `next 3 hours` gave a major improvement and became Version 3.

## Version 4

- Improvement 7: no-neighbor ablation slightly improved PR-AUC and F1 over Version 3.
- Improvement 8: richer short-term dynamic features gave only a tiny lift and did not beat the simpler no-neighbor setup.
- Version 4 therefore became the simplified 3-hour model without the geography-aware neighbor block.

## Version 5

- Improvement 9: lightweight hyperparameter search around the Version 4 setup.
- The best validation candidate did not beat Version 4 on the held-out test set, so Version 4 remains the best current version.
- See `version5_candidate_summary.csv` and `RESULT_OF_THE_IMPROVEMENT_9_FINE_TUNING.md` for exact candidate comparisons.


## Version 6

- Improvement 10: final round testing better seasonality, 30-minute snapshots, and recency-weighted training.
- See `version6_experiment_summary.csv` and `RESULT_OF_THE_IMPROVEMENT_10_VERSION6.md` for the exact comparisons.
- Best final candidate: `30min_plus_seasonality`.
- This improved ranking metrics (`ROC-AUC`, `PR-AUC`) over Version 4, while Version 4 kept a tiny edge on thresholded `F1`.
