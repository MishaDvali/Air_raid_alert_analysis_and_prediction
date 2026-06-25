# Results Summary

## What Was Done

Implemented a complete Python baseline project for **short-horizon prediction of air raid alert starts in Ukraine**.

The pipeline currently does all of the following:

- reads the official Vadimkin dataset from [official_data_en.csv](</C:/Users/md180/OneDrive/Документы/New project/data/official_data_en.csv>)
- filters to `oblast`-level alerts only
- removes exact duplicate alerts
- converts timestamps from UTC to Kyiv time
- cuts the data to the stable oblast-era window through `2025-10-31`
- builds an hourly supervised dataset with one row per `oblast x hour`
- creates local, neighbor-based, national, rolling-prior, and calendar features
- trains one shared logistic regression classifier
- evaluates the model on a held-out time period
- generates figures and writes summary metrics to [results.json](</C:/Users/md180/OneDrive/Документы/New project/outputs/baseline/results.json>)

Main code files:

- [main.py](</C:/Users/md180/OneDrive/Документы/New project/main.py>)
- [pipeline.py](</C:/Users/md180/OneDrive/Документы/New project/src/pipeline.py>)
- [model.py](</C:/Users/md180/OneDrive/Документы/New project/src/model.py>)
- [adjacency.py](</C:/Users/md180/OneDrive/Документы/New project/src/adjacency.py>)

## Data / Modeling Setup

Target definition:

- for each oblast and hour `t`, predict whether a **new alert start** happens during `(t, t + 1 hour]`

Train/test split:

- train through `2025-08-31`
- test on `2025-09-01` to `2025-10-31`

Model:

- shared `LogisticRegression`
- `L2` regularization
- `class_weight="balanced"`

## Runtime

Observed implementation/runtime notes from this machine:

- first successful end-to-end run completed in about `164 seconds`
- clean rerun after the final bug fix completed in about `178 seconds`
- practical expectation: about `3 minutes` for a full run on this laptop/environment

The slowest stage is feature-table construction, not model fitting.

## Current Results

Data audit:

- total raw rows: `273,274`
- oblast-level rows before deduplication: `130,055`
- oblast-level rows after deduplication: `65,134`
- rows after clean cutoff: `64,677`
- non-oblast rows excluded: `143,219`
- final oblast-level regions used: `25`

Modeling table:

- train rows: `741,125`
- test rows: `36,625`
- positive rate in train: `0.0812`
- positive rate in test: `0.0383`

Test metrics:

- `ROC-AUC`: `0.7633`
- `PR-AUC`: `0.1397`
- precision at `0.5`: `0.1368`
- recall at `0.5`: `0.4402`
- F1 at `0.5`: `0.2087`

Interpretation:

- the model has useful ranking ability (`ROC-AUC` well above `0.5`)
- the task is imbalanced, so `PR-AUC` is the more realistic metric to emphasize
- this is a credible, interpretable baseline, not a final optimized model

## Produced Artifacts

Figures:

- [daily_alert_totals.png](</C:/Users/md180/OneDrive/Документы/New project/figures/daily_alert_totals.png>)
- [top_oblasts_total_minutes.png](</C:/Users/md180/OneDrive/Документы/New project/figures/top_oblasts_total_minutes.png>)
- [weekday_hour_heatmap.png](</C:/Users/md180/OneDrive/Документы/New project/figures/weekday_hour_heatmap.png>)
- [precision_recall_curve.png](</C:/Users/md180/OneDrive/Документы/New project/figures/precision_recall_curve.png>)
- [top_coefficients.png](</C:/Users/md180/OneDrive/Документы/New project/figures/top_coefficients.png>)

Supporting files:

- [results.json](</C:/Users/md180/OneDrive/Документы/New project/outputs/baseline/results.json>)
- [README.md](</C:/Users/md180/OneDrive/Документы/New project/README.md>)
- [NEIGHBORS_REVIEW.md](</C:/Users/md180/OneDrive/Документы/New project/docs/NEIGHBORS_REVIEW.md>)

## How To Confirm The Results

Fast reproducibility check:

1. Run:
   ```powershell
   python main.py
   ```
2. Confirm that:
   - `results.json` is regenerated
   - the figures in `figures/` are regenerated
   - the printed metrics are close to the values listed above

Quick data sanity checks:

1. Confirm duplicates were removed:
   - compare `130,055` oblast rows before deduplication with `65,134` after deduplication
2. Confirm the time cutoff:
   - the latest kept Kyiv-time start should be `2025-10-31 23:04:52+02:00`
3. Confirm adjacency consistency:
   - the code validation reports no adjacency errors
   - see [NEIGHBORS_REVIEW.md](</C:/Users/md180/OneDrive/Документы/New project/docs/NEIGHBORS_REVIEW.md>) for the direct-neighbor list

Practical model check:

1. Open [precision_recall_curve.png](</C:/Users/md180/OneDrive/Документы/New project/figures/precision_recall_curve.png>)
2. Open [top_coefficients.png](</C:/Users/md180/OneDrive/Документы/New project/figures/top_coefficients.png>)
3. Verify that the strongest coefficients make domain sense:
   - recent local alert timing matters a lot
   - rolling local alert intensity matters
   - some time-of-day effects matter

## If There Is A Little More Time

The fastest practical improvement would be:

1. add a validation split and tune the probability threshold for a recall-oriented objective
2. compare logistic regression to one stronger non-linear baseline
3. add one short notebook or presentation-style summary for the application package
