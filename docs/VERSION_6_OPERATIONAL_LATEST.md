# Version 6 Operational Latest Retrain

## Purpose

This run keeps the benchmarked Version 6 feature set and model family, but retrains it on the **latest available alerts** by projecting all alert levels with an oblast label back to the oblast level.

This is a separate operational retrain, not a replacement for the benchmarked Version 6 evaluation.

## Operational Data Rule

- keep all rows with an `oblast` label
- project `oblast`, `raion`, and `hromada` alerts to oblast-level events
- deduplicate on `(oblast, started_at, finished_at)`
- build the same `30-minute` / `3-hour` Version 6 modeling table

This makes the model usable on the newest part of the dataset, including the post-2025 reporting shift, but it should be described as an **operational approximation** rather than a clean evaluation setup.

## Audit

| metric | value |
| --- | --- |
| projection_note | All alert levels with an oblast label are projected to oblast-level events and deduplicated on oblast/start/end. |
| total_rows_in_raw_csv | 273274 |
| rows_with_oblast_label | 273274 |
| projected_rows_before_dedup | 273274 |
| projected_rows_after_dedup | 140199 |
| covered_oblasts | 25 |
| covered_period_start | 2022-03-15 18:10:34+02:00 |
| covered_period_end | 2026-06-24 03:20:40+03:00 |
| freq_minutes | 30 |
| target_horizon_hours | 3 |
| level_mix_before_dedup | {'oblast': 130055, 'raion': 107897, 'hromada': 35322} |

## Latest Available Oblast Scores

The latest modeled timestamp is `2026-06-24 03:00:00+03:00`.

Top 5 oblast risk scores for a new alert start in the next `3` hours:

- `Kharkivska oblast`: probability `0.8408`, prediction `1`
- `Chernihivska oblast`: probability `0.7954`, prediction `1`
- `Dnipropetrovska oblast`: probability `0.7927`, prediction `1`
- `Sumska oblast`: probability `0.7844`, prediction `1`
- `Zaporizka oblast`: probability `0.6652`, prediction `1`

## Model Table Size

- rows in operational modeling table: `1837625`
- cleaned projected alert events: `140199`

## Artifacts

- [VERSION_6_OPERATIONAL_LATEST.md](</C:/Users/md180/OneDrive/Документы/New project/docs/VERSION_6_OPERATIONAL_LATEST.md>)
- [version6_operational_latest_audit.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/operational/version6_operational_latest_audit.csv>)
- [version6_operational_latest_scores.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/operational/version6_operational_latest_scores.csv>)
- [version6_operational_feature_importance_top30.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/operational/version6_operational_feature_importance_top30.csv>)
- [version6_operational_latest_model.pkl](</C:/Users/md180/OneDrive/Документы/New project/outputs/operational/version6_operational_latest_model.pkl>)
