# Reduced Ternopil Raion Benchmark

## What Was Built

This benchmark keeps the synthetic-history raion approach but shrinks the context block:

- full local features for `Ternopilskyi raion`
- explicit compact features for the other `2` raions in `Ternopilska oblast`
- aggregated context for the `5` neighboring oblasts
- one far-Ukraine aggregate block for all non-neighboring oblasts

The history window starts at `2024-01-01` and keeps the existing `30-minute` snapshots plus `3-hour` forecast horizon.

## History Summary

| metric | value |
| --- | --- |
| history_start | 2024-01-01 00:00:00+02:00 |
| pilot_oblast | Ternopilska oblast |
| pilot_target_region | Ternopilska oblast::Ternopilskyi raion |
| mapped_raion_count | 118 |
| combined_event_rows | 450306 |
| observed_raion_rows | 74054 |
| synthetic_backfill_rows | 376252 |
| synthetic_weight | 0.35 |
| combined_unique_regions | 118 |

## Benchmark Metrics

- target region: `Ternopilska oblast::Ternopilskyi raion`
- train rows: `40845`
- test rows: `2599`
- actual feature count before categorical expansion: `61`
- threshold: `0.1500`
- `ROC-AUC`: `0.5910`
- `PR-AUC`: `0.1133`
- precision: `0.1095`
- recall: `0.2296`
- `F1`: `0.1483`

## Runtime

| stage | runtime_seconds |
| --- | --- |
| load_and_backfill | 6.938110 |
| regional_series_construction | 6.339404 |
| feature_matrix_construction | 13.474658 |
| model_fit_and_threshold_tuning | 45.760518 |
| metrics_packaging | 0.039122 |
| total_benchmark | 72.551812 |

## Comparison To Version 6 Shared Reference

- shared reference name: `30min_plus_seasonality`
- shared reference `ROC-AUC`: `0.8130`
- shared reference `PR-AUC`: `0.4230`
- shared reference precision: `0.4570`
- shared reference recall: `0.3868`
- shared reference `F1`: `0.4190`

## Recommendation

- estimated 3-raion runtime from this benchmark: `217.7` seconds
- recommendation: `Scale to all 3 Ternopil raions`

## Artifacts

- [reduced_raion_history_summary.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/raion_pilot/reduced_raion_history_summary.csv>)
- [reduced_ternopil_raion_benchmark_metrics.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/raion_pilot/reduced_ternopil_raion_benchmark_metrics.csv>)
- [reduced_ternopil_raion_benchmark_runtime.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/raion_pilot/reduced_ternopil_raion_benchmark_runtime.csv>)
- [reduced_ternopil_raion_benchmark_comparison.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/raion_pilot/reduced_ternopil_raion_benchmark_comparison.csv>)
- [reduced_ternopil_raion_benchmark_parameters.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/raion_pilot/reduced_ternopil_raion_benchmark_parameters.csv>)
- [REDUCED_TERNOPIL_RAION_BENCHMARK.md](</C:/Users/md180/OneDrive/Документы/New project/docs/REDUCED_TERNOPIL_RAION_BENCHMARK.md>)
