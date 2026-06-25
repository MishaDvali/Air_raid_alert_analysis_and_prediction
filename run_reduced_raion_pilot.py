"""Run the reduced-feature raion pilot benchmark for Ternopilskyi raion."""

from __future__ import annotations

from pathlib import Path

from src.raion_pilot import (
    REDUCED_HISTORY_START,
    build_history_summary,
    run_reduced_ternopil_raion_benchmark,
)


def main() -> None:
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "official_data_en.csv"
    raion_dir = root / "outputs" / "raion_pilot"
    docs_dir = root / "docs"
    raion_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    artifacts = run_reduced_ternopil_raion_benchmark(data_path)

    artifacts.mapping_df.to_csv(root / "data" / "oblast_to_raions.csv", index=False)
    history_summary_df = build_history_summary(artifacts.mapping_df, artifacts.combined_events, REDUCED_HISTORY_START)
    history_summary_df.to_csv(raion_dir / "reduced_raion_history_summary.csv", index=False)
    artifacts.pilot_metrics.to_csv(raion_dir / "reduced_ternopil_raion_benchmark_metrics.csv", index=False)
    artifacts.runtime_df.to_csv(raion_dir / "reduced_ternopil_raion_benchmark_runtime.csv", index=False)
    artifacts.comparison_df.to_csv(raion_dir / "reduced_ternopil_raion_benchmark_comparison.csv", index=False)
    artifacts.parameter_df.to_csv(raion_dir / "reduced_ternopil_raion_benchmark_parameters.csv", index=False)

    report = build_report(artifacts, history_summary_df)
    (docs_dir / "REDUCED_TERNOPIL_RAION_BENCHMARK.md").write_text(report, encoding="utf-8")

    print("=== REDUCED TERNOPIL RAION BENCHMARK METRICS ===")
    print(artifacts.pilot_metrics.to_string(index=False))
    print("\n=== RUNTIME ===")
    print(artifacts.runtime_df.to_string(index=False))
    print("\n=== PARAMETERS ===")
    print(artifacts.parameter_df.to_string(index=False))


def build_report(artifacts, history_summary_df) -> str:
    comparison = artifacts.comparison_df.iloc[0].to_dict()
    metrics = artifacts.pilot_metrics.iloc[0].to_dict()
    recommendation = (
        "Scale to all 3 Ternopil raions"
        if float(comparison["pilot_total_runtime_seconds"]) < 1800
        else "Keep one-raion scope until more optimization is added"
    )
    return f"""# Reduced Ternopil Raion Benchmark

## What Was Built

This benchmark keeps the synthetic-history raion approach but shrinks the context block:

- full local features for `Ternopilskyi raion`
- explicit compact features for the other `2` raions in `Ternopilska oblast`
- aggregated context for the `5` neighboring oblasts
- one far-Ukraine aggregate block for all non-neighboring oblasts

The history window starts at `2024-01-01` and keeps the existing `30-minute` snapshots plus `3-hour` forecast horizon.

## History Summary

{df_to_markdown(history_summary_df)}

## Benchmark Metrics

- target region: `{metrics["target_region"]}`
- train rows: `{int(metrics["train_rows"])}`
- test rows: `{int(metrics["test_rows"])}`
- actual feature count before categorical expansion: `{int(metrics["feature_count"])}`
- threshold: `{metrics["threshold"]:.4f}`
- `ROC-AUC`: `{metrics["roc_auc"]:.4f}`
- `PR-AUC`: `{metrics["pr_auc"]:.4f}`
- precision: `{metrics["precision_at_threshold"]:.4f}`
- recall: `{metrics["recall_at_threshold"]:.4f}`
- `F1`: `{metrics["f1_at_threshold"]:.4f}`

## Runtime

{df_to_markdown(artifacts.runtime_df)}

## Comparison To Version 6 Shared Reference

- shared reference name: `{comparison["reference_name"]}`
- shared reference `ROC-AUC`: `{comparison["reference_test_roc_auc"]:.4f}`
- shared reference `PR-AUC`: `{comparison["reference_test_pr_auc"]:.4f}`
- shared reference precision: `{comparison["reference_test_precision"]:.4f}`
- shared reference recall: `{comparison["reference_test_recall"]:.4f}`
- shared reference `F1`: `{comparison["reference_test_f1"]:.4f}`

## Recommendation

- estimated 3-raion runtime from this benchmark: `{comparison["estimated_three_raion_runtime_seconds"]:.1f}` seconds
- recommendation: `{recommendation}`

## Artifacts

- [reduced_raion_history_summary.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/raion_pilot/reduced_raion_history_summary.csv>)
- [reduced_ternopil_raion_benchmark_metrics.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/raion_pilot/reduced_ternopil_raion_benchmark_metrics.csv>)
- [reduced_ternopil_raion_benchmark_runtime.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/raion_pilot/reduced_ternopil_raion_benchmark_runtime.csv>)
- [reduced_ternopil_raion_benchmark_comparison.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/raion_pilot/reduced_ternopil_raion_benchmark_comparison.csv>)
- [reduced_ternopil_raion_benchmark_parameters.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/raion_pilot/reduced_ternopil_raion_benchmark_parameters.csv>)
- [REDUCED_TERNOPIL_RAION_BENCHMARK.md](</C:/Users/md180/OneDrive/Документы/New project/docs/REDUCED_TERNOPIL_RAION_BENCHMARK.md>)
"""


def df_to_markdown(df) -> str:
    header = "| " + " | ".join(df.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = []
    for _, row in df.iterrows():
        formatted = []
        for value in row:
            if isinstance(value, float):
                formatted.append(f"{value:.6f}")
            else:
                formatted.append(str(value))
        rows.append("| " + " | ".join(formatted) + " |")
    return "\n".join([header, separator, *rows])


if __name__ == "__main__":
    main()
