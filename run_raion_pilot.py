"""Run the raion-level synthetic-history pilot for Ternopil."""

from __future__ import annotations

from pathlib import Path

from src.raion_pilot import run_ternopil_raion_pilot


def main() -> None:
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "official_data_en.csv"
    artifacts = run_ternopil_raion_pilot(data_path)

    artifacts.mapping_df.to_csv(root / "data" / "oblast_to_raions.csv", index=False)
    artifacts.combined_events.to_csv(root / "data" / "raion_history_with_backfill.csv", index=False)
    artifacts.pilot_metrics.to_csv(root / "ternopil_raion_pilot_metrics.csv", index=False)
    artifacts.runtime_df.to_csv(root / "ternopil_raion_pilot_runtime.csv", index=False)
    artifacts.comparison_df.to_csv(root / "ternopil_raion_pilot_comparison.csv", index=False)
    artifacts.parameter_df.to_csv(root / "ternopil_raion_pilot_parameters.csv", index=False)

    report = build_report(artifacts)
    (root / "TERNOPIL_RAION_PILOT_RESULTS.md").write_text(report, encoding="utf-8")

    print("=== TERNOPIL RAION PILOT METRICS ===")
    print(artifacts.pilot_metrics.to_string(index=False))
    print("\n=== RUNTIME ===")
    print(artifacts.runtime_df.to_string(index=False))
    print("\n=== PARAMETERS ===")
    print(artifacts.parameter_df.to_string(index=False))


def build_report(artifacts) -> str:
    comparison = artifacts.comparison_df.iloc[0].to_dict()
    avg_metrics = artifacts.pilot_metrics[["roc_auc", "pr_auc", "precision_at_threshold", "recall_at_threshold", "f1_at_threshold"]].mean()
    return f"""# Ternopil Raion Pilot Results

## What Was Built

This pilot introduces a raion-aware historical representation by:

- keeping observed raion alerts unchanged
- copying old oblast-wide alerts to all child raions
- marking those copied rows as synthetic
- downweighting synthetic historical rows during training
- training one separate model for each raion in Ternopilska oblast
- giving each target-raion model signals from all raions in Ukraine

## Pilot Scope

- Pilot oblast: `Ternopilska oblast`
- Target raions: `3`
- Countrywide feature-source raions: `{comparison["country_raion_count"]}`
- Snapshot frequency: `30 minutes`
- Forecast horizon: `3 hours`

## Average Pilot Metrics

- mean `ROC-AUC`: `{avg_metrics["roc_auc"]:.4f}`
- mean `PR-AUC`: `{avg_metrics["pr_auc"]:.4f}`
- mean precision: `{avg_metrics["precision_at_threshold"]:.4f}`
- mean recall: `{avg_metrics["recall_at_threshold"]:.4f}`
- mean `F1`: `{avg_metrics["f1_at_threshold"]:.4f}`

## Per-Target Metrics

{df_to_markdown(artifacts.pilot_metrics)}

## Runtime

{df_to_markdown(artifacts.runtime_df)}

Estimated full-country runtime by linear scaling:

- `{comparison["estimated_full_country_runtime_seconds"]:.1f}` seconds

## Comparison To Current Shared Reference

- shared reference name: `{comparison["reference_name"]}`
- shared reference `ROC-AUC`: `{comparison["reference_test_roc_auc"]:.4f}`
- shared reference `PR-AUC`: `{comparison["reference_test_pr_auc"]:.4f}`
- shared reference precision: `{comparison["reference_test_precision"]:.4f}`
- shared reference recall: `{comparison["reference_test_recall"]:.4f}`
- shared reference `F1`: `{comparison["reference_test_f1"]:.4f}`

## Artifacts

- [oblast_to_raions.csv](</C:/Users/md180/OneDrive/Документы/New project/data/oblast_to_raions.csv>)
- [raion_history_with_backfill.csv](</C:/Users/md180/OneDrive/Документы/New project/data/raion_history_with_backfill.csv>)
- [ternopil_raion_pilot_metrics.csv](</C:/Users/md180/OneDrive/Документы/New project/ternopil_raion_pilot_metrics.csv>)
- [ternopil_raion_pilot_runtime.csv](</C:/Users/md180/OneDrive/Документы/New project/ternopil_raion_pilot_runtime.csv>)
- [ternopil_raion_pilot_comparison.csv](</C:/Users/md180/OneDrive/Документы/New project/ternopil_raion_pilot_comparison.csv>)
- [ternopil_raion_pilot_parameters.csv](</C:/Users/md180/OneDrive/Документы/New project/ternopil_raion_pilot_parameters.csv>)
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
