"""Run final Version 6 experiments with seasonality, finer snapshots, and recency weighting."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.model import tune_threshold_for_model
from src.pipeline import run_pipeline


V4_REFERENCE_FEATURES = [
    "time_since_local_last_start_hours",
    "time_since_local_last_end_hours",
    "local_alert_active_now",
    "alerts_started_last_3h",
    "alerts_started_last_6h",
    "alerts_started_last_24h",
    "minutes_under_alert_last_6h",
    "minutes_under_alert_last_24h",
    "fraction_of_time_under_alert_past_30d",
    "mean_alert_duration_past_30d",
    "median_alert_duration_past_30d",
    "hour_of_day",
    "day_of_week",
    "month",
    "is_weekend",
    "is_public_holiday",
]

V6_SEASONAL_FEATURES = V4_REFERENCE_FEATURES + [
    "day_of_year_sin",
    "day_of_year_cos",
]

V6_DYNAMIC_LOCAL_FEATURES = V6_SEASONAL_FEATURES + [
    "alerts_started_last_1h",
]


def build_hgb_estimator() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_depth=6,
        max_iter=250,
        min_samples_leaf=40,
        l2_regularization=0.1,
        random_state=42,
    )


def main() -> None:
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "official_data_en.csv"
    experiments_dir = root / "outputs" / "experiments"
    docs_dir = root / "docs"
    improvements_dir = docs_dir / "improvements"
    experiments_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)
    improvements_dir.mkdir(parents=True, exist_ok=True)

    hourly_artifacts = run_pipeline(data_path, target_horizon_hours=3, freq_minutes=60)
    halfhour_artifacts = run_pipeline(data_path, target_horizon_hours=3, freq_minutes=30)

    candidates = []
    candidates.append(
        evaluate_config(
            "v4_reference",
            hourly_artifacts,
            V4_REFERENCE_FEATURES,
            use_recency_weights=False,
        )
    )
    candidates.append(
        evaluate_config(
            "seasonality_only",
            hourly_artifacts,
            V6_SEASONAL_FEATURES,
            use_recency_weights=False,
        )
    )
    candidates.append(
        evaluate_config(
            "30min_plus_seasonality",
            halfhour_artifacts,
            V6_SEASONAL_FEATURES,
            use_recency_weights=False,
        )
    )
    candidates.append(
        evaluate_config(
            "30min_plus_seasonality_plus_recency_weights",
            halfhour_artifacts,
            V6_SEASONAL_FEATURES,
            use_recency_weights=True,
        )
    )
    candidates.append(
        evaluate_config(
            "30min_plus_seasonality_plus_local_1h",
            halfhour_artifacts,
            V6_DYNAMIC_LOCAL_FEATURES,
            use_recency_weights=True,
        )
    )

    summary = pd.DataFrame(candidates).sort_values(["test_pr_auc", "test_f1"], ascending=[False, False])
    summary.to_csv(experiments_dir / "version6_experiment_summary.csv", index=False)

    reference = next(row for row in candidates if row["name"] == "v4_reference")
    best = summary.iloc[0].to_dict()
    write_report(improvements_dir / "RESULT_OF_THE_IMPROVEMENT_10_VERSION6.md", reference, best, summary)

    if best["name"] != "v4_reference" and best["test_pr_auc"] > reference["test_pr_auc"] and best["test_f1"] >= reference["test_f1"]:
        write_version6(docs_dir / "VERSION_6.md", reference, best, summary)

    update_experiment_log(docs_dir)


def evaluate_config(name: str, artifacts, feature_columns: list[str], use_recency_weights: bool) -> dict[str, float | int | str]:
    model = tune_threshold_for_model(
        artifacts.model_table,
        name,
        build_hgb_estimator(),
        include_oblast_identity=False,
        feature_override=feature_columns,
        use_recency_weights=use_recency_weights,
    )
    return {
        "name": name,
        "freq_minutes": int(artifacts.audit["freq_minutes"]),
        "target_horizon_hours": int(artifacts.audit["target_horizon_hours"]),
        "feature_count": len(feature_columns),
        "use_recency_weights": use_recency_weights,
        "threshold": model.threshold,
        "test_roc_auc": model.metrics["roc_auc"],
        "test_pr_auc": model.metrics["pr_auc"],
        "test_precision": model.metrics["precision_at_threshold"],
        "test_recall": model.metrics["recall_at_threshold"],
        "test_f1": model.metrics["f1_at_threshold"],
    }


def write_report(path: Path, reference: dict, best: dict, summary: pd.DataFrame) -> None:
    body = f"""# Improvement 10: Final Version 6 Round

## Goal

Test the final three ideas on this dataset:

1. stronger seasonality representation
2. finer 30-minute snapshots
3. recency-weighted training

## Candidate Table

{df_to_markdown(summary)}

## Reference vs Best Candidate

| Stage | name | freq_minutes | feature_count | use_recency_weights | threshold | test_roc_auc | test_pr_auc | test_precision | test_recall | test_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Reference | {reference["name"]} | {reference["freq_minutes"]} | {reference["feature_count"]} | {reference["use_recency_weights"]} | {reference["threshold"]:.6f} | {reference["test_roc_auc"]:.6f} | {reference["test_pr_auc"]:.6f} | {reference["test_precision"]:.6f} | {reference["test_recall"]:.6f} | {reference["test_f1"]:.6f} |
| Best | {best["name"]} | {int(best["freq_minutes"])} | {int(best["feature_count"])} | {best["use_recency_weights"]} | {best["threshold"]:.6f} | {best["test_roc_auc"]:.6f} | {best["test_pr_auc"]:.6f} | {best["test_precision"]:.6f} | {best["test_recall"]:.6f} | {best["test_f1"]:.6f} |
"""
    path.write_text(body, encoding="utf-8")


def write_version6(path: Path, reference: dict, best: dict, summary: pd.DataFrame) -> None:
    body = f"""# Version 6

## Overview

Version 6 is the final model built on this dataset. It compares Version 4 against seasonality, finer 30-minute snapshots, and recency-weighted training.

Winning candidate: `{best["name"]}`

## Experiment Summary

{df_to_markdown(summary)}

## Version 4 vs Version 6

| Stage | name | freq_minutes | feature_count | use_recency_weights | threshold | test_roc_auc | test_pr_auc | test_precision | test_recall | test_f1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Version 4 reference | {reference["name"]} | {reference["freq_minutes"]} | {reference["feature_count"]} | {reference["use_recency_weights"]} | {reference["threshold"]:.6f} | {reference["test_roc_auc"]:.6f} | {reference["test_pr_auc"]:.6f} | {reference["test_precision"]:.6f} | {reference["test_recall"]:.6f} | {reference["test_f1"]:.6f} |
| Version 6 | {best["name"]} | {int(best["freq_minutes"])} | {int(best["feature_count"])} | {best["use_recency_weights"]} | {best["threshold"]:.6f} | {best["test_roc_auc"]:.6f} | {best["test_pr_auc"]:.6f} | {best["test_precision"]:.6f} | {best["test_recall"]:.6f} | {best["test_f1"]:.6f} |
"""
    path.write_text(body, encoding="utf-8")


def update_experiment_log(docs_dir: Path) -> None:
    log_path = docs_dir / "EXPERIMENT_LOG.md"
    text = log_path.read_text(encoding="utf-8")
    if "## Version 6" in text:
        return
    text += """

## Version 6

- Improvement 10: final round testing better seasonality, 30-minute snapshots, and recency-weighted training.
- See `outputs/experiments/version6_experiment_summary.csv` and `docs/improvements/RESULT_OF_THE_IMPROVEMENT_10_VERSION6.md` for the exact comparisons.
"""
    log_path.write_text(text, encoding="utf-8")


def df_to_markdown(df: pd.DataFrame) -> str:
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
