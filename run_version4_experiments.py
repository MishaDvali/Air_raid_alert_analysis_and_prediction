"""Run Version 4 candidate experiments and write reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.model import FEATURE_COLUMNS, tune_threshold_for_model
from src.pipeline import run_pipeline


V3_FEATURE_COLUMNS = [
    "time_since_local_last_start_hours",
    "time_since_local_last_end_hours",
    "direct_start_recency_min",
    "direct_start_recency_max",
    "direct_start_recency_median",
    "direct_end_recency_min",
    "direct_end_recency_max",
    "direct_end_recency_median",
    "ring2_start_recency_min",
    "ring2_start_recency_max",
    "ring2_start_recency_median",
    "ring2_end_recency_min",
    "ring2_end_recency_max",
    "ring2_end_recency_median",
    "direct_neighbors_active_now_count",
    "direct_neighbors_active_30m_ago_count",
    "ring2_neighbors_active_now_count",
    "ring2_neighbors_active_30m_ago_count",
    "all_oblasts_active_now_count",
    "all_oblasts_active_30m_ago_count",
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

NO_NEIGHBOR_FEATURE_COLUMNS = [
    feature
    for feature in FEATURE_COLUMNS
    if not (
        feature.startswith("direct_")
        or feature.startswith("ring2_")
        or feature in {"all_oblasts_active_now_count", "all_oblasts_active_30m_ago_count", "all_oblasts_active_delta_30m", "all_oblasts_starts_last_1h"}
    )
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
    artifacts = run_pipeline(root / "data" / "official_data_en.csv", target_horizon_hours=3)

    version3_model = tune_threshold_for_model(
        artifacts.model_table,
        "version3_reference",
        build_hgb_estimator(),
        include_oblast_identity=False,
        feature_override=V3_FEATURE_COLUMNS,
    )
    no_neighbor_model = tune_threshold_for_model(
        artifacts.model_table,
        "no_neighbor_ablation",
        build_hgb_estimator(),
        include_oblast_identity=False,
        feature_override=NO_NEIGHBOR_FEATURE_COLUMNS,
    )
    version4_model = tune_threshold_for_model(
        artifacts.model_table,
        "version4_dynamic_features",
        build_hgb_estimator(),
        include_oblast_identity=False,
        feature_override=FEATURE_COLUMNS,
    )

    summary = pd.DataFrame(
        [
            {"experiment": "Version 3 reference", **version3_model.metrics},
            {"experiment": "No-neighbor ablation", **no_neighbor_model.metrics},
            {"experiment": "Version 4 dynamic features", **version4_model.metrics},
        ]
    )
    summary.to_csv(root / "version4_experiment_summary.csv", index=False)

    write_report(
        root / "RESULT_OF_THE_IMPROVEMENT_7_NEIGHBOR_ABLATION.md",
        "Improvement 7: Neighbor Ablation",
        "Remove the geography-aware neighbor and national-context feature block while keeping the 3-hour target and the same model family.",
        version3_model,
        no_neighbor_model,
        [
            "Reference: Version 3 feature set with neighbor features",
            "Candidate: same setup without direct/ring2/national neighbor context features",
        ],
    )
    write_report(
        root / "RESULT_OF_THE_IMPROVEMENT_8_DYNAMIC_FEATURES.md",
        "Improvement 8: Dynamic Short-Term Features",
        "Keep the 3-hour target, but add richer short-term dynamic features such as `alerts_started_last_1h`, neighbor starts in the last hour, and 30-minute active-count deltas.",
        version3_model,
        version4_model,
        [
            "Reference: Version 3 feature set",
            "Candidate: Version 3 plus short-term dynamic features",
        ],
    )

    if version4_model.metrics["pr_auc"] > version3_model.metrics["pr_auc"] and version4_model.metrics["f1_at_threshold"] >= version3_model.metrics["f1_at_threshold"]:
        write_version4(root / "VERSION_4.md", version3_model, version4_model, summary)


def write_report(path: Path, title: str, description: str, previous, current, notes: list[str]) -> None:
    comparison = pd.DataFrame(
        [
            {"Stage": "Reference", **previous.metrics},
            {"Stage": "Current", **current.metrics},
        ]
    )
    body = f"""# {title}

## Change

{description}

## Comparison Table

{df_to_markdown(comparison)}

## Effect

{summarize_delta(previous.metrics, current.metrics)}

## Notes

{chr(10).join(f"- {note}" for note in notes)}
"""
    path.write_text(body, encoding="utf-8")


def write_version4(path: Path, version3, version4, summary: pd.DataFrame) -> None:
    comparison = pd.DataFrame(
        [
            {"Stage": "Version 3", **version3.metrics},
            {"Stage": "Version 4", **version4.metrics},
        ]
    )
    body = f"""# Version 4

## Overview

Version 4 keeps the successful 3-hour target from Version 3 and improves the feature set with richer short-term dynamic signals.

## Experiment Summary

{df_to_markdown(summary)}

## Version 3 vs Version 4

{df_to_markdown(comparison)}

## Outcome

{summarize_delta(version3.metrics, version4.metrics)}

## Interpretation

Version 4 tests whether short-term change features add value beyond the already-strong Version 3 setup. It also includes a no-neighbor ablation to show whether the geography block is still important.
"""
    path.write_text(body, encoding="utf-8")


def summarize_delta(old_metrics: dict[str, float], new_metrics: dict[str, float]) -> str:
    lines = []
    for metric in ["roc_auc", "pr_auc", "precision_at_threshold", "recall_at_threshold", "f1_at_threshold"]:
        old_value = old_metrics[metric]
        new_value = new_metrics[metric]
        delta = new_value - old_value
        direction = "improved" if delta > 0 else "decreased" if delta < 0 else "stayed the same"
        lines.append(f"- `{metric}` {direction} from `{old_value:.4f}` to `{new_value:.4f}` (`{delta:+.4f}`)")
    return "\n".join(lines)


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
