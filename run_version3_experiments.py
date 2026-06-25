"""Run Version 3 candidate experiments and write reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.model import per_oblast_metrics, tune_threshold_for_model
from src.pipeline import run_pipeline


FRONTLINE_EXCLUDED = [
    "Donetska oblast",
    "Luhanska oblast",
    "Kharkivska oblast",
    "Zaporizka oblast",
    "Khersonska oblast",
    "Sumska oblast",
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

    version2_artifacts = run_pipeline(data_path, target_horizon_hours=1)
    version2_model = tune_threshold_for_model(
        version2_artifacts.model_table,
        "version2_reference",
        build_hgb_estimator(),
        include_oblast_identity=False,
    )
    oblast_metrics = per_oblast_metrics(version2_model)
    oblast_metrics.to_csv(root / "per_oblast_metrics_version2.csv", index=False)
    write_per_oblast_report(root / "RESULT_OF_THE_IMPROVEMENT_4_PER_OBLAST.md", oblast_metrics)

    kept_oblasts = [o for o in version2_artifacts.audit["unique_oblasts"] if o not in FRONTLINE_EXCLUDED]
    exclusion_artifacts = run_pipeline(data_path, target_horizon_hours=1, include_oblasts=kept_oblasts)
    exclusion_model = tune_threshold_for_model(
        exclusion_artifacts.model_table,
        "frontline_excluded",
        build_hgb_estimator(),
        include_oblast_identity=False,
    )

    horizon3_artifacts = run_pipeline(data_path, target_horizon_hours=3)
    horizon3_model = tune_threshold_for_model(
        horizon3_artifacts.model_table,
        "three_hour_horizon",
        build_hgb_estimator(),
        include_oblast_identity=False,
    )

    summary = pd.DataFrame(
        [
            {"experiment": "Version 2 reference", **version2_model.metrics},
            {"experiment": "Exclude frontline/eastern oblasts", **exclusion_model.metrics},
            {"experiment": "3-hour horizon", **horizon3_model.metrics},
        ]
    )
    summary.to_csv(root / "version3_experiment_summary.csv", index=False)

    write_comparison_report(
        root / "RESULT_OF_THE_IMPROVEMENT_5_EXCLUSION.md",
        "Improvement 5: Exclusion Experiment",
        "Exclude selected eastern/frontline oblasts from the target set and retrain the Version 2 model on the remaining oblasts.",
        version2_model,
        exclusion_model,
        extra_notes=[
            f"Excluded oblasts: {', '.join(FRONTLINE_EXCLUDED)}",
            f"Remaining oblasts: {len(kept_oblasts)}",
        ],
    )
    write_comparison_report(
        root / "RESULT_OF_THE_IMPROVEMENT_6_3H.md",
        "Improvement 6: 3-Hour Horizon",
        "Keep the same features and model family, but redefine the target to predict whether a new alert starts within the next 3 hours instead of the next 1 hour.",
        version2_model,
        horizon3_model,
        extra_notes=[
            "Reference horizon: 1 hour",
            "Candidate horizon: 3 hours",
        ],
    )

    best_label = "Version 2 reference"
    best_model = version2_model
    for label, model in [
        ("Exclude frontline/eastern oblasts", exclusion_model),
        ("3-hour horizon", horizon3_model),
    ]:
        if model.metrics["pr_auc"] > best_model.metrics["pr_auc"] and model.metrics["f1_at_threshold"] >= best_model.metrics["f1_at_threshold"]:
            best_label = label
            best_model = model

    if best_model is not version2_model:
        write_version3_report(root / "VERSION_3.md", version2_model, best_model, best_label, summary)


def write_per_oblast_report(path: Path, oblast_metrics: pd.DataFrame) -> None:
    worst = oblast_metrics.head(8).copy()
    best = oblast_metrics.sort_values(["pr_auc", "f1"], ascending=[False, False]).head(8).copy()
    body = f"""# Improvement 4: Per-Oblast Evaluation

## Purpose

Before excluding regions, measure how the current Version 2 setup behaves separately in each oblast.

## Weakest Oblasts By PR-AUC / F1

{df_to_markdown(worst)}

## Strongest Oblasts By PR-AUC / F1

{df_to_markdown(best)}

## Interpretation

- Weak performance is not purely an east-vs-west story.
- Some frontline oblasts are among the strongest regions in the current setup.
- Several oblasts have extremely sparse positives in the test window, which makes thresholded prediction fragile there.

## Artifact

- [per_oblast_metrics_version2.csv](</C:/Users/md180/OneDrive/Документы/New project/per_oblast_metrics_version2.csv>)
"""
    path.write_text(body, encoding="utf-8")


def write_comparison_report(path: Path, title: str, description: str, previous, current, extra_notes: list[str]) -> None:
    comparison = pd.DataFrame(
        [
            {"Stage": "Version 2 reference", **previous.metrics},
            {"Stage": "Current experiment", **current.metrics},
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

{chr(10).join(f"- {note}" for note in extra_notes)}
"""
    path.write_text(body, encoding="utf-8")


def write_version3_report(path: Path, previous, best, label: str, summary: pd.DataFrame) -> None:
    comparison = pd.DataFrame(
        [
            {"Stage": "Version 2", **previous.metrics},
            {"Stage": "Version 3", **best.metrics},
        ]
    )
    body = f"""# Version 3

## Overview

Version 3 adopts the best follow-up experiment after Version 2.

Winning experiment: `{label}`

## Experiment Summary

{df_to_markdown(summary)}

## Version 2 vs Version 3

{df_to_markdown(comparison)}

## Outcome

{summarize_delta(previous.metrics, best.metrics)}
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
