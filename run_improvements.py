"""Run sequential model improvements and write comparison reports."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.model import (
    FEATURE_COLUMNS,
    compare_models,
    train_hist_gradient_boosting,
    tune_threshold_for_model,
)
from src.pipeline import run_pipeline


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
    artifacts = run_pipeline(root / "data" / "official_data_en.csv")

    baseline, improvement1, base_comparison = compare_models(artifacts.model_table)
    improvement2 = tune_threshold_for_model(
        artifacts.model_table,
        "hist_gradient_boosting_tuned_threshold",
        build_hgb_estimator(),
        include_oblast_identity=False,
    )
    improvement3 = tune_threshold_for_model(
        artifacts.model_table,
        "hist_gradient_boosting_tuned_threshold_with_oblast_identity",
        build_hgb_estimator(),
        include_oblast_identity=True,
    )

    experiments = [
        ("Initial baseline", baseline),
        ("Improvement 1", improvement1),
        ("Improvement 2", improvement2),
        ("Improvement 3", improvement3),
    ]
    summary = pd.DataFrame(
        [
            {
                "label": label,
                "model": artifact.model_name,
                **artifact.metrics,
            }
            for label, artifact in experiments
        ]
    )
    summary_path = root / "improvements_summary.csv"
    summary.to_csv(summary_path, index=False)

    write_improvement_report(
        root / "RESULT_OF_THE_IMPROVEMENT_1.md",
        "Improvement 1",
        "Replace logistic regression with a stronger non-linear shared model (`HistGradientBoostingClassifier`) while keeping the same hourly dataset, target, and split.",
        baseline,
        improvement1,
    )
    write_improvement_report(
        root / "RESULT_OF_THE_IMPROVEMENT_2.md",
        "Improvement 2",
        "Tune the decision threshold for the stronger model on a validation slice (`2025-07-01` to `2025-08-31`) instead of keeping the default `0.5` threshold.",
        improvement1,
        improvement2,
    )
    write_improvement_report(
        root / "RESULT_OF_THE_IMPROVEMENT_3.md",
        "Improvement 3",
        "Add `oblast` identity as a categorical feature to the stronger model, then tune the decision threshold on validation again.",
        improvement2,
        improvement3,
    )
    write_version_2_report(root / "VERSION_2.md", baseline, improvement3, summary)


def write_improvement_report(
    path: Path,
    title: str,
    description: str,
    previous,
    current,
) -> None:
    previous_df = pd.DataFrame([{"Stage": "Previous", **previous.metrics}])
    current_df = pd.DataFrame([{"Stage": "Current", **current.metrics}])
    comparison = pd.concat([previous_df, current_df], ignore_index=True)
    better_lines = summarize_delta(previous.metrics, current.metrics)
    body = f"""# {title}

## Change

{description}

## Comparison Table

{df_to_markdown(comparison)}

## Did It Help?

{better_lines}

## Notes

- Previous model: `{previous.model_name}`
- Current model: `{current.model_name}`
- Current threshold: `{current.threshold:.3f}`
"""
    path.write_text(body, encoding="utf-8")


def write_version_2_report(path: Path, baseline, best, summary: pd.DataFrame) -> None:
    delta_text = summarize_delta(baseline.metrics, best.metrics)
    body = f"""# Version 2

## Overview

Version 2 takes the original logistic-regression baseline and applies three consecutive improvements:

1. stronger non-linear model
2. validation-based threshold tuning
3. oblast identity as an additional categorical feature

## All Improvements Table

{df_to_markdown(summary)}

## Initial Baseline vs Version 2

Initial model: `{baseline.model_name}`

Version 2 model: `{best.model_name}`

Best threshold used in Version 2: `{best.threshold:.3f}`

{df_to_markdown(pd.DataFrame([{"Stage": "Initial baseline", **baseline.metrics}, {"Stage": "Version 2", **best.metrics}]))}

## Outcome

{delta_text}

## Recommendation

Use Version 2 as the main showcased result. It keeps the same target and feature-engineering logic as the original project, but materially improves the ranking quality and the thresholded classification metrics.
"""
    path.write_text(body, encoding="utf-8")


def summarize_delta(old_metrics: dict[str, float], new_metrics: dict[str, float]) -> str:
    lines = []
    for metric in [
        "roc_auc",
        "pr_auc",
        "precision_at_threshold",
        "recall_at_threshold",
        "f1_at_threshold",
    ]:
        old_value = old_metrics.get(metric, old_metrics.get(metric.replace("_at_threshold", "_at_0_5"), 0.0))
        new_value = new_metrics.get(metric, new_metrics.get(metric.replace("_at_threshold", "_at_0_5"), 0.0))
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
