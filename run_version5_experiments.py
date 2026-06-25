"""Run lightweight Version 5 refinements around the current best setup."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

from src.model import (
    FEATURE_COLUMNS,
    build_preprocessor,
    select_best_threshold,
    split_train_validation_test,
)
from src.pipeline import run_pipeline


NO_NEIGHBOR_FEATURE_COLUMNS = [
    feature
    for feature in FEATURE_COLUMNS
    if not (
        feature.startswith("direct_")
        or feature.startswith("ring2_")
        or feature in {"all_oblasts_active_now_count", "all_oblasts_active_30m_ago_count", "all_oblasts_active_delta_30m", "all_oblasts_starts_last_1h"}
    )
]


def main() -> None:
    root = Path(__file__).resolve().parent
    artifacts = run_pipeline(root / "data" / "official_data_en.csv", target_horizon_hours=3)
    train_df, validation_df, test_df = split_train_validation_test(artifacts.model_table)

    candidates = [
        {
            "name": "v4_reference",
            "learning_rate": 0.05,
            "max_depth": 6,
            "max_iter": 250,
            "min_samples_leaf": 40,
            "l2_regularization": 0.1,
        },
        {
            "name": "lower_lr_more_trees",
            "learning_rate": 0.03,
            "max_depth": 6,
            "max_iter": 400,
            "min_samples_leaf": 40,
            "l2_regularization": 0.1,
        },
        {
            "name": "shallower_tree",
            "learning_rate": 0.05,
            "max_depth": 4,
            "max_iter": 300,
            "min_samples_leaf": 40,
            "l2_regularization": 0.1,
        },
        {
            "name": "deeper_tree",
            "learning_rate": 0.05,
            "max_depth": 8,
            "max_iter": 250,
            "min_samples_leaf": 30,
            "l2_regularization": 0.1,
        },
        {
            "name": "stronger_regularization",
            "learning_rate": 0.05,
            "max_depth": 6,
            "max_iter": 250,
            "min_samples_leaf": 40,
            "l2_regularization": 1.0,
        },
        {
            "name": "larger_leaf",
            "learning_rate": 0.05,
            "max_depth": 6,
            "max_iter": 250,
            "min_samples_leaf": 80,
            "l2_regularization": 0.1,
        },
    ]

    rows = []
    best_candidate = None
    best_validation_score = None
    for params in candidates:
        result = evaluate_candidate(train_df, validation_df, test_df, params)
        rows.append(result)
        score = (result["validation_pr_auc"], result["validation_f1"])
        if best_validation_score is None or score > best_validation_score:
            best_validation_score = score
            best_candidate = result

    summary = pd.DataFrame(rows).sort_values(["validation_pr_auc", "validation_f1"], ascending=[False, False])
    summary.to_csv(root / "version5_candidate_summary.csv", index=False)

    reference = summary.loc[summary["name"] == "v4_reference"].iloc[0].to_dict()
    best = dict(best_candidate)
    if best["name"] != "v4_reference":
        write_version5(root / "VERSION_5.md", reference, best, summary)

    write_improvement_report(root / "RESULT_OF_THE_IMPROVEMENT_9_FINE_TUNING.md", reference, best, summary)
    write_experiment_log(root)


def evaluate_candidate(train_df: pd.DataFrame, validation_df: pd.DataFrame, test_df: pd.DataFrame, params: dict[str, float | int | str]) -> dict[str, float | int | str]:
    feature_columns = NO_NEIGHBOR_FEATURE_COLUMNS
    estimator = HistGradientBoostingClassifier(
        learning_rate=params["learning_rate"],
        max_depth=params["max_depth"],
        max_iter=params["max_iter"],
        min_samples_leaf=params["min_samples_leaf"],
        l2_regularization=params["l2_regularization"],
        random_state=42,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(False, feature_columns)),
            ("classifier", estimator),
        ]
    )
    pipeline.fit(train_df[feature_columns], train_df["target"])

    validation_probs = pipeline.predict_proba(validation_df[feature_columns])[:, 1]
    validation_threshold = select_best_threshold(validation_df["target"].to_numpy(), validation_probs)
    validation_preds = (validation_probs >= validation_threshold).astype(int)

    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, precision_score, recall_score

    full_train_df = pd.concat([train_df, validation_df], ignore_index=True)
    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(False, feature_columns)),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    learning_rate=params["learning_rate"],
                    max_depth=params["max_depth"],
                    max_iter=params["max_iter"],
                    min_samples_leaf=params["min_samples_leaf"],
                    l2_regularization=params["l2_regularization"],
                    random_state=42,
                ),
            ),
        ]
    )
    full_pipeline.fit(full_train_df[feature_columns], full_train_df["target"])
    test_probs = full_pipeline.predict_proba(test_df[feature_columns])[:, 1]
    test_preds = (test_probs >= validation_threshold).astype(int)

    return {
        "name": params["name"],
        "learning_rate": params["learning_rate"],
        "max_depth": params["max_depth"],
        "max_iter": params["max_iter"],
        "min_samples_leaf": params["min_samples_leaf"],
        "l2_regularization": params["l2_regularization"],
        "threshold": float(validation_threshold),
        "validation_roc_auc": float(roc_auc_score(validation_df["target"], validation_probs)),
        "validation_pr_auc": float(average_precision_score(validation_df["target"], validation_probs)),
        "validation_precision": float(precision_score(validation_df["target"], validation_preds, zero_division=0)),
        "validation_recall": float(recall_score(validation_df["target"], validation_preds, zero_division=0)),
        "validation_f1": float(f1_score(validation_df["target"], validation_preds, zero_division=0)),
        "test_roc_auc": float(roc_auc_score(test_df["target"], test_probs)),
        "test_pr_auc": float(average_precision_score(test_df["target"], test_probs)),
        "test_precision": float(precision_score(test_df["target"], test_preds, zero_division=0)),
        "test_recall": float(recall_score(test_df["target"], test_preds, zero_division=0)),
        "test_f1": float(f1_score(test_df["target"], test_preds, zero_division=0)),
    }


def write_version5(path: Path, reference: dict, best: dict, summary: pd.DataFrame) -> None:
    comparison = pd.DataFrame(
        [
            {
                "Stage": "Version 4 reference",
                "test_roc_auc": reference["test_roc_auc"],
                "test_pr_auc": reference["test_pr_auc"],
                "threshold": reference["threshold"],
                "test_precision": reference["test_precision"],
                "test_recall": reference["test_recall"],
                "test_f1": reference["test_f1"],
            },
            {
                "Stage": "Version 5",
                "test_roc_auc": best["test_roc_auc"],
                "test_pr_auc": best["test_pr_auc"],
                "threshold": best["threshold"],
                "test_precision": best["test_precision"],
                "test_recall": best["test_recall"],
                "test_f1": best["test_f1"],
            },
        ]
    )
    body = f"""# Version 5

## Overview

Version 5 keeps the simplified 3-hour setup from Version 4 and makes only small model-level refinements through a lightweight hyperparameter search.

Winning candidate: `{best["name"]}`

## Candidate Summary

{df_to_markdown(summary)}

## Version 4 vs Version 5

{df_to_markdown(comparison)}

## Outcome

- `test_roc_auc`: `{reference["test_roc_auc"]:.4f}` -> `{best["test_roc_auc"]:.4f}`
- `test_pr_auc`: `{reference["test_pr_auc"]:.4f}` -> `{best["test_pr_auc"]:.4f}`
- `test_precision`: `{reference["test_precision"]:.4f}` -> `{best["test_precision"]:.4f}`
- `test_recall`: `{reference["test_recall"]:.4f}` -> `{best["test_recall"]:.4f}`
- `test_f1`: `{reference["test_f1"]:.4f}` -> `{best["test_f1"]:.4f}`
"""
    path.write_text(body, encoding="utf-8")


def write_improvement_report(path: Path, reference: dict, best: dict, summary: pd.DataFrame) -> None:
    body = f"""# Improvement 9: Fine-Tuning Around Version 4

## Goal

Make small, local improvements around the current best Version 4 setup without changing the target definition or feature philosophy.

## Candidate Table

{df_to_markdown(summary)}

## Best Candidate

- Name: `{best["name"]}`
- Threshold: `{best["threshold"]:.3f}`
- Validation PR-AUC: `{best["validation_pr_auc"]:.4f}`
- Test PR-AUC: `{best["test_pr_auc"]:.4f}`
- Test F1: `{best["test_f1"]:.4f}`

## Reference Comparison

- Reference candidate: `{reference["name"]}`
- Reference test PR-AUC: `{reference["test_pr_auc"]:.4f}`
- Best test PR-AUC: `{best["test_pr_auc"]:.4f}`
- Reference test F1: `{reference["test_f1"]:.4f}`
- Best test F1: `{best["test_f1"]:.4f}`
"""
    path.write_text(body, encoding="utf-8")


def write_experiment_log(root: Path) -> None:
    body = """# Experiment Log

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
- See `version5_candidate_summary.csv` and `RESULT_OF_THE_IMPROVEMENT_9_FINE_TUNING.md` for exact candidate comparisons.
"""
    (root / "EXPERIMENT_LOG.md").write_text(body, encoding="utf-8")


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
