"""Train the Version 6 model on the latest projected oblast-level alerts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from src.model import fit_full_model, save_model_pickle
from src.pipeline import run_pipeline_operational


V6_SEASONAL_FEATURES = [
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
    "day_of_year_sin",
    "day_of_year_cos",
]

VERSION6_THRESHOLD = 0.30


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
    operational_dir = root / "outputs" / "operational"
    docs_dir = root / "docs"
    operational_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    artifacts = run_pipeline_operational(data_path, target_horizon_hours=3, freq_minutes=30)
    model = fit_full_model(
        artifacts.model_table,
        "version6_operational_latest",
        build_hgb_estimator(),
        threshold=VERSION6_THRESHOLD,
        include_oblast_identity=False,
        feature_override=V6_SEASONAL_FEATURES,
    )

    latest_timestamp = artifacts.model_table["timestamp"].max()
    latest_scores = (
        model.test_results.loc[model.test_results["timestamp"] == latest_timestamp, ["oblast", "timestamp", "probability", "prediction"]]
        .sort_values("probability", ascending=False)
        .reset_index(drop=True)
    )
    audit_df = build_operational_audit_df(artifacts.audit)

    audit_df.to_csv(operational_dir / "version6_operational_latest_audit.csv", index=False)
    latest_scores.to_csv(operational_dir / "version6_operational_latest_scores.csv", index=False)
    model.feature_importance.head(30).to_csv(operational_dir / "version6_operational_feature_importance_top30.csv", index=False)
    save_model_pickle(model, operational_dir / "version6_operational_latest_model.pkl")

    report = build_report(audit_df, latest_scores, artifacts)
    (docs_dir / "VERSION_6_OPERATIONAL_LATEST.md").write_text(report, encoding="utf-8")

    print("=== VERSION 6 OPERATIONAL LATEST AUDIT ===")
    print(audit_df.to_string(index=False))
    print("\n=== LATEST OBLAST SCORES ===")
    print(latest_scores.to_string(index=False))


def build_operational_audit_df(audit: dict[str, object]) -> pd.DataFrame:
    rows = [
        {"metric": "projection_note", "value": audit["projection_note"]},
        {"metric": "total_rows_in_raw_csv", "value": str(audit["total_rows"])},
        {"metric": "rows_with_oblast_label", "value": str(audit["rows_with_oblast_label"])},
        {"metric": "projected_rows_before_dedup", "value": str(audit["projected_rows_before_dedup"])},
        {"metric": "projected_rows_after_dedup", "value": str(audit["projected_rows_after_dedup"])},
        {"metric": "covered_oblasts", "value": str(len(audit["unique_oblasts"]))},
        {"metric": "covered_period_start", "value": str(audit["min_started_kyiv"])},
        {"metric": "covered_period_end", "value": str(audit["max_started_kyiv"])},
        {"metric": "freq_minutes", "value": str(audit["freq_minutes"])},
        {"metric": "target_horizon_hours", "value": str(audit["target_horizon_hours"])},
        {"metric": "level_mix_before_dedup", "value": str(audit["level_mix_before_dedup"])},
    ]
    return pd.DataFrame(rows)


def build_report(audit_df: pd.DataFrame, latest_scores: pd.DataFrame, artifacts) -> str:
    latest_ts = latest_scores["timestamp"].iloc[0]
    top5 = latest_scores.head(5)
    top_lines = "\n".join(
        f"- `{row.oblast}`: probability `{row.probability:.4f}`, prediction `{int(row.prediction)}`"
        for row in top5.itertuples(index=False)
    )
    return f"""# Version 6 Operational Latest Retrain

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

{df_to_markdown(audit_df)}

## Latest Available Oblast Scores

The latest modeled timestamp is `{latest_ts}`.

Top 5 oblast risk scores for a new alert start in the next `3` hours:

{top_lines}

## Model Table Size

- rows in operational modeling table: `{len(artifacts.model_table)}`
- cleaned projected alert events: `{len(artifacts.cleaned_alerts)}`

## Artifacts

- [VERSION_6_OPERATIONAL_LATEST.md](</C:/Users/md180/OneDrive/Документы/New project/docs/VERSION_6_OPERATIONAL_LATEST.md>)
- [version6_operational_latest_audit.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/operational/version6_operational_latest_audit.csv>)
- [version6_operational_latest_scores.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/operational/version6_operational_latest_scores.csv>)
- [version6_operational_feature_importance_top30.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/operational/version6_operational_feature_importance_top30.csv>)
- [version6_operational_latest_model.pkl](</C:/Users/md180/OneDrive/Документы/New project/outputs/operational/version6_operational_latest_model.pkl>)
"""


def df_to_markdown(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |"
    separator = "| " + " | ".join(["---"] * len(df.columns)) + " |"
    rows = []
    for _, row in df.iterrows():
        rows.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join([header, separator, *rows])


if __name__ == "__main__":
    main()
