"""Raion-level synthetic-history pilot pipeline for Ternopil."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from .adjacency import DIRECT_NEIGHBORS
from .pipeline import (
    KYIV_TZ,
    active_counts_at_times,
    compute_timebin_alert_minutes,
    floor_series_to_bucket,
    floor_timestamp_to_bucket,
    recency_hours,
    rolling_sum_from_hourly_counts,
)


SYNTHETIC_WEIGHT = 0.35
FREQ_MINUTES = 30
TARGET_HORIZON_HOURS = 3
VALIDATION_START = pd.Timestamp("2026-04-01 00:00:00", tz=KYIV_TZ)
VALIDATION_END = pd.Timestamp("2026-04-30 23:30:00", tz=KYIV_TZ)
TEST_START = pd.Timestamp("2026-05-01 00:00:00", tz=KYIV_TZ)
PILOT_OBLAST = "Ternopilska oblast"
REDUCED_HISTORY_START = pd.Timestamp("2024-01-01 00:00:00", tz=KYIV_TZ)
REDUCED_TARGET_RAION = f"{PILOT_OBLAST}::Ternopilskyi raion"
REDUCED_EXTRA_NEIGHBOR_RAIONS = [
    "Chernivetska oblast::Chernivetskyi raion",
    "Chernivetska oblast::Dnistrovskyi raion",
    "Chernivetska oblast::Vyzhnytskyi raion",
    "Khmelnytska oblast::Kamianets-Podilskyi raion",
    "Khmelnytska oblast::Khmelnytskyi raion",
    "Khmelnytska oblast::Shepetivskyi raion",
]


@dataclass
class RegionSeries:
    time_since_last_start_hours: np.ndarray
    time_since_last_end_hours: np.ndarray
    active_now: np.ndarray
    alerts_started_last_3h: np.ndarray
    alerts_started_last_24h: np.ndarray


@dataclass
class TargetLocalSeries:
    target: np.ndarray
    sample_weight: np.ndarray
    time_since_last_start_hours: np.ndarray
    time_since_last_end_hours: np.ndarray
    local_alert_active_now: np.ndarray
    alerts_started_last_1h: np.ndarray
    alerts_started_last_6h: np.ndarray
    alerts_started_last_24h: np.ndarray
    minutes_under_alert_last_6h: np.ndarray
    minutes_under_alert_last_24h: np.ndarray
    fraction_of_time_under_alert_past_30d: np.ndarray
    mean_alert_duration_past_30d: np.ndarray
    median_alert_duration_past_30d: np.ndarray


@dataclass
class PilotArtifacts:
    mapping_df: pd.DataFrame
    combined_events: pd.DataFrame
    pilot_metrics: pd.DataFrame
    runtime_df: pd.DataFrame
    comparison_df: pd.DataFrame
    parameter_df: pd.DataFrame


def build_raion_mapping(raw_df: pd.DataFrame) -> pd.DataFrame:
    mapping = (
        raw_df.loc[(raw_df["level"] == "raion") & raw_df["oblast"].notna() & raw_df["raion"].notna(), ["oblast", "raion"]]
        .drop_duplicates()
        .sort_values(["oblast", "raion"])
        .reset_index(drop=True)
    )
    return mapping


def load_raion_history(csv_path: Path, history_start: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_df = pd.read_csv(csv_path)
    raw_df["started_at"] = pd.to_datetime(raw_df["started_at"], utc=True)
    raw_df["finished_at"] = pd.to_datetime(raw_df["finished_at"], utc=True)
    raw_df["started_at_kyiv"] = raw_df["started_at"].dt.tz_convert(KYIV_TZ)
    raw_df["finished_at_kyiv"] = raw_df["finished_at"].dt.tz_convert(KYIV_TZ)
    if history_start is not None:
        raw_df = raw_df.loc[raw_df["started_at_kyiv"] >= history_start].copy()

    mapping_df = build_raion_mapping(raw_df)

    observed = (
        raw_df.loc[(raw_df["level"] == "raion") & raw_df["oblast"].notna() & raw_df["raion"].notna()].copy()
    )
    observed = observed.drop_duplicates(subset=["oblast", "raion", "started_at", "finished_at"]).copy()
    observed["region_id"] = observed["oblast"] + "::" + observed["raion"]
    observed["is_synthetic_backfill"] = 0
    observed["source_level_original"] = "raion"
    observed["event_sample_weight"] = 1.0

    oblast_rows = raw_df.loc[(raw_df["level"] == "oblast") & raw_df["oblast"].notna()].copy()
    synthetic = oblast_rows.merge(mapping_df, on="oblast", how="inner", suffixes=("", "_mapped"))
    if not synthetic.empty:
        synthetic["raion"] = synthetic["raion_mapped"]
        synthetic["level"] = "raion"
        synthetic["region_id"] = synthetic["oblast"] + "::" + synthetic["raion"]
        synthetic["is_synthetic_backfill"] = 1
        synthetic["source_level_original"] = "oblast"
        synthetic["event_sample_weight"] = SYNTHETIC_WEIGHT
        synthetic = synthetic[
            [
                "oblast",
                "raion",
                "started_at",
                "finished_at",
                "started_at_kyiv",
                "finished_at_kyiv",
                "level",
                "region_id",
                "is_synthetic_backfill",
                "source_level_original",
                "event_sample_weight",
            ]
        ].copy()
    else:
        synthetic = pd.DataFrame(columns=observed.columns)

    combined = pd.concat(
        [
            observed[
                [
                    "oblast",
                    "raion",
                    "started_at",
                    "finished_at",
                    "started_at_kyiv",
                    "finished_at_kyiv",
                    "level",
                    "region_id",
                    "is_synthetic_backfill",
                    "source_level_original",
                    "event_sample_weight",
                ]
            ],
            synthetic,
        ],
        ignore_index=True,
    )
    combined["duration_minutes"] = (
        (combined["finished_at_kyiv"] - combined["started_at_kyiv"]).dt.total_seconds() / 60.0
    )
    combined = combined.sort_values(["region_id", "started_at_kyiv", "finished_at_kyiv", "is_synthetic_backfill"]).reset_index(drop=True)
    return mapping_df, combined


def build_region_series(events: pd.DataFrame, full_times: pd.DatetimeIndex, bins_per_hour: int) -> tuple[RegionSeries, pd.Series, pd.Series]:
    starts = events["started_at_kyiv"].sort_values().to_numpy(dtype="datetime64[ns]")
    ends = events["finished_at_kyiv"].sort_values().to_numpy(dtype="datetime64[ns]")
    start_counts = (
        events.assign(start_bucket=floor_series_to_bucket(events["started_at_kyiv"], FREQ_MINUTES))
        .groupby("start_bucket")
        .size()
        .reindex(full_times, fill_value=0)
        .astype(int)
    )
    active_now = active_counts_at_times(full_times, starts, ends).to_numpy(dtype=np.float32)
    series = RegionSeries(
        time_since_last_start_hours=recency_hours(full_times, starts).astype(np.float32),
        time_since_last_end_hours=recency_hours(full_times, ends).astype(np.float32),
        active_now=(active_now > 0).astype(np.float32),
        alerts_started_last_3h=rolling_sum_from_hourly_counts(start_counts, 3 * bins_per_hour).to_numpy(dtype=np.float32),
        alerts_started_last_24h=rolling_sum_from_hourly_counts(start_counts, 24 * bins_per_hour).to_numpy(dtype=np.float32),
    )
    minutes = compute_timebin_alert_minutes(full_times, events, FREQ_MINUTES)
    return series, start_counts, minutes


def build_light_region_series(events: pd.DataFrame, full_times: pd.DatetimeIndex, bins_per_hour: int) -> RegionSeries:
    """Build only the signals needed for cross-region context, avoiding minute-overlap work."""
    starts = events["started_at_kyiv"].sort_values().to_numpy(dtype="datetime64[ns]")
    ends = events["finished_at_kyiv"].sort_values().to_numpy(dtype="datetime64[ns]")
    start_counts = (
        events.assign(start_bucket=floor_series_to_bucket(events["started_at_kyiv"], FREQ_MINUTES))
        .groupby("start_bucket")
        .size()
        .reindex(full_times, fill_value=0)
        .astype(int)
    )
    active_now = active_counts_at_times(full_times, starts, ends).to_numpy(dtype=np.float32)
    return RegionSeries(
        time_since_last_start_hours=recency_hours(full_times, starts).astype(np.float32),
        time_since_last_end_hours=recency_hours(full_times, ends).astype(np.float32),
        active_now=(active_now > 0).astype(np.float32),
        alerts_started_last_3h=rolling_sum_from_hourly_counts(start_counts, 3 * bins_per_hour).to_numpy(dtype=np.float32),
        alerts_started_last_24h=rolling_sum_from_hourly_counts(start_counts, 24 * bins_per_hour).to_numpy(dtype=np.float32),
    )


def build_target_local_series(
    events: pd.DataFrame,
    full_times: pd.DatetimeIndex,
    bins_per_hour: int,
) -> TargetLocalSeries:
    _, start_counts, minutes = build_region_series(events, full_times, bins_per_hour)
    future_counts = start_counts.shift(-1, fill_value=0)
    future_window = future_counts.iloc[::-1].rolling(TARGET_HORIZON_HOURS * bins_per_hour, min_periods=1).sum().iloc[::-1]
    target = future_window.gt(0).astype(np.int8).to_numpy()

    observed_only = events.loc[events["is_synthetic_backfill"] == 0]
    first_observed = observed_only["started_at_kyiv"].min() if not observed_only.empty else full_times.max()
    sample_weight = np.where(full_times < first_observed, SYNTHETIC_WEIGHT, 1.0).astype(np.float32)

    durations_sum, durations_count, durations_median = duration_windows_general(events, full_times, 30 * 24)
    return TargetLocalSeries(
        target=target,
        sample_weight=sample_weight,
        time_since_last_start_hours=recency_hours(full_times, events["started_at_kyiv"].sort_values().to_numpy(dtype="datetime64[ns]")).astype(np.float32),
        time_since_last_end_hours=recency_hours(full_times, events["finished_at_kyiv"].sort_values().to_numpy(dtype="datetime64[ns]")).astype(np.float32),
        local_alert_active_now=(minutes.to_numpy(dtype=np.float32) > 0).astype(np.float32),
        alerts_started_last_1h=rolling_sum_from_hourly_counts(start_counts, 1 * bins_per_hour).to_numpy(dtype=np.float32),
        alerts_started_last_6h=rolling_sum_from_hourly_counts(start_counts, 6 * bins_per_hour).to_numpy(dtype=np.float32),
        alerts_started_last_24h=rolling_sum_from_hourly_counts(start_counts, 24 * bins_per_hour).to_numpy(dtype=np.float32),
        minutes_under_alert_last_6h=minutes.shift(1, fill_value=0).rolling(6 * bins_per_hour, min_periods=1).sum().to_numpy(dtype=np.float32),
        minutes_under_alert_last_24h=minutes.shift(1, fill_value=0).rolling(24 * bins_per_hour, min_periods=1).sum().to_numpy(dtype=np.float32),
        fraction_of_time_under_alert_past_30d=(
            minutes.shift(1, fill_value=0).rolling(30 * 24 * bins_per_hour, min_periods=1).sum().to_numpy(dtype=np.float32)
            / (30 * 24 * 60.0)
        ),
        mean_alert_duration_past_30d=np.divide(
            durations_sum,
            durations_count,
            out=np.zeros(len(full_times), dtype=np.float32),
            where=durations_count > 0,
        ).astype(np.float32),
        median_alert_duration_past_30d=durations_median.astype(np.float32),
    )


def duration_windows_general(events: pd.DataFrame, full_times: pd.DatetimeIndex, window_hours: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    starts = floor_series_to_bucket(events["started_at_kyiv"], FREQ_MINUTES).dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    durations = events["duration_minutes"].to_numpy(dtype=np.float32)
    queries = full_times.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
    sums = np.zeros(len(queries), dtype=np.float32)
    counts = np.zeros(len(queries), dtype=np.float32)
    medians = np.zeros(len(queries), dtype=np.float32)
    left = 0
    right = 0
    for i, query in enumerate(queries):
        window_start = query - np.timedelta64(window_hours, "h")
        while left < len(starts) and starts[left] <= window_start:
            left += 1
        while right < len(starts) and starts[right] < query:
            right += 1
        window = durations[left:right]
        if window.size:
            sums[i] = float(window.sum())
            counts[i] = float(window.size)
            medians[i] = float(np.median(window))
    return sums, counts, medians


def build_pilot_feature_matrix(
    target_region: str,
    full_times: pd.DatetimeIndex,
    country_series: dict[str, RegionSeries],
    target_local: TargetLocalSeries,
) -> pd.DataFrame:
    frame = pd.DataFrame({"timestamp": full_times})
    frame["target_region"] = target_region
    frame["target"] = target_local.target
    frame["sample_weight"] = target_local.sample_weight
    frame["local_alert_active_now"] = target_local.local_alert_active_now
    frame["alerts_started_last_1h"] = target_local.alerts_started_last_1h
    frame["alerts_started_last_6h"] = target_local.alerts_started_last_6h
    frame["alerts_started_last_24h"] = target_local.alerts_started_last_24h
    frame["minutes_under_alert_last_6h"] = target_local.minutes_under_alert_last_6h
    frame["minutes_under_alert_last_24h"] = target_local.minutes_under_alert_last_24h
    frame["fraction_of_time_under_alert_past_30d"] = target_local.fraction_of_time_under_alert_past_30d
    frame["mean_alert_duration_past_30d"] = target_local.mean_alert_duration_past_30d
    frame["median_alert_duration_past_30d"] = target_local.median_alert_duration_past_30d

    for region_id, series in country_series.items():
        safe = sanitize_region_name(region_id)
        frame[f"{safe}__time_since_last_start_hours"] = series.time_since_last_start_hours
        frame[f"{safe}__time_since_last_end_hours"] = series.time_since_last_end_hours
        frame[f"{safe}__active_now"] = series.active_now
        frame[f"{safe}__alerts_started_last_3h"] = series.alerts_started_last_3h

    timestamps = frame["timestamp"]
    frame["hour_of_day"] = timestamps.dt.hour.astype(int)
    frame["day_of_week"] = timestamps.dt.dayofweek.astype(int)
    frame["month"] = timestamps.dt.month.astype(int)
    frame["is_weekend"] = timestamps.dt.dayofweek.isin([5, 6]).astype(int)
    frame["day_of_year_sin"] = np.sin(2 * np.pi * timestamps.dt.dayofyear / 365.25)
    frame["day_of_year_cos"] = np.cos(2 * np.pi * timestamps.dt.dayofyear / 365.25)

    import holidays

    ua_holidays = holidays.country_holidays("UA")
    frame["is_public_holiday"] = timestamps.dt.date.map(lambda d: int(d in ua_holidays)).astype(int)
    return frame


def sanitize_region_name(region_id: str) -> str:
    return (
        region_id.replace("::", "__")
        .replace(" ", "_")
        .replace("-", "_")
        .replace("'", "")
        .replace(".", "")
    )


def split_train_validation_test(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train_df = frame.loc[frame["timestamp"] < VALIDATION_START].copy()
    validation_df = frame.loc[(frame["timestamp"] >= VALIDATION_START) & (frame["timestamp"] <= VALIDATION_END)].copy()
    test_df = frame.loc[frame["timestamp"] >= TEST_START].copy()
    return train_df, validation_df, test_df


def select_best_threshold(y_true: np.ndarray, probabilities: np.ndarray) -> float:
    candidates = np.linspace(0.05, 0.95, 37)
    best_threshold = 0.5
    best_score = -1.0
    for threshold in candidates:
        preds = (probabilities >= threshold).astype(int)
        score = f1_score(y_true, preds, zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def fit_target_model(target_region: str, frame: pd.DataFrame) -> tuple[dict[str, float | str], float]:
    start = perf_counter()
    train_df, validation_df, test_df = split_train_validation_test(frame)
    feature_columns = [col for col in frame.columns if col not in {"timestamp", "target_region", "target", "sample_weight"}]
    categorical = ["hour_of_day", "day_of_week", "month", "is_weekend", "is_public_holiday"]
    numeric = [col for col in feature_columns if col not in categorical]
    pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                ColumnTransformer(
                    transformers=[
                        ("num", SimpleImputer(strategy="median"), numeric),
                        (
                            "cat",
                            Pipeline(
                                steps=[
                                    ("imputer", SimpleImputer(strategy="most_frequent")),
                                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                                ]
                            ),
                            categorical,
                        ),
                    ]
                ),
            ),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_depth=6,
                    max_iter=250,
                    min_samples_leaf=40,
                    l2_regularization=0.1,
                    random_state=42,
                ),
            ),
        ]
    )
    pipeline.fit(
        train_df[feature_columns],
        train_df["target"],
        classifier__sample_weight=train_df["sample_weight"],
    )
    validation_probs = pipeline.predict_proba(validation_df[feature_columns])[:, 1]
    threshold = select_best_threshold(validation_df["target"].to_numpy(), validation_probs)

    full_train = pd.concat([train_df, validation_df], ignore_index=True)
    final_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                ColumnTransformer(
                    transformers=[
                        ("num", SimpleImputer(strategy="median"), numeric),
                        (
                            "cat",
                            Pipeline(
                                steps=[
                                    ("imputer", SimpleImputer(strategy="most_frequent")),
                                    ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                                ]
                            ),
                            categorical,
                        ),
                    ]
                ),
            ),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    learning_rate=0.05,
                    max_depth=6,
                    max_iter=250,
                    min_samples_leaf=40,
                    l2_regularization=0.1,
                    random_state=42,
                ),
            ),
        ]
    )
    final_pipeline.fit(
        full_train[feature_columns],
        full_train["target"],
        classifier__sample_weight=full_train["sample_weight"],
    )
    test_probs = final_pipeline.predict_proba(test_df[feature_columns])[:, 1]
    test_preds = (test_probs >= threshold).astype(int)
    elapsed = perf_counter() - start
    metrics = {
        "target_region": target_region,
        "train_rows": float(len(full_train)),
        "test_rows": float(len(test_df)),
        "feature_count": float(len(feature_columns)),
        "threshold": float(threshold),
        "positive_rate_train": float(full_train["target"].mean()),
        "positive_rate_test": float(test_df["target"].mean()),
        "roc_auc": float(roc_auc_score(test_df["target"], test_probs)),
        "pr_auc": float(average_precision_score(test_df["target"], test_probs)),
        "precision_at_threshold": float(precision_score(test_df["target"], test_preds, zero_division=0)),
        "recall_at_threshold": float(recall_score(test_df["target"], test_preds, zero_division=0)),
        "f1_at_threshold": float(f1_score(test_df["target"], test_preds, zero_division=0)),
    }
    return metrics, elapsed


def run_ternopil_raion_pilot(csv_path: Path) -> PilotArtifacts:
    mapping_df, combined_events = load_raion_history(csv_path)
    mapping_df.to_csv(csv_path.parent / "oblast_to_raions.csv", index=False)

    all_regions = sorted(combined_events["region_id"].unique())
    pilot_targets = sorted(
        mapping_df.loc[mapping_df["oblast"] == PILOT_OBLAST]
        .assign(region_id=lambda d: d["oblast"] + "::" + d["raion"])["region_id"]
        .tolist()
    )

    start_bucket = floor_timestamp_to_bucket(combined_events["started_at_kyiv"].min(), FREQ_MINUTES)
    end_bucket = floor_timestamp_to_bucket(combined_events["started_at_kyiv"].max(), FREQ_MINUTES)
    full_times = pd.date_range(start_bucket, end_bucket, freq=f"{FREQ_MINUTES}min", tz=KYIV_TZ)
    bins_per_hour = 2

    country_series: dict[str, RegionSeries] = {}
    for region_id in all_regions:
        region_events = combined_events.loc[combined_events["region_id"] == region_id].copy()
        country_series[region_id], _, _ = build_region_series(region_events, full_times, bins_per_hour)

    metric_rows = []
    runtime_rows = []
    total_start = perf_counter()
    for region_id in pilot_targets:
        region_events = combined_events.loc[combined_events["region_id"] == region_id].copy()
        local_series = build_target_local_series(region_events, full_times, bins_per_hour)
        frame = build_pilot_feature_matrix(region_id, full_times, country_series, local_series)
        metrics, elapsed = fit_target_model(region_id, frame)
        metric_rows.append(metrics)
        runtime_rows.append({"target_region": region_id, "runtime_seconds": elapsed})

    total_elapsed = perf_counter() - total_start
    runtime_df = pd.DataFrame(runtime_rows)
    runtime_df.loc[len(runtime_df)] = {
        "target_region": "TOTAL_PILOT",
        "runtime_seconds": total_elapsed,
    }
    metrics_df = pd.DataFrame(metric_rows).sort_values("pr_auc", ascending=False).reset_index(drop=True)

    total_raions = len(all_regions)
    comparison_df = load_reference_comparison(csv_path.parent.parent)
    comparison_df["pilot_total_runtime_seconds"] = total_elapsed
    comparison_df["estimated_full_country_runtime_seconds"] = total_elapsed * total_raions / len(pilot_targets)
    comparison_df["pilot_raion_count"] = len(pilot_targets)
    comparison_df["country_raion_count"] = total_raions

    parameter_df = build_parameter_table(all_regions)
    return PilotArtifacts(
        mapping_df=mapping_df,
        combined_events=combined_events,
        pilot_metrics=metrics_df,
        runtime_df=runtime_df,
        comparison_df=comparison_df,
        parameter_df=parameter_df,
    )


def load_reference_comparison(project_root: Path) -> pd.DataFrame:
    ref_path = project_root / "outputs" / "experiments" / "version6_experiment_summary.csv"
    if ref_path.exists():
        ref = pd.read_csv(ref_path)
        ref_row = ref.loc[ref["name"] == "30min_plus_seasonality"].copy()
        if not ref_row.empty:
            ref_row = ref_row.rename(
                columns={
                    "name": "reference_name",
                    "test_roc_auc": "reference_test_roc_auc",
                    "test_pr_auc": "reference_test_pr_auc",
                    "test_precision": "reference_test_precision",
                    "test_recall": "reference_test_recall",
                    "test_f1": "reference_test_f1",
                }
            )
            return ref_row[
                [
                    "reference_name",
                    "reference_test_roc_auc",
                    "reference_test_pr_auc",
                    "reference_test_precision",
                    "reference_test_recall",
                    "reference_test_f1",
                ]
            ].reset_index(drop=True)
    return pd.DataFrame(
        [
            {
                "reference_name": "unknown",
                "reference_test_roc_auc": np.nan,
                "reference_test_pr_auc": np.nan,
                "reference_test_precision": np.nan,
                "reference_test_recall": np.nan,
                "reference_test_f1": np.nan,
            }
        ]
    )


def build_parameter_table(all_regions: list[str]) -> pd.DataFrame:
    rows = [
        {"parameter_group": "Target", "parameter": "snapshot_frequency_minutes", "value": str(FREQ_MINUTES)},
        {"parameter_group": "Target", "parameter": "forecast_horizon_hours", "value": str(TARGET_HORIZON_HOURS)},
        {"parameter_group": "Weights", "parameter": "synthetic_backfill_weight", "value": str(SYNTHETIC_WEIGHT)},
        {"parameter_group": "Pilot", "parameter": "pilot_oblast", "value": PILOT_OBLAST},
        {"parameter_group": "Pilot", "parameter": "countrywide_raion_feature_count", "value": str(len(all_regions))},
        {"parameter_group": "Cross-region features", "parameter": "per_region_template", "value": "time_since_last_start_hours, time_since_last_end_hours, active_now, alerts_started_last_3h"},
        {"parameter_group": "Local target features", "parameter": "local_template", "value": "local_alert_active_now, alerts_started_last_1h, alerts_started_last_6h, alerts_started_last_24h, minutes_under_alert_last_6h, minutes_under_alert_last_24h, fraction_of_time_under_alert_past_30d, mean_alert_duration_past_30d, median_alert_duration_past_30d"},
        {"parameter_group": "Calendar", "parameter": "calendar_features", "value": "hour_of_day, day_of_week, month, is_weekend, is_public_holiday, day_of_year_sin, day_of_year_cos"},
        {"parameter_group": "Validation", "parameter": "validation_start", "value": str(VALIDATION_START)},
        {"parameter_group": "Validation", "parameter": "validation_end", "value": str(VALIDATION_END)},
        {"parameter_group": "Validation", "parameter": "test_start", "value": str(TEST_START)},
        {"parameter_group": "Model", "parameter": "model_family", "value": "HistGradientBoostingClassifier"},
        {"parameter_group": "Model", "parameter": "model_params", "value": "learning_rate=0.05, max_depth=6, max_iter=250, min_samples_leaf=40, l2_regularization=0.1, random_state=42"},
    ]
    return pd.DataFrame(rows)


def filter_combined_history_start(combined_events: pd.DataFrame, history_start: pd.Timestamp) -> pd.DataFrame:
    return combined_events.loc[combined_events["started_at_kyiv"] >= history_start].copy().reset_index(drop=True)


def build_history_summary(mapping_df: pd.DataFrame, combined_events: pd.DataFrame, history_start: pd.Timestamp) -> pd.DataFrame:
    observed = combined_events.loc[combined_events["is_synthetic_backfill"] == 0]
    synthetic = combined_events.loc[combined_events["is_synthetic_backfill"] == 1]
    return pd.DataFrame(
        [
            {"metric": "history_start", "value": str(history_start)},
            {"metric": "pilot_oblast", "value": PILOT_OBLAST},
            {"metric": "pilot_target_region", "value": REDUCED_TARGET_RAION},
            {"metric": "mapped_raion_count", "value": str(mapping_df["raion"].nunique())},
            {"metric": "combined_event_rows", "value": str(len(combined_events))},
            {"metric": "observed_raion_rows", "value": str(len(observed))},
            {"metric": "synthetic_backfill_rows", "value": str(len(synthetic))},
            {"metric": "synthetic_weight", "value": str(SYNTHETIC_WEIGHT)},
            {"metric": "combined_unique_regions", "value": str(combined_events["region_id"].nunique())},
        ]
    )


def build_reduced_pilot_feature_matrix(
    target_region: str,
    full_times: pd.DatetimeIndex,
    region_series: dict[str, RegionSeries],
    target_local: TargetLocalSeries,
    target_oblast: str,
    explicit_same_oblast_regions: list[str],
    explicit_neighbor_regions: list[str],
    neighboring_oblasts: list[str],
    region_to_oblast: dict[str, str],
) -> pd.DataFrame:
    frame = pd.DataFrame({"timestamp": full_times})
    frame["target_region"] = target_region
    frame["target"] = target_local.target
    frame["sample_weight"] = target_local.sample_weight

    frame["time_since_last_start_hours"] = target_local.time_since_last_start_hours
    frame["time_since_last_end_hours"] = target_local.time_since_last_end_hours
    frame["local_alert_active_now"] = target_local.local_alert_active_now
    frame["alerts_started_last_1h"] = target_local.alerts_started_last_1h
    frame["alerts_started_last_6h"] = target_local.alerts_started_last_6h
    frame["alerts_started_last_24h"] = target_local.alerts_started_last_24h
    frame["minutes_under_alert_last_6h"] = target_local.minutes_under_alert_last_6h
    frame["minutes_under_alert_last_24h"] = target_local.minutes_under_alert_last_24h
    frame["fraction_of_time_under_alert_past_30d"] = target_local.fraction_of_time_under_alert_past_30d
    frame["mean_alert_duration_past_30d"] = target_local.mean_alert_duration_past_30d
    frame["median_alert_duration_past_30d"] = target_local.median_alert_duration_past_30d

    for region_id in explicit_same_oblast_regions:
        series = region_series[region_id]
        safe = sanitize_region_name(region_id)
        frame[f"{safe}__time_since_last_start_hours"] = series.time_since_last_start_hours
        frame[f"{safe}__active_now"] = series.active_now
        frame[f"{safe}__alerts_started_last_3h"] = series.alerts_started_last_3h

    for region_id in explicit_neighbor_regions:
        series = region_series[region_id]
        safe = sanitize_region_name(region_id)
        frame[f"{safe}__time_since_last_start_hours"] = series.time_since_last_start_hours
        frame[f"{safe}__active_now"] = series.active_now
        frame[f"{safe}__alerts_started_last_3h"] = series.alerts_started_last_3h

    region_ids = list(region_series.keys())
    for oblast in neighboring_oblasts:
        oblast_regions = [region_id for region_id in region_ids if region_to_oblast[region_id] == oblast]
        if not oblast_regions:
            continue
        active_stack = np.stack([region_series[region_id].active_now for region_id in oblast_regions], axis=1)
        starts_3h_stack = np.stack([region_series[region_id].alerts_started_last_3h for region_id in oblast_regions], axis=1)
        start_recency_stack = np.stack(
            [region_series[region_id].time_since_last_start_hours for region_id in oblast_regions],
            axis=1,
        )
        safe = sanitize_region_name(oblast)
        frame[f"{safe}__pct_active_now"] = active_stack.mean(axis=1).astype(np.float32)
        frame[f"{safe}__pct_started_last_3h"] = (starts_3h_stack > 0).mean(axis=1).astype(np.float32)
        frame[f"{safe}__min_time_since_last_start_hours"] = np.min(start_recency_stack, axis=1).astype(np.float32)

    allowed_oblasts = {target_oblast, *neighboring_oblasts}
    far_regions = [region_id for region_id in region_ids if region_to_oblast[region_id] not in allowed_oblasts]
    if far_regions:
        far_active_stack = np.stack([region_series[region_id].active_now for region_id in far_regions], axis=1)
        far_active_30m_ago_stack = np.vstack(
            [np.concatenate(([0.0], region_series[region_id].active_now[:-1])) for region_id in far_regions]
        ).T
        far_starts_3h_stack = np.stack([region_series[region_id].alerts_started_last_3h for region_id in far_regions], axis=1)
        far_starts_24h_stack = np.stack([region_series[region_id].alerts_started_last_24h for region_id in far_regions], axis=1)
        frame["far_ukraine_pct_active_now"] = far_active_stack.mean(axis=1).astype(np.float32)
        frame["far_ukraine_pct_active_30m_ago"] = far_active_30m_ago_stack.mean(axis=1).astype(np.float32)
        frame["far_ukraine_pct_started_last_3h"] = (far_starts_3h_stack > 0).mean(axis=1).astype(np.float32)
        frame["far_ukraine_pct_started_last_24h"] = (far_starts_24h_stack > 0).mean(axis=1).astype(np.float32)
    else:
        for column in [
            "far_ukraine_pct_active_now",
            "far_ukraine_pct_active_30m_ago",
            "far_ukraine_pct_started_last_3h",
            "far_ukraine_pct_started_last_24h",
        ]:
            frame[column] = 0.0

    timestamps = frame["timestamp"]
    frame["hour_of_day"] = timestamps.dt.hour.astype(int)
    frame["day_of_week"] = timestamps.dt.dayofweek.astype(int)
    frame["month"] = timestamps.dt.month.astype(int)
    frame["is_weekend"] = timestamps.dt.dayofweek.isin([5, 6]).astype(int)
    frame["day_of_year_sin"] = np.sin(2 * np.pi * timestamps.dt.dayofyear / 365.25)
    frame["day_of_year_cos"] = np.cos(2 * np.pi * timestamps.dt.dayofyear / 365.25)

    import holidays

    ua_holidays = holidays.country_holidays("UA")
    frame["is_public_holiday"] = timestamps.dt.date.map(lambda d: int(d in ua_holidays)).astype(int)
    return frame


def build_reduced_parameter_table(
    target_region: str,
    explicit_same_oblast_regions: list[str],
    explicit_neighbor_regions: list[str],
    neighboring_oblasts: list[str],
    far_region_count: int,
) -> pd.DataFrame:
    rows = [
        {"parameter_group": "Target", "parameter": "snapshot_frequency_minutes", "value": str(FREQ_MINUTES)},
        {"parameter_group": "Target", "parameter": "forecast_horizon_hours", "value": str(TARGET_HORIZON_HOURS)},
        {"parameter_group": "Target", "parameter": "history_start", "value": str(REDUCED_HISTORY_START)},
        {"parameter_group": "Target", "parameter": "target_region", "value": target_region},
        {"parameter_group": "Weights", "parameter": "synthetic_backfill_weight", "value": str(SYNTHETIC_WEIGHT)},
        {"parameter_group": "Feature scope", "parameter": "same_oblast_explicit_raions", "value": ", ".join(explicit_same_oblast_regions)},
        {"parameter_group": "Feature scope", "parameter": "explicit_neighbor_raions", "value": ", ".join(explicit_neighbor_regions)},
        {"parameter_group": "Feature scope", "parameter": "neighboring_oblast_aggregates", "value": ", ".join(neighboring_oblasts)},
        {"parameter_group": "Feature scope", "parameter": "far_ukraine_region_count", "value": str(far_region_count)},
        {"parameter_group": "Feature count", "parameter": "local_target_features", "value": "11"},
        {"parameter_group": "Feature count", "parameter": "explicit_same_oblast_features", "value": str(len(explicit_same_oblast_regions) * 3)},
        {"parameter_group": "Feature count", "parameter": "explicit_neighbor_raion_features", "value": str(len(explicit_neighbor_regions) * 3)},
        {"parameter_group": "Feature count", "parameter": "neighboring_oblast_aggregate_features", "value": str(len(neighboring_oblasts) * 3)},
        {"parameter_group": "Feature count", "parameter": "far_ukraine_aggregate_features", "value": "4"},
        {"parameter_group": "Feature count", "parameter": "calendar_seasonality_features", "value": "7"},
        {"parameter_group": "Feature count", "parameter": "conceptual_total_features", "value": str(11 + len(explicit_same_oblast_regions) * 3 + len(explicit_neighbor_regions) * 3 + len(neighboring_oblasts) * 3 + 4 + 7)},
        {"parameter_group": "Cross-region features", "parameter": "same_oblast_template", "value": "time_since_last_start_hours, active_now, alerts_started_last_3h"},
        {"parameter_group": "Cross-region features", "parameter": "explicit_neighbor_template", "value": "time_since_last_start_hours, active_now, alerts_started_last_3h"},
        {"parameter_group": "Cross-region features", "parameter": "neighboring_oblast_template", "value": "pct_active_now, pct_started_last_3h, min_time_since_last_start_hours"},
        {"parameter_group": "Cross-region features", "parameter": "far_ukraine_template", "value": "pct_active_now, pct_active_30m_ago, pct_started_last_3h, pct_started_last_24h"},
        {"parameter_group": "Validation", "parameter": "validation_start", "value": str(VALIDATION_START)},
        {"parameter_group": "Validation", "parameter": "validation_end", "value": str(VALIDATION_END)},
        {"parameter_group": "Validation", "parameter": "test_start", "value": str(TEST_START)},
        {"parameter_group": "Model", "parameter": "model_family", "value": "HistGradientBoostingClassifier"},
        {"parameter_group": "Model", "parameter": "model_params", "value": "learning_rate=0.05, max_depth=6, max_iter=250, min_samples_leaf=40, l2_regularization=0.1, random_state=42"},
    ]
    return pd.DataFrame(rows)


def run_reduced_ternopil_raion_benchmark(
    csv_path: Path,
    history_start: pd.Timestamp = REDUCED_HISTORY_START,
    target_region: str = REDUCED_TARGET_RAION,
) -> PilotArtifacts:
    stage_rows: list[dict[str, float | str]] = []

    stage_start = perf_counter()
    mapping_df, combined_events = load_raion_history(csv_path, history_start=history_start)
    stage_rows.append({"stage": "load_and_backfill", "runtime_seconds": perf_counter() - stage_start})

    target_oblast = target_region.split("::", 1)[0]
    neighboring_oblasts = sorted(DIRECT_NEIGHBORS[target_oblast])
    allowed_oblasts = {target_oblast, *neighboring_oblasts}
    target_raions = sorted(
        mapping_df.loc[mapping_df["oblast"] == target_oblast]
        .assign(region_id=lambda d: d["oblast"] + "::" + d["raion"])["region_id"]
        .tolist()
    )
    explicit_same_oblast_regions = [region_id for region_id in target_raions if region_id != target_region]
    explicit_neighbor_regions = [region_id for region_id in REDUCED_EXTRA_NEIGHBOR_RAIONS if region_id in set(combined_events["region_id"].unique())]

    start_bucket = floor_timestamp_to_bucket(combined_events["started_at_kyiv"].min(), FREQ_MINUTES)
    end_bucket = floor_timestamp_to_bucket(combined_events["started_at_kyiv"].max(), FREQ_MINUTES)
    full_times = pd.date_range(start_bucket, end_bucket, freq=f"{FREQ_MINUTES}min", tz=KYIV_TZ)
    bins_per_hour = 2

    stage_start = perf_counter()
    region_to_oblast = (
        combined_events[["region_id", "oblast"]]
        .drop_duplicates()
        .set_index("region_id")["oblast"]
        .to_dict()
    )
    grouped_events = {
        region_id: group.copy()
        for region_id, group in combined_events.groupby("region_id", sort=False)
    }
    needed_regions = sorted(grouped_events.keys())
    explicit_regions = {target_region, *explicit_same_oblast_regions, *explicit_neighbor_regions}
    near_regions = sorted(
        region_id for region_id in needed_regions if region_to_oblast[region_id] in allowed_oblasts and region_id not in explicit_regions
    )
    far_regions = sorted(region_id for region_id in needed_regions if region_to_oblast[region_id] not in allowed_oblasts)
    region_series: dict[str, RegionSeries] = {}
    # The target raion needs the heavy path because we derive minute-based local features from it.
    region_series[target_region], _, _ = build_region_series(grouped_events[target_region], full_times, bins_per_hour)
    # Same-oblast companion raions and neighboring/far context use the lighter path.
    for region_id in [*explicit_same_oblast_regions, *explicit_neighbor_regions, *near_regions, *far_regions]:
        region_series[region_id] = build_light_region_series(grouped_events[region_id], full_times, bins_per_hour)
    stage_rows.append({"stage": "regional_series_construction", "runtime_seconds": perf_counter() - stage_start})

    stage_start = perf_counter()
    target_events = grouped_events[target_region]
    target_local = build_target_local_series(target_events, full_times, bins_per_hour)
    frame = build_reduced_pilot_feature_matrix(
        target_region=target_region,
        full_times=full_times,
        region_series=region_series,
        target_local=target_local,
        target_oblast=target_oblast,
        explicit_same_oblast_regions=explicit_same_oblast_regions,
        explicit_neighbor_regions=explicit_neighbor_regions,
        neighboring_oblasts=neighboring_oblasts,
        region_to_oblast=region_to_oblast,
    )
    stage_rows.append({"stage": "feature_matrix_construction", "runtime_seconds": perf_counter() - stage_start})

    stage_start = perf_counter()
    metrics, fit_elapsed = fit_target_model(target_region, frame)
    stage_rows.append({"stage": "model_fit_and_threshold_tuning", "runtime_seconds": fit_elapsed})
    stage_rows.append({"stage": "metrics_packaging", "runtime_seconds": max(perf_counter() - stage_start - fit_elapsed, 0.0)})

    runtime_df = pd.DataFrame(stage_rows)
    runtime_df.loc[len(runtime_df)] = {
        "stage": "total_benchmark",
        "runtime_seconds": runtime_df["runtime_seconds"].sum(),
    }
    metrics_df = pd.DataFrame([metrics])

    comparison_df = load_reference_comparison(csv_path.parent.parent)
    comparison_df["pilot_total_runtime_seconds"] = runtime_df.loc[runtime_df["stage"] == "total_benchmark", "runtime_seconds"].iloc[0]
    comparison_df["estimated_three_raion_runtime_seconds"] = comparison_df["pilot_total_runtime_seconds"] * 3
    comparison_df["benchmark_target_count"] = 1
    comparison_df["explicit_same_oblast_raion_count"] = len(explicit_same_oblast_regions)
    comparison_df["explicit_neighbor_raion_count"] = len(explicit_neighbor_regions)
    comparison_df["neighboring_oblast_count"] = len(neighboring_oblasts)
    comparison_df["far_region_count"] = len(far_regions)
    comparison_df["light_region_count"] = len(explicit_same_oblast_regions) + len(explicit_neighbor_regions) + len(near_regions) + len(far_regions)

    parameter_df = build_reduced_parameter_table(
        target_region=target_region,
        explicit_same_oblast_regions=explicit_same_oblast_regions,
        explicit_neighbor_regions=explicit_neighbor_regions,
        neighboring_oblasts=neighboring_oblasts,
        far_region_count=len(far_regions),
    )
    return PilotArtifacts(
        mapping_df=mapping_df,
        combined_events=combined_events,
        pilot_metrics=metrics_df,
        runtime_df=runtime_df,
        comparison_df=comparison_df,
        parameter_df=parameter_df,
    )
