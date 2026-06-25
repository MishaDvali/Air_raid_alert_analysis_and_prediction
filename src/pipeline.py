"""Data preparation and feature engineering pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .adjacency import DIRECT_NEIGHBORS, SECOND_RING_NEIGHBORS, validate_adjacency


KYIV_TZ = "Europe/Kyiv"
MODELING_CUTOFF = pd.Timestamp("2025-10-31 23:59:59", tz=KYIV_TZ)
TRAIN_END = pd.Timestamp("2025-08-31 23:00:00", tz=KYIV_TZ)
TEST_START = pd.Timestamp("2025-09-01 00:00:00", tz=KYIV_TZ)
HISTORY_WINDOW_HOURS = 30 * 24


@dataclass
class PipelineArtifacts:
    cleaned_alerts: pd.DataFrame
    model_table: pd.DataFrame
    audit: dict[str, object]


def load_and_clean_alerts(csv_path: Path, include_oblasts: list[str] | None = None) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load the raw CSV and apply the project cleaning rules."""
    df = pd.read_csv(csv_path)
    total_rows = len(df)
    oblast_df = df.loc[df["level"] == "oblast"].copy()
    oblast_rows = len(oblast_df)

    oblast_df["started_at"] = pd.to_datetime(oblast_df["started_at"], utc=True)
    oblast_df["finished_at"] = pd.to_datetime(oblast_df["finished_at"], utc=True)
    oblast_df["started_at_kyiv"] = oblast_df["started_at"].dt.tz_convert(KYIV_TZ)
    oblast_df["finished_at_kyiv"] = oblast_df["finished_at"].dt.tz_convert(KYIV_TZ)

    pre_dedup_rows = len(oblast_df)
    oblast_df = oblast_df.drop_duplicates(subset=["oblast", "started_at", "finished_at"]).copy()
    dedup_rows = len(oblast_df)

    oblast_df = oblast_df.loc[oblast_df["started_at_kyiv"] <= MODELING_CUTOFF].copy()
    after_cutoff_rows = len(oblast_df)
    if include_oblasts is not None:
        oblast_df = oblast_df.loc[oblast_df["oblast"].isin(include_oblasts)].copy()
    oblast_df["duration_minutes"] = (
        (oblast_df["finished_at_kyiv"] - oblast_df["started_at_kyiv"]).dt.total_seconds() / 60.0
    )
    oblast_df = oblast_df.sort_values(["oblast", "started_at_kyiv", "finished_at_kyiv"]).reset_index(drop=True)

    audit = {
        "total_rows": total_rows,
        "oblast_rows_before_dedup": pre_dedup_rows,
        "oblast_rows_after_dedup": dedup_rows,
        "rows_after_cutoff": after_cutoff_rows,
        "unique_oblasts": sorted(oblast_df["oblast"].unique().tolist()),
        "min_started_kyiv": oblast_df["started_at_kyiv"].min(),
        "max_started_kyiv": oblast_df["started_at_kyiv"].max(),
        "adjacency_errors": validate_adjacency(DIRECT_NEIGHBORS),
        "rows_dropped_non_oblast": total_rows - oblast_rows,
    }
    return oblast_df, audit


def load_and_clean_alerts_operational(
    csv_path: Path,
    include_oblasts: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load all alert levels and project them to the oblast level for operational retraining."""
    df = pd.read_csv(csv_path)
    total_rows = len(df)
    projected = df.loc[df["oblast"].notna()].copy()
    projected_rows = len(projected)

    projected["started_at"] = pd.to_datetime(projected["started_at"], utc=True)
    projected["finished_at"] = pd.to_datetime(projected["finished_at"], utc=True)
    projected["started_at_kyiv"] = projected["started_at"].dt.tz_convert(KYIV_TZ)
    projected["finished_at_kyiv"] = projected["finished_at"].dt.tz_convert(KYIV_TZ)

    level_mix = projected["level"].value_counts().to_dict()
    pre_dedup_rows = len(projected)
    projected = projected.drop_duplicates(subset=["oblast", "started_at", "finished_at"]).copy()
    dedup_rows = len(projected)

    if include_oblasts is not None:
        projected = projected.loc[projected["oblast"].isin(include_oblasts)].copy()

    projected["duration_minutes"] = (
        (projected["finished_at_kyiv"] - projected["started_at_kyiv"]).dt.total_seconds() / 60.0
    )
    projected = projected.sort_values(["oblast", "started_at_kyiv", "finished_at_kyiv"]).reset_index(drop=True)

    audit = {
        "total_rows": total_rows,
        "projected_rows_before_dedup": pre_dedup_rows,
        "projected_rows_after_dedup": dedup_rows,
        "rows_with_oblast_label": projected_rows,
        "unique_oblasts": sorted(projected["oblast"].unique().tolist()),
        "min_started_kyiv": projected["started_at_kyiv"].min(),
        "max_started_kyiv": projected["started_at_kyiv"].max(),
        "adjacency_errors": validate_adjacency(DIRECT_NEIGHBORS),
        "level_mix_before_dedup": level_mix,
        "projection_note": "All alert levels with an oblast label are projected to oblast-level events and deduplicated on oblast/start/end.",
    }
    return projected, audit


def run_pipeline(
    csv_path: Path,
    target_horizon_hours: int = 1,
    include_oblasts: list[str] | None = None,
    freq_minutes: int = 60,
) -> PipelineArtifacts:
    cleaned_alerts, audit = load_and_clean_alerts(csv_path, include_oblasts=include_oblasts)
    model_table = build_model_table(
        cleaned_alerts,
        target_horizon_hours=target_horizon_hours,
        freq_minutes=freq_minutes,
    )
    audit["target_horizon_hours"] = target_horizon_hours
    audit["freq_minutes"] = freq_minutes
    return PipelineArtifacts(cleaned_alerts=cleaned_alerts, model_table=model_table, audit=audit)


def run_pipeline_operational(
    csv_path: Path,
    target_horizon_hours: int = 3,
    include_oblasts: list[str] | None = None,
    freq_minutes: int = 30,
) -> PipelineArtifacts:
    cleaned_alerts, audit = load_and_clean_alerts_operational(csv_path, include_oblasts=include_oblasts)
    model_table = build_model_table(
        cleaned_alerts,
        target_horizon_hours=target_horizon_hours,
        freq_minutes=freq_minutes,
    )
    audit["target_horizon_hours"] = target_horizon_hours
    audit["freq_minutes"] = freq_minutes
    return PipelineArtifacts(cleaned_alerts=cleaned_alerts, model_table=model_table, audit=audit)


def build_model_table(
    cleaned_alerts: pd.DataFrame,
    target_horizon_hours: int = 1,
    freq_minutes: int = 60,
) -> pd.DataFrame:
    """Construct the hourly oblast x timestamp modeling table."""
    oblasts = sorted(cleaned_alerts["oblast"].unique())
    if not set(oblasts).issubset(set(DIRECT_NEIGHBORS)):
        missing = sorted(set(oblasts) - set(DIRECT_NEIGHBORS))
        extra = []
        raise ValueError(f"Adjacency mismatch. Missing={missing}, extra={extra}")

    start_bucket = floor_timestamp_to_bucket(cleaned_alerts["started_at_kyiv"].min(), freq_minutes)
    end_bucket = floor_timestamp_to_bucket(cleaned_alerts["started_at_kyiv"].max(), freq_minutes)
    full_times = pd.date_range(start_bucket, end_bucket, freq=f"{freq_minutes}min", tz=KYIV_TZ)
    bins_per_hour = max(1, int(60 / freq_minutes))

    oblast_frames: list[pd.DataFrame] = []
    for oblast in oblasts:
        oblast_alerts = cleaned_alerts.loc[cleaned_alerts["oblast"] == oblast].copy()
        bucketed = build_oblast_hourly_frame(
            oblast,
            full_times,
            oblast_alerts,
            target_horizon_hours=target_horizon_hours,
            freq_minutes=freq_minutes,
            bins_per_hour=bins_per_hour,
        )
        oblast_frames.append(bucketed)

    base = pd.concat(oblast_frames, ignore_index=True)

    base = add_neighbor_features(base)
    base = add_calendar_features(base)

    warmup_start = start_bucket + pd.Timedelta(hours=HISTORY_WINDOW_HOURS)
    base = base.loc[base["timestamp"] >= warmup_start].copy()
    base = base.sort_values(["timestamp", "oblast"]).reset_index(drop=True)
    return base


def build_oblast_hourly_frame(
    oblast: str,
    full_times: pd.DatetimeIndex,
    alerts: pd.DataFrame,
    target_horizon_hours: int = 1,
    freq_minutes: int = 60,
    bins_per_hour: int = 1,
) -> pd.DataFrame:
    """Build all local features for one oblast on the shared hourly grid."""
    frame = pd.DataFrame({"timestamp": full_times})
    frame["oblast"] = oblast
    n_rows = len(full_times)

    starts = alerts["started_at_kyiv"].sort_values().to_numpy(dtype="datetime64[ns]")
    ends = alerts["finished_at_kyiv"].sort_values().to_numpy(dtype="datetime64[ns]")

    start_hour_counts = (
        alerts.assign(start_hour=floor_series_to_bucket(alerts["started_at_kyiv"], freq_minutes))
        .groupby("start_hour")
        .size()
        .reindex(full_times, fill_value=0)
        .astype(int)
    )
    frame["starts_this_hour"] = start_hour_counts.to_numpy()
    future_counts = start_hour_counts.shift(-1, fill_value=0)
    future_bins = target_horizon_hours * bins_per_hour
    future_window = future_counts.iloc[::-1].rolling(future_bins, min_periods=1).sum().iloc[::-1]
    frame["target"] = future_window.gt(0).astype(int).to_numpy()

    frame["local_alert_active_now"] = active_counts_at_times(full_times, starts, ends).gt(0).astype(int).to_numpy()
    frame["local_alert_active_30m_ago"] = (
        active_counts_at_times(full_times - pd.Timedelta(minutes=30), starts, ends).gt(0).astype(int).to_numpy()
    )

    frame["time_since_local_last_start_hours"] = recency_hours(full_times, starts)
    frame["time_since_local_last_end_hours"] = recency_hours(full_times, ends)

    frame["alerts_started_last_3h"] = rolling_sum_from_hourly_counts(start_hour_counts, 3 * bins_per_hour).to_numpy()
    frame["alerts_started_last_1h"] = rolling_sum_from_hourly_counts(start_hour_counts, 1 * bins_per_hour).to_numpy()
    frame["alerts_started_last_6h"] = rolling_sum_from_hourly_counts(start_hour_counts, 6 * bins_per_hour).to_numpy()
    frame["alerts_started_last_24h"] = rolling_sum_from_hourly_counts(start_hour_counts, 24 * bins_per_hour).to_numpy()

    hourly_minutes = compute_timebin_alert_minutes(full_times, alerts, freq_minutes)
    frame["minutes_under_alert_last_6h"] = hourly_minutes.shift(1, fill_value=0).rolling(6 * bins_per_hour, min_periods=1).sum().to_numpy()
    frame["minutes_under_alert_last_24h"] = (
        hourly_minutes.shift(1, fill_value=0).rolling(24 * bins_per_hour, min_periods=1).sum().to_numpy()
    )

    durations_sum, durations_count, durations_median = duration_windows(alerts, full_times, 30 * 24)
    frame["fraction_of_time_under_alert_past_30d"] = (
        hourly_minutes.shift(1, fill_value=0).rolling(HISTORY_WINDOW_HOURS * bins_per_hour, min_periods=1).sum().to_numpy()
        / (30 * 24 * 60.0)
    )
    frame["mean_alert_duration_past_30d"] = np.divide(
        durations_sum,
        durations_count,
        out=np.zeros(n_rows, dtype=float),
        where=durations_count > 0,
    )
    frame["median_alert_duration_past_30d"] = durations_median

    return frame


def active_counts_at_times(query_times: pd.DatetimeIndex, starts: np.ndarray, ends: np.ndarray) -> pd.Series:
    """Count active alerts at each query timestamp via vectorized searchsorted."""
    if len(starts) == 0:
        return pd.Series(np.zeros(len(query_times), dtype=int), index=query_times)
    query = query_times.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
    started = np.searchsorted(starts, query, side="right")
    finished = np.searchsorted(ends, query, side="right")
    return pd.Series(started - finished, index=query_times)


def recency_hours(query_times: pd.DatetimeIndex, events: np.ndarray) -> np.ndarray:
    """Hours since the most recent event at each query time."""
    if len(events) == 0:
        return np.full(len(query_times), np.nan)
    query = query_times.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
    idx = np.searchsorted(events, query, side="right") - 1
    recency = np.full(len(query_times), np.nan)
    valid = idx >= 0
    if valid.any():
        recency[valid] = (query[valid] - events[idx[valid]]) / np.timedelta64(1, "h")
    return recency


def rolling_sum_from_hourly_counts(hourly_counts: pd.Series, window_hours: int) -> pd.Series:
    """Rolling count of starts in the previous window_hours, excluding the current hour."""
    return hourly_counts.shift(1, fill_value=0).rolling(window_hours, min_periods=1).sum()


def compute_timebin_alert_minutes(full_times: pd.DatetimeIndex, alerts: pd.DataFrame, freq_minutes: int) -> pd.Series:
    """Minutes under alert within each time bin for one oblast."""
    minutes = pd.Series(0.0, index=full_times)
    if alerts.empty:
        return minutes
    bin_delta = pd.Timedelta(minutes=freq_minutes)
    for row in alerts.itertuples(index=False):
        start = row.started_at_kyiv
        end = row.finished_at_kyiv
        current_hour = floor_timestamp_to_bucket(start, freq_minutes)
        final_hour = floor_timestamp_to_bucket(end, freq_minutes)
        while current_hour <= final_hour:
            hour_end = current_hour + bin_delta
            overlap_start = max(start, current_hour)
            overlap_end = min(end, hour_end)
            overlap = max((overlap_end - overlap_start).total_seconds() / 60.0, 0.0)
            if overlap > 0 and current_hour in minutes.index:
                minutes.at[current_hour] += overlap
            current_hour += bin_delta
    return minutes


def duration_windows(alerts: pd.DataFrame, full_hours: pd.DatetimeIndex, window_hours: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Past-window duration summaries for alerts started in the last window."""
    start_hours = floor_hour_series(alerts["started_at_kyiv"]).dt.tz_convert("UTC").dt.tz_localize(None).to_numpy(dtype="datetime64[ns]")
    durations = alerts["duration_minutes"].to_numpy(dtype=float)
    queries = full_hours.tz_convert("UTC").tz_localize(None).to_numpy(dtype="datetime64[ns]")
    sums = np.zeros(len(queries), dtype=float)
    counts = np.zeros(len(queries), dtype=float)
    medians = np.zeros(len(queries), dtype=float)

    left = 0
    right = 0
    for i, query in enumerate(queries):
        window_start = query - np.timedelta64(window_hours, "h")
        while left < len(start_hours) and start_hours[left] <= window_start:
            left += 1
        while right < len(start_hours) and start_hours[right] < query:
            right += 1
        window = durations[left:right]
        if window.size:
            sums[i] = float(window.sum())
            counts[i] = float(window.size)
            medians[i] = float(np.median(window))
    return sums, counts, medians


def add_neighbor_features(base: pd.DataFrame) -> pd.DataFrame:
    """Add geography-aware features using wide hourly matrices for speed."""
    timestamps = pd.Index(sorted(base["timestamp"].unique()))
    oblasts = sorted(base["oblast"].unique())

    start_wide = base.pivot(index="timestamp", columns="oblast", values="time_since_local_last_start_hours").reindex(
        index=timestamps, columns=oblasts
    )
    end_wide = base.pivot(index="timestamp", columns="oblast", values="time_since_local_last_end_hours").reindex(
        index=timestamps, columns=oblasts
    )
    active_now_wide = base.pivot(index="timestamp", columns="oblast", values="local_alert_active_now").reindex(
        index=timestamps, columns=oblasts
    )
    active_30m_wide = base.pivot(index="timestamp", columns="oblast", values="local_alert_active_30m_ago").reindex(
        index=timestamps, columns=oblasts
    )
    starts_1h_wide = base.pivot(index="timestamp", columns="oblast", values="alerts_started_last_1h").reindex(
        index=timestamps, columns=oblasts
    )

    national_now = active_now_wide.sum(axis=1).to_numpy(dtype=int)
    national_30m = active_30m_wide.sum(axis=1).to_numpy(dtype=int)
    records = []
    for oblast in oblasts:
        first_ring = sorted([n for n in DIRECT_NEIGHBORS[oblast] if n in oblasts])
        second_ring = sorted([n for n in SECOND_RING_NEIGHBORS[oblast] if n in oblasts])
        ds = start_wide[first_ring].to_numpy(dtype=float)
        de = end_wide[first_ring].to_numpy(dtype=float)
        rs = start_wide[second_ring].to_numpy(dtype=float) if second_ring else np.empty((len(timestamps), 0))
        re = end_wide[second_ring].to_numpy(dtype=float) if second_ring else np.empty((len(timestamps), 0))

        feature_frame = pd.DataFrame(
            {
                "timestamp": timestamps,
                "oblast": oblast,
                "direct_start_recency_min": reduce_neighbor_array(ds, "min"),
                "direct_start_recency_max": reduce_neighbor_array(ds, "max"),
                "direct_start_recency_median": reduce_neighbor_array(ds, "median"),
                "direct_end_recency_min": reduce_neighbor_array(de, "min"),
                "direct_end_recency_max": reduce_neighbor_array(de, "max"),
                "direct_end_recency_median": reduce_neighbor_array(de, "median"),
                "ring2_start_recency_min": reduce_neighbor_array(rs, "min"),
                "ring2_start_recency_max": reduce_neighbor_array(rs, "max"),
                "ring2_start_recency_median": reduce_neighbor_array(rs, "median"),
                "ring2_end_recency_min": reduce_neighbor_array(re, "min"),
                "ring2_end_recency_max": reduce_neighbor_array(re, "max"),
                "ring2_end_recency_median": reduce_neighbor_array(re, "median"),
                "direct_neighbors_active_now_count": active_now_wide[first_ring].sum(axis=1).to_numpy(dtype=int),
                "direct_neighbors_active_30m_ago_count": active_30m_wide[first_ring].sum(axis=1).to_numpy(dtype=int),
                "ring2_neighbors_active_now_count": active_now_wide[second_ring].sum(axis=1).to_numpy(dtype=int)
                if second_ring
                else np.zeros(len(timestamps), dtype=int),
                "ring2_neighbors_active_30m_ago_count": active_30m_wide[second_ring].sum(axis=1).to_numpy(dtype=int)
                if second_ring
                else np.zeros(len(timestamps), dtype=int),
                "all_oblasts_active_now_count": national_now,
                "all_oblasts_active_30m_ago_count": national_30m,
            }
        )
        feature_frame["direct_neighbors_starts_last_1h"] = starts_1h_wide[first_ring].sum(axis=1).to_numpy(dtype=float)
        feature_frame["ring2_neighbors_starts_last_1h"] = (
            starts_1h_wide[second_ring].sum(axis=1).to_numpy(dtype=float) if second_ring else np.zeros(len(timestamps))
        )
        feature_frame["all_oblasts_starts_last_1h"] = starts_1h_wide.sum(axis=1).to_numpy(dtype=float)
        feature_frame["direct_neighbors_active_delta_30m"] = (
            feature_frame["direct_neighbors_active_now_count"] - feature_frame["direct_neighbors_active_30m_ago_count"]
        )
        feature_frame["ring2_neighbors_active_delta_30m"] = (
            feature_frame["ring2_neighbors_active_now_count"] - feature_frame["ring2_neighbors_active_30m_ago_count"]
        )
        feature_frame["all_oblasts_active_delta_30m"] = (
            feature_frame["all_oblasts_active_now_count"] - feature_frame["all_oblasts_active_30m_ago_count"]
        )
        records.append(feature_frame)

    neighbor_df = pd.concat(records, ignore_index=True)
    return base.merge(neighbor_df, on=["timestamp", "oblast"], how="left")


def add_calendar_features(base: pd.DataFrame) -> pd.DataFrame:
    """Add calendar features including public holidays."""
    result = base.copy()
    timestamps = result["timestamp"]
    result["hour_of_day"] = timestamps.dt.hour.astype(int)
    result["day_of_week"] = timestamps.dt.dayofweek.astype(int)
    result["month"] = timestamps.dt.month.astype(int)
    result["day_of_year_sin"] = np.sin(2 * np.pi * timestamps.dt.dayofyear / 365.25)
    result["day_of_year_cos"] = np.cos(2 * np.pi * timestamps.dt.dayofyear / 365.25)
    result["is_weekend"] = timestamps.dt.dayofweek.isin([5, 6]).astype(int)

    import holidays

    ua_holidays = holidays.country_holidays("UA")
    result["is_public_holiday"] = timestamps.dt.date.map(lambda d: int(d in ua_holidays)).astype(int)
    return result


def floor_hour_timestamp(ts: pd.Timestamp) -> pd.Timestamp:
    """DST-safe hour floor for a timezone-aware timestamp."""
    return ts.replace(minute=0, second=0, microsecond=0, nanosecond=0)


def floor_hour_series(series: pd.Series) -> pd.Series:
    """DST-safe hour floor for a timezone-aware timestamp series."""
    return series.map(floor_hour_timestamp)


def floor_timestamp_to_bucket(ts: pd.Timestamp, freq_minutes: int) -> pd.Timestamp:
    """DST-safe bucket floor by flooring in UTC then converting back."""
    return ts.tz_convert("UTC").floor(f"{freq_minutes}min").tz_convert(KYIV_TZ)


def floor_series_to_bucket(series: pd.Series, freq_minutes: int) -> pd.Series:
    """DST-safe bucket floor for a timezone-aware series."""
    return series.dt.tz_convert("UTC").dt.floor(f"{freq_minutes}min").dt.tz_convert(KYIV_TZ)


def reduce_neighbor_array(values: np.ndarray, reducer: str) -> np.ndarray:
    """Reduce neighbor feature arrays row-wise while tolerating all-NaN rows."""
    if values.shape[1] == 0:
        return np.full(values.shape[0], np.nan)
    result = np.full(values.shape[0], np.nan)
    valid_rows = ~np.isnan(values).all(axis=1)
    if not valid_rows.any():
        return result
    subset = values[valid_rows]
    if reducer == "min":
        result[valid_rows] = np.nanmin(subset, axis=1)
    elif reducer == "max":
        result[valid_rows] = np.nanmax(subset, axis=1)
    elif reducer == "median":
        result[valid_rows] = np.nanmedian(subset, axis=1)
    else:
        raise ValueError(f"Unknown reducer: {reducer}")
    return result
