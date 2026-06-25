"""Descriptive analysis helpers for the Ukraine air alert project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .pipeline import load_and_clean_alerts


@dataclass
class AnalysisArtifacts:
    summary: pd.DataFrame
    lag_autocorrelation: pd.DataFrame
    oblast_summary: pd.DataFrame


def run_analysis(csv_path: Path, figures_dir: Path) -> AnalysisArtifacts:
    cleaned_alerts, audit = load_and_clean_alerts(csv_path)
    figures_dir.mkdir(parents=True, exist_ok=True)
    configure_style()

    daily = (
        cleaned_alerts.assign(day=cleaned_alerts["started_at_kyiv"].dt.floor("d"))
        .groupby("day")
        .agg(alert_starts=("source", "count"), alert_minutes=("duration_minutes", "sum"))
        .reset_index()
    )
    monthly = (
        cleaned_alerts.assign(month=cleaned_alerts["started_at_kyiv"].dt.to_period("M").dt.to_timestamp())
        .groupby("month")
        .agg(alert_starts=("source", "count"), alert_minutes=("duration_minutes", "sum"))
        .reset_index()
    )
    oblast_summary = (
        cleaned_alerts.groupby("oblast")
        .agg(
            alert_starts=("source", "count"),
            total_alert_minutes=("duration_minutes", "sum"),
            median_duration_minutes=("duration_minutes", "median"),
            mean_duration_minutes=("duration_minutes", "mean"),
        )
        .sort_values("total_alert_minutes", ascending=False)
        .reset_index()
    )

    lag_autocorrelation = build_autocorrelation_table(daily["alert_starts"], max_lag=30)
    summary = build_summary_table(cleaned_alerts, daily, monthly, audit)

    save_monthly_alert_starts(monthly, figures_dir)
    save_duration_distribution(cleaned_alerts, figures_dir)
    save_daily_alert_minutes(daily, figures_dir)
    save_daily_autocorrelation(lag_autocorrelation, figures_dir)
    save_oblast_concentration(oblast_summary, figures_dir)

    return AnalysisArtifacts(
        summary=summary,
        lag_autocorrelation=lag_autocorrelation,
        oblast_summary=oblast_summary,
    )


def configure_style() -> None:
    plt.style.use("ggplot")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 11


def build_autocorrelation_table(series: pd.Series, max_lag: int) -> pd.DataFrame:
    rows = []
    for lag in range(1, max_lag + 1):
        rows.append({"lag_days": lag, "autocorrelation": float(series.autocorr(lag=lag))})
    return pd.DataFrame(rows)


def build_summary_table(
    cleaned_alerts: pd.DataFrame,
    daily: pd.DataFrame,
    monthly: pd.DataFrame,
    audit: dict[str, object],
) -> pd.DataFrame:
    total_alerts = len(cleaned_alerts)
    total_minutes = float(cleaned_alerts["duration_minutes"].sum())
    median_duration = float(cleaned_alerts["duration_minutes"].median())
    p90_duration = float(cleaned_alerts["duration_minutes"].quantile(0.9))
    top_hour = int(cleaned_alerts["started_at_kyiv"].dt.hour.value_counts().idxmax())
    top_weekday = str(cleaned_alerts["started_at_kyiv"].dt.day_name().value_counts().idxmax())
    peak_day = daily.loc[daily["alert_starts"].idxmax()]
    peak_month = monthly.loc[monthly["alert_starts"].idxmax()]
    rows = [
        {"metric": "cleaned_oblast_alerts", "value": f"{total_alerts}"},
        {"metric": "total_alert_minutes", "value": f"{total_minutes:.0f}"},
        {"metric": "median_alert_duration_minutes", "value": f"{median_duration:.1f}"},
        {"metric": "p90_alert_duration_minutes", "value": f"{p90_duration:.1f}"},
        {"metric": "covered_oblasts", "value": f"{len(audit['unique_oblasts'])}"},
        {"metric": "covered_period_start", "value": str(audit["min_started_kyiv"])},
        {"metric": "covered_period_end", "value": str(audit["max_started_kyiv"])},
        {"metric": "most_common_alert_start_hour", "value": f"{top_hour:02d}:00"},
        {"metric": "most_common_alert_start_weekday", "value": top_weekday},
        {"metric": "peak_daily_alert_count", "value": f"{int(peak_day['alert_starts'])} on {peak_day['day'].date()}"},
        {"metric": "peak_monthly_alert_count", "value": f"{int(peak_month['alert_starts'])} in {peak_month['month'].date()}"},
        {"metric": "mean_daily_alert_count", "value": f"{daily['alert_starts'].mean():.2f}"},
        {"metric": "mean_daily_alert_minutes", "value": f"{daily['alert_minutes'].mean():.2f}"},
    ]
    return pd.DataFrame(rows)


def save_monthly_alert_starts(monthly: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax1 = plt.subplots()
    ax1.plot(monthly["month"], monthly["alert_starts"], linewidth=2, color="#1f77b4", label="Alert starts")
    ax1.set_title("Monthly Alert Starts and Alert Minutes")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Alert starts", color="#1f77b4")
    ax2 = ax1.twinx()
    ax2.plot(monthly["month"], monthly["alert_minutes"], linewidth=2, color="#d62728", alpha=0.7, label="Alert minutes")
    ax2.set_ylabel("Alert minutes", color="#d62728")
    fig.tight_layout()
    fig.savefig(figures_dir / "monthly_alert_starts_and_minutes.png", dpi=160)
    plt.close(fig)


def save_duration_distribution(cleaned_alerts: pd.DataFrame, figures_dir: Path) -> None:
    duration_hours = cleaned_alerts["duration_minutes"] / 60.0
    clipped = duration_hours.clip(upper=duration_hours.quantile(0.99))
    fig, ax = plt.subplots()
    ax.hist(clipped, bins=40, color="#4c72b0", alpha=0.85)
    ax.set_title("Distribution of Alert Durations")
    ax.set_xlabel("Duration (hours, clipped at 99th percentile)")
    ax.set_ylabel("Number of alerts")
    fig.tight_layout()
    fig.savefig(figures_dir / "alert_duration_distribution.png", dpi=160)
    plt.close(fig)


def save_daily_alert_minutes(daily: pd.DataFrame, figures_dir: Path) -> None:
    rolling = daily["alert_minutes"].rolling(14, min_periods=1).mean()
    fig, ax = plt.subplots()
    ax.plot(daily["day"], daily["alert_minutes"], linewidth=1.0, alpha=0.5, label="Daily alert minutes")
    ax.plot(daily["day"], rolling, linewidth=2.0, color="#dd8452", label="14-day average")
    ax.set_title("Daily Total Alert Minutes")
    ax.set_xlabel("Date")
    ax.set_ylabel("Alert minutes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "daily_alert_minutes.png", dpi=160)
    plt.close(fig)


def save_daily_autocorrelation(lag_autocorrelation: pd.DataFrame, figures_dir: Path) -> None:
    fig, ax = plt.subplots()
    ax.bar(lag_autocorrelation["lag_days"], lag_autocorrelation["autocorrelation"], color="#55a868")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.set_title("Autocorrelation of Daily Alert Starts")
    ax.set_xlabel("Lag (days)")
    ax.set_ylabel("Autocorrelation")
    fig.tight_layout()
    fig.savefig(figures_dir / "daily_alert_autocorrelation.png", dpi=160)
    plt.close(fig)


def save_oblast_concentration(oblast_summary: pd.DataFrame, figures_dir: Path) -> None:
    top = oblast_summary.head(10).copy().sort_values("total_alert_minutes")
    fig, ax = plt.subplots()
    ax.barh(top["oblast"], top["total_alert_minutes"], color="#8172b3")
    ax.set_title("Top 10 Oblasts by Total Alert Minutes")
    ax.set_xlabel("Total alert minutes")
    fig.tight_layout()
    fig.savefig(figures_dir / "top_oblasts_total_minutes_analysis.png", dpi=160)
    plt.close(fig)
