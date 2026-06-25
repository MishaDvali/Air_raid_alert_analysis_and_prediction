"""Run descriptive time-series analysis for the Ukraine air alert project."""

from __future__ import annotations

from pathlib import Path

from src.analysis import run_analysis


def main() -> None:
    root = Path(__file__).resolve().parent
    data_path = root / "data" / "official_data_en.csv"
    figures_dir = root / "figures"
    analysis_dir = root / "outputs" / "analysis"
    docs_dir = root / "docs"
    analysis_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    artifacts = run_analysis(data_path, figures_dir)
    artifacts.summary.to_csv(analysis_dir / "analysis_summary.csv", index=False)
    artifacts.lag_autocorrelation.to_csv(analysis_dir / "analysis_autocorrelation.csv", index=False)
    artifacts.oblast_summary.to_csv(analysis_dir / "analysis_oblast_summary.csv", index=False)

    report = build_report(artifacts)
    (docs_dir / "DATA_ANALYSIS_REPORT.md").write_text(report, encoding="utf-8")

    print("=== ANALYSIS SUMMARY ===")
    print(artifacts.summary.to_string(index=False))


def build_report(artifacts) -> str:
    summary = {row["metric"]: row["value"] for _, row in artifacts.summary.iterrows()}
    lag7 = artifacts.lag_autocorrelation.loc[artifacts.lag_autocorrelation["lag_days"] == 7, "autocorrelation"]
    lag7_value = float(lag7.iloc[0]) if not lag7.empty else float("nan")
    top_oblast = artifacts.oblast_summary.iloc[0]
    return f"""# Data Analysis Report

## Why This Analysis Matters

The assignment asks for more than a prediction model. It asks for a mini-project on **time series analysis of air raid alerts in Ukraine**.  
This descriptive layer answers a necessary question before forecasting:

- what temporal structure exists in the alert data?
- how concentrated are alerts across regions?
- do alert counts show persistence over time?
- what kinds of alert durations dominate the series?

That makes the forecasting task more credible, because the model is no longer trained blindly.

## Main Findings

The key descriptive outputs are saved in:

- [analysis_summary.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/analysis/analysis_summary.csv>)
- [analysis_autocorrelation.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/analysis/analysis_autocorrelation.csv>)
- [analysis_oblast_summary.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/analysis/analysis_oblast_summary.csv>)

The visual analysis artifacts are:

- ![Monthly alert starts and minutes](/C:/Users/md180/OneDrive/Документы/New project/figures/monthly_alert_starts_and_minutes.png)
- ![Alert duration distribution](/C:/Users/md180/OneDrive/Документы/New project/figures/alert_duration_distribution.png)
- ![Daily alert minutes](/C:/Users/md180/OneDrive/Документы/New project/figures/daily_alert_minutes.png)
- ![Daily alert autocorrelation](/C:/Users/md180/OneDrive/Документы/New project/figures/daily_alert_autocorrelation.png)
- ![Top oblasts by total alert minutes](/C:/Users/md180/OneDrive/Документы/New project/figures/top_oblasts_total_minutes_analysis.png)

## How It Supports The Forecasting Part

This analysis supports the modeling choices in three ways:

1. It shows that alert activity is **not random in time**.  
Daily autocorrelation and visible bursts in monthly activity suggest that short-horizon forecasting is meaningful. In this run, the lag-7 daily autocorrelation is `{lag7_value:.3f}`.

2. It shows that alerts differ **substantially across regions**.  
That justifies region-aware modeling and comparison across oblasts. The oblast with the largest cumulative alert exposure in the cleaned set is `{top_oblast["oblast"]}`.

3. It shows that there are strong **temporal intensity shifts**.  
That supports using recency, rolling windows, and seasonality features in the final models.

## Concrete Findings From This Run

- cleaned oblast-level alerts analyzed: `{summary["cleaned_oblast_alerts"]}`
- total alert minutes: `{summary["total_alert_minutes"]}`
- median alert duration: `{summary["median_alert_duration_minutes"]}` minutes
- 90th-percentile alert duration: `{summary["p90_alert_duration_minutes"]}` minutes
- most common alert start hour: `{summary["most_common_alert_start_hour"]}`
- most common alert start weekday: `{summary["most_common_alert_start_weekday"]}`
- peak daily alert count: `{summary["peak_daily_alert_count"]}`
- peak monthly alert count: `{summary["peak_monthly_alert_count"]}`

## Interpretation

The descriptive analysis and forecasting experiments together support a clear project narrative:

- alert histories contain enough temporal structure to support short-horizon probabilistic forecasting
- temporal recency and broader seasonal patterns are stronger signals than the explicit fine-grained geography we tried
- geography may still matter, but likely at a finer propagation timescale than the `1h` and `3h` windows used here
"""


if __name__ == "__main__":
    main()
