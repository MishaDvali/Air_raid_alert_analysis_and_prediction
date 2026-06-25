# Data Analysis Report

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
Daily autocorrelation and visible bursts in monthly activity suggest that short-horizon forecasting is meaningful. In this run, the lag-7 daily autocorrelation is `0.284`.

2. It shows that alerts differ **substantially across regions**.  
That justifies region-aware modeling and comparison across oblasts. The oblast with the largest cumulative alert exposure in the cleaned set is `Donetska oblast`.

3. It shows that there are strong **temporal intensity shifts**.  
That supports using recency, rolling windows, and seasonality features in the final models.

## Concrete Findings From This Run

- cleaned oblast-level alerts analyzed: `64677`
- total alert minutes: `5152892`
- median alert duration: `40.4` minutes
- 90th-percentile alert duration: `182.0` minutes
- most common alert start hour: `12:00`
- most common alert start weekday: `Thursday`
- peak daily alert count: `189 on 2022-08-24`
- peak monthly alert count: `2209 in 2024-03-01`

## Interpretation

The descriptive analysis and forecasting experiments together support a clear project narrative:

- alert histories contain enough temporal structure to support short-horizon probabilistic forecasting
- temporal recency and broader seasonal patterns are stronger signals than the explicit fine-grained geography we tried
- geography may still matter, but likely at a finer propagation timescale than the `1h` and `3h` windows used here
