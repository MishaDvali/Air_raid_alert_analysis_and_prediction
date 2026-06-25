# Ukraine Air Alert Time Series Analysis

This project studies a real-world defense problem: **can historical air raid alert dynamics in Ukraine support short-horizon forecasting of new alert starts?**

The project began as a simple oblast-level baseline and evolved through multiple experiments into two final artifacts:

- **Version 6 benchmark**: the best clean evaluation setup on the stable oblast-era dataset
- **Version 6 operational latest retrain**: the same model family retrained on the newest available alerts by projecting later `raion` and `hromada` alerts back to the oblast level

The result is not a claim that we can predict strikes or military intent.  
It is a narrower and more honest claim:

> historical alert time series contain enough temporal structure to support useful short-horizon probabilistic forecasting of **new alert starts**

## Assignment Fit

The original task was:

> “You have two days to complete a mini pet-project in Python solving a real-world defense problem: Time Series Analysis of air raid alerts in Ukraine.”

This repo addresses that in two parts:

1. **descriptive time-series analysis**
2. **forecasting experiments**

That is important, because this is not only a modeling project. It is also an attempt to understand the structure of the alert process before forecasting it.

## Repository Structure

The repo is organized so the top level stays small:

- `src/`: core pipeline, modeling, plotting, and raion-pilot code
- `data/`: source dataset and static mappings
- `figures/`: generated charts used in the reports
- `docs/`: human-readable reports, version notes, and experiment summaries
- `outputs/`: generated CSV/JSON/model artifacts grouped by topic
- root scripts such as `main.py` and `run_*.py`: runnable entrypoints

## Dataset

Source dataset:

- [Vadimkin/ukrainian-air-raid-sirens-dataset](https://github.com/Vadimkin/ukrainian-air-raid-sirens-dataset)

Local file used here:

- [official_data_en.csv](</C:/Users/md180/OneDrive/Документы/New project/data/official_data_en.csv>)

### Data handling

Two data views were used in the project:

1. **Clean oblast-era benchmark view**
- keep only `oblast` alerts
- remove exact duplicates
- convert timestamps from UTC to `Europe/Kyiv`
- stop at **October 31, 2025** to avoid mixing the later reporting shift into a benchmark that is supposed to stay methodologically clean

2. **Operational latest view**
- keep all rows with an `oblast` label
- include `oblast`, `raion`, and `hromada` alerts
- project them back to oblast-level events
- deduplicate on `(oblast, started_at, finished_at)`
- keep data through **June 24, 2026**

The first view is for honest evaluation.  
The second view is for practical “usable today” retraining.

## Problem Definition

The final forecasting setup is:

- one row per `oblast x 30-minute timestamp`
- target:
  - `1` if a **new alert starts** in that oblast within the next `3 hours`
  - `0` otherwise

This is deliberately not:

- predicting missile launches
- predicting strike locations
- predicting whether an alert is already active

It is a short-horizon forecasting problem on the alert process itself.

## Project Evolution

### Version 1

The first version was a simple baseline:

- hourly snapshots
- `1-hour` target horizon
- logistic regression
- oblast-level historical features

Results:

- `ROC-AUC`: `0.763`
- `PR-AUC`: `0.140`
- precision: `0.137`
- recall: `0.440`
- `F1`: `0.209`

This was useful as a baseline, but it was clearly not the best framing of the problem.

### Version 6 Benchmark

The strongest clean benchmark came much later after several rounds of experimentation.

Key changes:

- switched from hourly to **30-minute** snapshots
- changed the target horizon from `1 hour` to **`3 hours`**
- kept the model in a simple tabular setup
- added better annual seasonality through:
  - `day_of_year_sin`
  - `day_of_year_cos`
- used `HistGradientBoostingClassifier`

Best clean benchmark candidate:

- name: `30min_plus_seasonality`
- evaluation window still based on the clean oblast-era split

Results:

- `ROC-AUC`: `0.8130`
- `PR-AUC`: `0.4230`
- precision: `0.4570`
- recall: `0.3868`
- `F1`: `0.4190`

Compared with Version 1:

- `ROC-AUC`: `0.763 -> 0.813`
- `PR-AUC`: `0.140 -> 0.423`
- `F1`: `0.209 -> 0.419`

So the project improved substantially, and the biggest gains came from:

- better target framing
- finer temporal resolution
- stronger but still interpretable tabular modeling

## Version 6 Latest

After the benchmarked Version 6 was finalized, I trained an additional **operational latest** version using newer alerts through **June 24, 2026**.

This model:

- keeps the same Version 6 feature design
- keeps `30-minute` snapshots and a `3-hour` target
- retrains on a projected oblast-level dataset that includes newer `raion` and `hromada` alerts

This is useful if the goal is:

- “what would the model say using the newest available alerts?”

But it should be described carefully:

- it is **not** the same thing as a clean benchmark
- it is an **operational approximation**

Operational audit:

- raw source rows: `273,274`
- projected rows after deduplication: `140,199`
- covered period: `2022-03-15` to `2026-06-24`
- covered oblasts: `25`

Latest available oblast scores at **June 24, 2026 03:00 Kyiv time**:

1. `Kharkivska oblast` — `0.8408`
2. `Chernihivska oblast` — `0.7954`
3. `Dnipropetrovska oblast` — `0.7927`
4. `Sumska oblast` — `0.7844`
5. `Zaporizka oblast` — `0.6652`

Artifacts:

- [VERSION_6_OPERATIONAL_LATEST.md](</C:/Users/md180/OneDrive/Документы/New project/docs/VERSION_6_OPERATIONAL_LATEST.md>)
- [version6_operational_latest_scores.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/operational/version6_operational_latest_scores.csv>)
- [version6_operational_latest_model.pkl](</C:/Users/md180/OneDrive/Документы/New project/outputs/operational/version6_operational_latest_model.pkl>)

## Why Geography Did Not Win

One of the most interesting outcomes of the project is that **explicit geography did not improve the strongest temporal models**.

That does **not** mean geography is irrelevant.

It means:

- geography was harder to encode well than temporal recency
- fine-grained neighboring-region features often added noise
- the useful spatial signal may live on a much shorter propagation timescale than the forecasting windows we used

This became a consistent pattern:

- simple temporal history worked well
- extra explicit neighboring raions did not help
- even geography-aware reduced raion pilots underperformed the final oblast-level Version 6 benchmark

The most plausible interpretation is:

> air raid alert propagation across nearby regions is often faster than the `1-hour` or `3-hour` windows used here, so explicit spatial detail gets blurred before the model can benefit from it

That became one of the project’s main conclusions:

- **temporal structure dominated**
- **fine-grained geography was mostly noise in this setup**

This is still a useful result, because it points to a concrete future direction:

- geography may need finer temporal resolution or a different modeling framework to become useful

## Time Series Analysis

To make the project more than just prediction, I added a descriptive analysis layer.

Main outputs:

- [DATA_ANALYSIS_REPORT.md](</C:/Users/md180/OneDrive/Документы/New project/docs/DATA_ANALYSIS_REPORT.md>)
- [analysis_summary.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/analysis/analysis_summary.csv>)
- [analysis_autocorrelation.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/analysis/analysis_autocorrelation.csv>)
- [analysis_oblast_summary.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/analysis/analysis_oblast_summary.csv>)

### Key descriptive findings

- cleaned oblast-level alerts analyzed: `64,677`
- total alert minutes: `5,152,892`
- median alert duration: `40.4` minutes
- 90th-percentile alert duration: `182.0` minutes
- most common alert start hour: `12:00`
- most common alert start weekday: `Thursday`
- peak daily alert count: `189` on `2022-08-24`
- peak monthly alert count: `2,209` in `March 2024`
- lag-7 daily autocorrelation: `0.284`

These results matter because they show that:

- alert activity is not random in time
- there is persistence in the series
- the process has strong bursts and regime changes
- some regions accumulate much more alert exposure than others

That is exactly the kind of evidence that justifies a forecasting model.

### Analysis figures

- ![Daily alert totals](/C:/Users/md180/OneDrive/Документы/New project/figures/daily_alert_totals.png)
- ![Monthly alert starts and minutes](/C:/Users/md180/OneDrive/Документы/New project/figures/monthly_alert_starts_and_minutes.png)
- ![Alert duration distribution](/C:/Users/md180/OneDrive/Документы/New project/figures/alert_duration_distribution.png)
- ![Daily alert minutes](/C:/Users/md180/OneDrive/Документы/New project/figures/daily_alert_minutes.png)
- ![Daily alert autocorrelation](/C:/Users/md180/OneDrive/Документы/New project/figures/daily_alert_autocorrelation.png)
- ![Weekday-hour heatmap](/C:/Users/md180/OneDrive/Документы/New project/figures/weekday_hour_heatmap.png)

## Main Files

Core pipeline:

- [pipeline.py](</C:/Users/md180/OneDrive/Документы/New project/src/pipeline.py>)
- [model.py](</C:/Users/md180/OneDrive/Документы/New project/src/model.py>)
- [plots.py](</C:/Users/md180/OneDrive/Документы/New project/src/plots.py>)
- [analysis.py](</C:/Users/md180/OneDrive/Документы/New project/src/analysis.py>)
- [adjacency.py](</C:/Users/md180/OneDrive/Документы/New project/src/adjacency.py>)

Experiment runners:

- [main.py](</C:/Users/md180/OneDrive/Документы/New project/main.py>)
- [run_analysis.py](</C:/Users/md180/OneDrive/Документы/New project/run_analysis.py>)
- [run_version6_experiments.py](</C:/Users/md180/OneDrive/Документы/New project/run_version6_experiments.py>)
- [run_operational_version6.py](</C:/Users/md180/OneDrive/Документы/New project/run_operational_version6.py>)

Reports:

- [RESULTS.md](</C:/Users/md180/OneDrive/Документы/New project/docs/RESULTS.md>)
- [VERSION_6.md](</C:/Users/md180/OneDrive/Документы/New project/docs/VERSION_6.md>)
- [DATA_ANALYSIS_REPORT.md](</C:/Users/md180/OneDrive/Документы/New project/docs/DATA_ANALYSIS_REPORT.md>)
- [EXPERIMENT_LOG.md](</C:/Users/md180/OneDrive/Документы/New project/docs/EXPERIMENT_LOG.md>)
- [VERSION_6_OPERATIONAL_LATEST.md](</C:/Users/md180/OneDrive/Документы/New project/docs/VERSION_6_OPERATIONAL_LATEST.md>)

Selected outputs:

- [baseline/results.json](</C:/Users/md180/OneDrive/Документы/New project/outputs/baseline/results.json>)
- [experiments/version6_experiment_summary.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/experiments/version6_experiment_summary.csv>)
- [raion_pilot/reduced_ternopil_raion_benchmark_metrics.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/raion_pilot/reduced_ternopil_raion_benchmark_metrics.csv>)
- [operational/version6_operational_latest_scores.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/operational/version6_operational_latest_scores.csv>)

## How To Run

Install dependencies:

```powershell
pip install -r requirements.txt
```

Run the baseline pipeline:

```powershell
python main.py
```

Run the descriptive analysis:

```powershell
python run_analysis.py
```

Run the Version 6 benchmark experiments:

```powershell
python run_version6_experiments.py
```

Run the operational latest retrain:

```powershell
python run_operational_version6.py
```

## Final Conclusion

This project started as a simple baseline and ended with a much stronger and more defensible result.

The final takeaway is:

- air raid alert histories in Ukraine contain meaningful short-term temporal structure
- a simple but carefully framed tabular forecasting approach can exploit that structure
- the biggest improvements came from **problem framing** and **time resolution**, not from adding more complex geography
- explicit fine-grained geography was mostly noise at the `1-hour` and `3-hour` forecasting windows tested here

If I had to summarize the full project in one sentence:

> the best signal in this dataset is recent local temporal dynamics, and once the problem is framed correctly, those dynamics are strong enough to support useful short-horizon probabilistic forecasting
