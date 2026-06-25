# Improvement 4: Per-Oblast Evaluation

## Purpose

Before excluding regions, measure how the current Version 2 setup behaves separately in each oblast.

## Weakest Oblasts By PR-AUC / F1

| oblast | test_rows | positive_rate | roc_auc | pr_auc | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Sumska oblast | 1465 | 0.000683 | 0.102459 | 0.000760 | 0.000000 | 0.000000 | 0.000000 |
| Chernihivska oblast | 1465 | 0.005461 | 0.449296 | 0.005506 | 0.000000 | 0.000000 | 0.000000 |
| Kirovohradska oblast | 1465 | 0.014334 | 0.410533 | 0.011608 | 0.000000 | 0.000000 | 0.000000 |
| Lvivska oblast | 1465 | 0.014334 | 0.507057 | 0.018118 | 0.000000 | 0.000000 | 0.000000 |
| Chernivetska oblast | 1465 | 0.016382 | 0.540741 | 0.020130 | 0.000000 | 0.000000 | 0.000000 |
| Kyivska oblast | 1465 | 0.013652 | 0.601003 | 0.020317 | 0.000000 | 0.000000 | 0.000000 |
| Vinnytska oblast | 1465 | 0.019795 | 0.525910 | 0.021845 | 0.000000 | 0.000000 | 0.000000 |
| Volynska oblast | 1465 | 0.018430 | 0.594602 | 0.027101 | 0.000000 | 0.000000 | 0.000000 |

## Strongest Oblasts By PR-AUC / F1

| oblast | test_rows | positive_rate | roc_auc | pr_auc | precision | recall | f1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Donetska oblast | 1465 | 0.134471 | 0.775141 | 0.435917 | 0.296117 | 0.619289 | 0.400657 |
| Zaporizka oblast | 1465 | 0.197952 | 0.634882 | 0.303146 | 0.266667 | 0.620690 | 0.373057 |
| Mykolaivska oblast | 1465 | 0.092150 | 0.617399 | 0.158476 | 0.500000 | 0.022222 | 0.042553 |
| Odeska oblast | 1465 | 0.088737 | 0.557810 | 0.110582 | 0.000000 | 0.000000 | 0.000000 |
| Dnipropetrovska oblast | 1465 | 0.062116 | 0.608882 | 0.105985 | 1.000000 | 0.010989 | 0.021739 |
| Khersonska oblast | 1465 | 0.072355 | 0.565135 | 0.104196 | 0.200000 | 0.009434 | 0.018018 |
| Kyiv City | 1465 | 0.062116 | 0.530984 | 0.068333 | 0.000000 | 0.000000 | 0.000000 |
| Cherkaska oblast | 1465 | 0.043003 | 0.483436 | 0.045364 | 0.000000 | 0.000000 | 0.000000 |

## Interpretation

- Weak performance is not purely an east-vs-west story.
- Some frontline oblasts are among the strongest regions in the current setup.
- Several oblasts have extremely sparse positives in the test window, which makes thresholded prediction fragile there.

## Artifact

- [per_oblast_metrics_version2.csv](</C:/Users/md180/OneDrive/Документы/New project/outputs/experiments/per_oblast_metrics_version2.csv>)
