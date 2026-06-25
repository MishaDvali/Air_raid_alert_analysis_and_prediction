"""Run the full Ukraine air alert logistic regression baseline."""

from __future__ import annotations

import json
import os
from pathlib import Path

def main() -> None:
    root = Path(__file__).resolve().parent
    mpl_dir = root / ".mplconfig"
    mpl_dir.mkdir(exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_dir))

    from src.model import train_logistic_regression
    from src.model import compare_models
    from src.pipeline import run_pipeline
    from src.plots import (
        configure_style,
        save_coefficients,
        save_pr_comparison_curve,
        save_daily_alert_totals,
        save_pr_curve,
        save_time_pattern,
        save_top_oblasts,
    )

    data_path = root / "data" / "official_data_en.csv"
    figures_dir = root / "figures"
    outputs_dir = root / "outputs" / "baseline"
    figures_dir.mkdir(exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    artifacts = run_pipeline(data_path)
    logistic_artifacts, stronger_artifacts, comparison = compare_models(artifacts.model_table)

    configure_style()
    save_daily_alert_totals(artifacts.cleaned_alerts, figures_dir)
    save_top_oblasts(artifacts.cleaned_alerts, figures_dir)
    save_time_pattern(artifacts.cleaned_alerts, figures_dir)
    save_pr_curve(
        logistic_artifacts.recall_curve,
        logistic_artifacts.precision_curve,
        logistic_artifacts.metrics["pr_auc"],
        figures_dir,
    )
    save_pr_comparison_curve(
        [
            (
                "Logistic regression",
                logistic_artifacts.recall_curve,
                logistic_artifacts.precision_curve,
                logistic_artifacts.metrics["pr_auc"],
            ),
            (
                "HistGradientBoosting",
                stronger_artifacts.recall_curve,
                stronger_artifacts.precision_curve,
                stronger_artifacts.metrics["pr_auc"],
            ),
        ],
        figures_dir,
    )
    save_coefficients(logistic_artifacts.feature_importance, figures_dir)

    print("=== DATA AUDIT ===")
    for key, value in artifacts.audit.items():
        print(f"{key}: {value}")
    print("\n=== MODEL COMPARISON ===")
    print(comparison.to_string(index=False))

    (outputs_dir / "results.json").write_text(
        json.dumps(
            {
                "audit": {k: str(v) for k, v in artifacts.audit.items()},
                "logistic_regression_metrics": logistic_artifacts.metrics,
                "stronger_model_metrics": stronger_artifacts.metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (outputs_dir / "model_comparison.csv").write_text(comparison.to_csv(index=False), encoding="utf-8")


if __name__ == "__main__":
    main()
