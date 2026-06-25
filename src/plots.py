"""Plotting helpers for the air alert project."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def configure_style() -> None:
    plt.style.use("ggplot")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["axes.titlesize"] = 14
    plt.rcParams["axes.labelsize"] = 11


def save_daily_alert_totals(cleaned_alerts: pd.DataFrame, figures_dir: Path) -> None:
    daily = (
        cleaned_alerts.assign(day=cleaned_alerts["started_at_kyiv"].dt.floor("d"))
        .groupby("day")
        .size()
        .rename("alerts")
        .reset_index()
    )
    fig, ax = plt.subplots()
    ax.plot(daily["day"], daily["alerts"], linewidth=1.2)
    ax.set_title("Daily Total Air Raid Alert Starts")
    ax.set_xlabel("Date")
    ax.set_ylabel("Alert starts")
    fig.tight_layout()
    fig.savefig(figures_dir / "daily_alert_totals.png", dpi=160)
    plt.close(fig)


def save_top_oblasts(cleaned_alerts: pd.DataFrame, figures_dir: Path) -> None:
    top = (
        cleaned_alerts.groupby("oblast")["duration_minutes"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .sort_values()
    )
    fig, ax = plt.subplots()
    ax.barh(top.index, top.values)
    ax.set_title("Top 10 Oblasts by Total Alert Minutes")
    ax.set_xlabel("Total alert minutes")
    fig.tight_layout()
    fig.savefig(figures_dir / "top_oblasts_total_minutes.png", dpi=160)
    plt.close(fig)


def save_time_pattern(cleaned_alerts: pd.DataFrame, figures_dir: Path) -> None:
    temp = cleaned_alerts.copy()
    temp["weekday"] = temp["started_at_kyiv"].dt.day_name().str.slice(0, 3)
    temp["hour"] = temp["started_at_kyiv"].dt.hour
    weekday_order = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    pivot = temp.pivot_table(index="weekday", columns="hour", values="source", aggfunc="count", fill_value=0)
    pivot = pivot.reindex(weekday_order)
    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(pivot.values, aspect="auto")
    ax.set_title("Alert Start Pattern by Weekday and Hour (Kyiv Time)")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Weekday")
    ax.set_xticks(range(24))
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index)
    fig.colorbar(im, ax=ax, label="Alert starts")
    fig.tight_layout()
    fig.savefig(figures_dir / "weekday_hour_heatmap.png", dpi=160)
    plt.close(fig)


def save_pr_curve(recall_curve, precision_curve, pr_auc: float, figures_dir: Path) -> None:
    fig, ax = plt.subplots()
    ax.plot(recall_curve, precision_curve, linewidth=2)
    ax.set_title(f"Precision-Recall Curve (PR-AUC = {pr_auc:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    fig.tight_layout()
    fig.savefig(figures_dir / "precision_recall_curve.png", dpi=160)
    plt.close(fig)


def save_pr_comparison_curve(curves: list[tuple[str, object, object, float]], figures_dir: Path) -> None:
    fig, ax = plt.subplots()
    for label, recall_curve, precision_curve, pr_auc in curves:
        ax.plot(recall_curve, precision_curve, linewidth=2, label=f"{label} (PR-AUC={pr_auc:.3f})")
    ax.set_title("Precision-Recall Curve Comparison")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "precision_recall_curve_comparison.png", dpi=160)
    plt.close(fig)


def save_coefficients(feature_importance: pd.DataFrame, figures_dir: Path) -> None:
    top_positive = feature_importance.sort_values("coefficient", ascending=False).head(10)
    top_negative = feature_importance.sort_values("coefficient", ascending=True).head(10)
    combined = pd.concat([top_negative, top_positive]).sort_values("coefficient")
    fig, ax = plt.subplots(figsize=(12, 8))
    colors = ["#c44e52" if val < 0 else "#55a868" for val in combined["coefficient"]]
    ax.barh(combined["feature"], combined["coefficient"], color=colors)
    ax.set_title("Top Logistic Regression Coefficients")
    ax.set_xlabel("Coefficient")
    fig.tight_layout()
    fig.savefig(figures_dir / "top_coefficients.png", dpi=160)
    plt.close(fig)
