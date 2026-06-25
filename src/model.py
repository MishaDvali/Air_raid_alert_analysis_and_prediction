"""Model training and evaluation helpers."""

from __future__ import annotations

from dataclasses import dataclass
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .pipeline import TEST_START, TRAIN_END


@dataclass
class ModelArtifacts:
    model_name: str
    pipeline: Pipeline
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    metrics: dict[str, float]
    feature_importance: pd.DataFrame
    precision_curve: np.ndarray
    recall_curve: np.ndarray
    threshold: float
    test_results: pd.DataFrame


def split_train_test(model_table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_df = model_table.loc[model_table["timestamp"] <= TRAIN_END].copy()
    test_df = model_table.loc[model_table["timestamp"] >= TEST_START].copy()
    return train_df, test_df


def split_train_validation_test(
    model_table: pd.DataFrame,
    validation_start: str = "2025-07-01 00:00:00+03:00",
    validation_end: str = "2025-08-31 23:00:00+03:00",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    validation_start_ts = pd.Timestamp(validation_start)
    validation_end_ts = pd.Timestamp(validation_end)
    train_df = model_table.loc[model_table["timestamp"] < validation_start_ts].copy()
    validation_df = model_table.loc[
        (model_table["timestamp"] >= validation_start_ts) & (model_table["timestamp"] <= validation_end_ts)
    ].copy()
    test_df = model_table.loc[model_table["timestamp"] >= TEST_START].copy()
    return train_df, validation_df, test_df


FEATURE_COLUMNS = [
        "time_since_local_last_start_hours",
        "time_since_local_last_end_hours",
        "direct_start_recency_min",
        "direct_start_recency_max",
        "direct_start_recency_median",
        "direct_end_recency_min",
        "direct_end_recency_max",
        "direct_end_recency_median",
        "ring2_start_recency_min",
        "ring2_start_recency_max",
        "ring2_start_recency_median",
        "ring2_end_recency_min",
        "ring2_end_recency_max",
        "ring2_end_recency_median",
        "direct_neighbors_active_now_count",
        "direct_neighbors_active_30m_ago_count",
        "ring2_neighbors_active_now_count",
        "ring2_neighbors_active_30m_ago_count",
        "all_oblasts_active_now_count",
        "all_oblasts_active_30m_ago_count",
        "direct_neighbors_active_delta_30m",
        "ring2_neighbors_active_delta_30m",
        "all_oblasts_active_delta_30m",
        "local_alert_active_now",
        "alerts_started_last_1h",
        "alerts_started_last_3h",
        "alerts_started_last_6h",
        "alerts_started_last_24h",
        "direct_neighbors_starts_last_1h",
        "ring2_neighbors_starts_last_1h",
        "all_oblasts_starts_last_1h",
        "minutes_under_alert_last_6h",
        "minutes_under_alert_last_24h",
        "fraction_of_time_under_alert_past_30d",
        "mean_alert_duration_past_30d",
        "median_alert_duration_past_30d",
        "hour_of_day",
        "day_of_week",
        "month",
        "day_of_year_sin",
        "day_of_year_cos",
        "is_weekend",
        "is_public_holiday",
]
CATEGORICAL_FEATURES = ["hour_of_day", "day_of_week", "month", "is_weekend", "is_public_holiday"]
NUMERIC_FEATURES = [col for col in FEATURE_COLUMNS if col not in CATEGORICAL_FEATURES]


def get_feature_columns(
    include_oblast_identity: bool = False,
    feature_override: list[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    base_features = feature_override if feature_override is not None else FEATURE_COLUMNS
    categorical = list(CATEGORICAL_FEATURES)
    if include_oblast_identity:
        categorical = categorical + ["oblast"]
    numeric = [col for col in base_features if col not in categorical]
    features = base_features + (["oblast"] if include_oblast_identity else [])
    return features, numeric, categorical


def build_preprocessor(include_oblast_identity: bool = False, feature_override: list[str] | None = None) -> ColumnTransformer:
    _, numeric_features, categorical_features = get_feature_columns(include_oblast_identity, feature_override)
    return ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            ),
        ]
    )


def train_logistic_regression(model_table: pd.DataFrame) -> ModelArtifacts:
    return train_classifier(
        model_table,
        "logistic_regression",
        LogisticRegression(
            penalty="l2",
            class_weight="balanced",
            solver="lbfgs",
            max_iter=1000,
            random_state=42,
        ),
    )


def train_hist_gradient_boosting(model_table: pd.DataFrame) -> ModelArtifacts:
    return train_classifier(
        model_table,
        "hist_gradient_boosting",
        HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=6,
            max_iter=250,
            min_samples_leaf=40,
            l2_regularization=0.1,
            random_state=42,
        ),
    )


def train_classifier(
    model_table: pd.DataFrame,
    model_name: str,
    estimator,
    include_oblast_identity: bool = False,
    threshold: float = 0.5,
    feature_override: list[str] | None = None,
) -> ModelArtifacts:
    train_df, test_df = split_train_test(model_table)
    feature_columns, _, _ = get_feature_columns(include_oblast_identity, feature_override)
    preprocessor = build_preprocessor(include_oblast_identity, feature_override)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )

    X_train = train_df[feature_columns]
    y_train = train_df["target"]
    X_test = test_df[feature_columns]
    y_test = test_df["target"]
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, probabilities)

    metrics = {
        "train_rows": float(len(train_df)),
        "test_rows": float(len(test_df)),
        "positive_rate_train": float(y_train.mean()),
        "positive_rate_test": float(y_test.mean()),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "threshold": float(threshold),
        "precision_at_threshold": float(precision_score(y_test, predictions, zero_division=0)),
        "recall_at_threshold": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_at_threshold": float(f1_score(y_test, predictions, zero_division=0)),
    }

    feature_importance = extract_feature_importance(pipeline, model_name)
    test_results = test_df[["oblast", "timestamp", "target"]].copy()
    test_results["probability"] = probabilities
    test_results["prediction"] = predictions

    return ModelArtifacts(
        model_name=model_name,
        pipeline=pipeline,
        train_df=train_df,
        test_df=test_df,
        metrics=metrics,
        feature_importance=feature_importance,
        precision_curve=precision_curve,
        recall_curve=recall_curve,
        threshold=threshold,
        test_results=test_results,
    )


def extract_feature_importance(pipeline: Pipeline, model_name: str) -> pd.DataFrame:
    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    classifier = pipeline.named_steps["classifier"]
    if hasattr(classifier, "coef_"):
        values = classifier.coef_[0]
        column_name = "coefficient"
    elif hasattr(classifier, "feature_importances_"):
        values = classifier.feature_importances_
        column_name = "importance"
    else:
        values = classifier.feature_importances_ if hasattr(classifier, "feature_importances_") else np.zeros(len(feature_names))
        column_name = "importance"
    result = pd.DataFrame({"feature": feature_names, column_name: values})
    result["abs_value"] = np.abs(values)
    return result.sort_values("abs_value", ascending=False)


def compare_models(model_table: pd.DataFrame) -> tuple[ModelArtifacts, ModelArtifacts, pd.DataFrame]:
    logistic = train_logistic_regression(model_table)
    stronger = train_hist_gradient_boosting(model_table)
    comparison = pd.DataFrame(
        [
            {"model": logistic.model_name, **logistic.metrics},
            {"model": stronger.model_name, **stronger.metrics},
        ]
    )
    return logistic, stronger, comparison


def tune_threshold_for_model(
    model_table: pd.DataFrame,
    model_name: str,
    estimator,
    include_oblast_identity: bool = False,
    feature_override: list[str] | None = None,
    use_recency_weights: bool = False,
) -> ModelArtifacts:
    train_df, validation_df, test_df = split_train_validation_test(model_table)
    feature_columns, _, _ = get_feature_columns(include_oblast_identity, feature_override)
    preprocessor = build_preprocessor(include_oblast_identity, feature_override)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )
    fit_kwargs = {}
    if use_recency_weights:
        fit_kwargs["classifier__sample_weight"] = make_recency_weights(train_df)
    pipeline.fit(train_df[feature_columns], train_df["target"], **fit_kwargs)
    validation_probs = pipeline.predict_proba(validation_df[feature_columns])[:, 1]
    best_threshold = select_best_threshold(validation_df["target"].to_numpy(), validation_probs)

    full_train_df = pd.concat([train_df, validation_df], ignore_index=True)
    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(include_oblast_identity, feature_override)),
            ("classifier", estimator.__class__(**estimator.get_params())),
        ]
    )
    fit_kwargs = {}
    if use_recency_weights:
        fit_kwargs["classifier__sample_weight"] = make_recency_weights(full_train_df)
    full_pipeline.fit(full_train_df[feature_columns], full_train_df["target"], **fit_kwargs)
    test_probs = full_pipeline.predict_proba(test_df[feature_columns])[:, 1]
    test_predictions = (test_probs >= best_threshold).astype(int)
    precision_curve, recall_curve, _ = precision_recall_curve(test_df["target"], test_probs)

    metrics = {
        "train_rows": float(len(full_train_df)),
        "test_rows": float(len(test_df)),
        "positive_rate_train": float(full_train_df["target"].mean()),
        "positive_rate_test": float(test_df["target"].mean()),
        "roc_auc": float(roc_auc_score(test_df["target"], test_probs)),
        "pr_auc": float(average_precision_score(test_df["target"], test_probs)),
        "threshold": float(best_threshold),
        "precision_at_threshold": float(precision_score(test_df["target"], test_predictions, zero_division=0)),
        "recall_at_threshold": float(recall_score(test_df["target"], test_predictions, zero_division=0)),
        "f1_at_threshold": float(f1_score(test_df["target"], test_predictions, zero_division=0)),
    }

    feature_importance = extract_feature_importance(full_pipeline, model_name)
    test_results = test_df[["oblast", "timestamp", "target"]].copy()
    test_results["probability"] = test_probs
    test_results["prediction"] = test_predictions
    return ModelArtifacts(
        model_name=model_name,
        pipeline=full_pipeline,
        train_df=full_train_df,
        test_df=test_df,
        metrics=metrics,
        feature_importance=feature_importance,
        precision_curve=precision_curve,
        recall_curve=recall_curve,
        threshold=float(best_threshold),
        test_results=test_results,
    )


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


def make_recency_weights(df: pd.DataFrame) -> np.ndarray:
    """Linearly upweight newer training rows from 1.0 to 2.0."""
    timestamps = pd.to_datetime(df["timestamp"])
    min_ts = timestamps.min().value
    max_ts = timestamps.max().value
    if max_ts == min_ts:
        return np.ones(len(df), dtype=float)
    scaled = (timestamps.astype("int64") - min_ts) / (max_ts - min_ts)
    return (1.0 + scaled).to_numpy(dtype=float)


def per_oblast_metrics(model_artifacts: ModelArtifacts) -> pd.DataFrame:
    rows = []
    for oblast, group in model_artifacts.test_results.groupby("oblast", sort=True):
        y_true = group["target"].to_numpy()
        probs = group["probability"].to_numpy()
        preds = group["prediction"].to_numpy()
        roc_auc = float(roc_auc_score(y_true, probs)) if np.unique(y_true).size > 1 else np.nan
        pr_auc = float(average_precision_score(y_true, probs)) if y_true.sum() > 0 else np.nan
        rows.append(
            {
                "oblast": oblast,
                "test_rows": int(len(group)),
                "positive_rate": float(group["target"].mean()),
                "roc_auc": roc_auc,
                "pr_auc": pr_auc,
                "precision": float(precision_score(y_true, preds, zero_division=0)),
                "recall": float(recall_score(y_true, preds, zero_division=0)),
                "f1": float(f1_score(y_true, preds, zero_division=0)),
            }
        )
    return pd.DataFrame(rows).sort_values(["pr_auc", "f1"], ascending=[True, True]).reset_index(drop=True)


def fit_full_model(
    model_table: pd.DataFrame,
    model_name: str,
    estimator,
    threshold: float,
    include_oblast_identity: bool = False,
    feature_override: list[str] | None = None,
) -> ModelArtifacts:
    feature_columns, _, _ = get_feature_columns(include_oblast_identity, feature_override)
    preprocessor = build_preprocessor(include_oblast_identity, feature_override)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", estimator),
        ]
    )
    pipeline.fit(model_table[feature_columns], model_table["target"])
    probabilities = pipeline.predict_proba(model_table[feature_columns])[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    precision_curve, recall_curve, _ = precision_recall_curve(model_table["target"], probabilities)
    metrics = {
        "train_rows": float(len(model_table)),
        "test_rows": 0.0,
        "positive_rate_train": float(model_table["target"].mean()),
        "positive_rate_test": float("nan"),
        "roc_auc": float(roc_auc_score(model_table["target"], probabilities)),
        "pr_auc": float(average_precision_score(model_table["target"], probabilities)),
        "threshold": float(threshold),
        "precision_at_threshold": float(precision_score(model_table["target"], predictions, zero_division=0)),
        "recall_at_threshold": float(recall_score(model_table["target"], predictions, zero_division=0)),
        "f1_at_threshold": float(f1_score(model_table["target"], predictions, zero_division=0)),
    }
    results = model_table[["oblast", "timestamp", "target"]].copy()
    results["probability"] = probabilities
    results["prediction"] = predictions
    feature_importance = extract_feature_importance(pipeline, model_name)
    return ModelArtifacts(
        model_name=model_name,
        pipeline=pipeline,
        train_df=model_table.copy(),
        test_df=model_table.iloc[0:0].copy(),
        metrics=metrics,
        feature_importance=feature_importance,
        precision_curve=precision_curve,
        recall_curve=recall_curve,
        threshold=threshold,
        test_results=results,
    )


def save_model_pickle(model_artifacts: ModelArtifacts, path: Path) -> None:
    with path.open("wb") as handle:
        pickle.dump(model_artifacts.pipeline, handle)
