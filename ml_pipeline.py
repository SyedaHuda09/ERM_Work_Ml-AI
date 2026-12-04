"""Reproducible ML baseline for the ERM portfolio project.

This is an independently developed demonstration using synthetic data.
It is not employer source code and makes no claim about historical production systems.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


FEATURE_NAMES = (
    "incident_frequency",
    "severity_score",
    "exposure_hours",
    "control_gap_score",
    "near_miss_count",
)


@dataclass(frozen=True)
class Evaluation:
    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    train_rows: int
    test_rows: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def make_synthetic_dataset(
    n_samples: int = 800, random_state: int = 42
) -> tuple[np.ndarray, np.ndarray]:
    """Create deterministic, fictional risk observations for demos and tests."""
    if n_samples < 20:
        raise ValueError("n_samples must be at least 20")

    rng = np.random.default_rng(random_state)
    incident_frequency = rng.poisson(2.0, n_samples)
    severity_score = rng.integers(1, 11, n_samples)
    exposure_hours = rng.normal(160, 45, n_samples).clip(10, 400)
    control_gap_score = rng.integers(0, 11, n_samples)
    near_miss_count = rng.poisson(1.5, n_samples)

    risk_signal = (
        0.65 * incident_frequency
        + 0.42 * severity_score
        + 0.012 * exposure_hours
        + 0.72 * control_gap_score
        + 0.38 * near_miss_count
        + rng.normal(0, 1.8, n_samples)
    )
    threshold = float(np.quantile(risk_signal, 0.65))
    y = (risk_signal >= threshold).astype(int)
    X = np.column_stack(
        [
            incident_frequency,
            severity_score,
            exposure_hours,
            control_gap_score,
            near_miss_count,
        ]
    ).astype(float)
    return X, y


def build_model(random_state: int = 42) -> Pipeline:
    """Return a reproducible random-forest classification pipeline."""
    return Pipeline(
        steps=[
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=6,
                    min_samples_leaf=3,
                    class_weight="balanced",
                    random_state=random_state,
                ),
            )
        ]
    )


def evaluate_model(
    X: np.ndarray, y: np.ndarray, random_state: int = 42
) -> tuple[Pipeline, Evaluation]:
    """Train and evaluate the model on a stratified holdout split."""
    if len(X) != len(y):
        raise ValueError("X and y must contain the same number of rows")
    if len(np.unique(y)) != 2:
        raise ValueError("y must contain both binary classes")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )
    model = build_model(random_state)
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    metrics = Evaluation(
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0)),
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        train_rows=len(X_train),
        test_rows=len(X_test),
    )
    return model, metrics
