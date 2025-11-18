from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from .models import build_models
from .utils import MetricStore, console, ensure_dir, log_section


def get_probabilities(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict(X)


def compute_metrics(y_true, y_pred, y_scores) -> Dict[str, float]:
    metrics = {
        "roc_auc": roc_auc_score(y_true, y_scores),
        "pr_auc": average_precision_score(y_true, y_scores),
        "f1": f1_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
    }
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    metrics["tn"], metrics["fp"], metrics["fn"], metrics["tp"] = float(tn), float(fp), float(fn), float(tp)
    return metrics


def train_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: Dict,
) -> Tuple[Dict[str, Dict], str]:
    ensure_dir(config["paths"]["artifacts_dir"])  # type: ignore
    metrics_store = MetricStore(Path(config["paths"]["artifacts_dir"]) / "metrics.json")  # type: ignore
    models = build_models(config.get("models", {}), y_train)
    training_cfg = config.get("training", {})
    results = {}

    for name, model in models.items():
        with log_section(f"Training {name}"):
            model.fit(X_train, y_train)
            y_val_scores = get_probabilities(model, X_val)
            y_val_pred = (y_val_scores >= training_cfg.get("metric_threshold", 0.5)).astype(int)
            y_test_scores = get_probabilities(model, X_test)
            y_test_pred = (y_test_scores >= training_cfg.get("metric_threshold", 0.5)).astype(int)

            val_metrics = compute_metrics(y_val, y_val_pred, y_val_scores)
            test_metrics = compute_metrics(y_test, y_test_pred, y_test_scores)

            cv_metrics = None
            cv_folds = training_cfg.get("cv_folds", 0)
            if cv_folds and cv_folds > 1:
                skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
                scores = cross_val_score(
                    clone(model),
                    X_train,
                    y_train,
                    cv=skf,
                    scoring=training_cfg.get("scoring", "roc_auc"),
                    n_jobs=training_cfg.get("n_jobs", -1),
                )
                cv_metrics = {
                    "mean": float(scores.mean()),
                    "std": float(scores.std()),
                }

            results[name] = {
                "val": val_metrics,
                "test": test_metrics,
                "cv": cv_metrics,
            }

            model_dir = ensure_dir(Path(config["paths"]["artifacts_dir"]) / "models")  # type: ignore
            joblib.dump(model, model_dir / f"{name}.joblib")
            console.log(f"Persisted {name} model")

    metrics_store.save(results)
    best_model = max(results.items(), key=lambda i: i[1]["val"]["pr_auc"])[0]
    return results, best_model
