from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import shap
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay, confusion_matrix
from sklearn.utils.validation import check_is_fitted

from .train import get_probabilities
from .utils import console, ensure_dir


def plot_confusion(y_true, y_pred, path: Path, title: str):
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(4, 4))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)
    classes = ["Legit", "Fraud"]
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, cm[i, j], ha="center", va="center", color="black")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_xticks(np.arange(2), classes)
    ax.set_yticks(np.arange(2), classes)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    console.log(f"Saved confusion matrix plot -> {path}")


def plot_curves(y_true, y_scores, path_prefix: Path, title: str):
    pr_fig, pr_ax = plt.subplots()
    PrecisionRecallDisplay.from_predictions(y_true, y_scores, ax=pr_ax)
    pr_ax.set_title(f"PR Curve - {title}")
    pr_fig.savefig(path_prefix.with_suffix("_pr.png"), dpi=150)
    plt.close(pr_fig)

    roc_fig, roc_ax = plt.subplots()
    RocCurveDisplay.from_predictions(y_true, y_scores, ax=roc_ax)
    roc_ax.set_title(f"ROC Curve - {title}")
    roc_fig.savefig(path_prefix.with_suffix("_roc.png"), dpi=150)
    plt.close(roc_fig)
    console.log(f"Saved PR & ROC curves for {title}")


def shap_summary(model, X_sample, path: Path, max_display: int = 15):
    ensure_dir(path.parent)
    try:
        explainer = shap.Explainer(model, X_sample)
        shap_values = explainer(X_sample)
        shap.plots.beeswarm(shap_values, max_display=max_display, show=False)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        console.log(f"Saved SHAP summary -> {path}")
    except Exception as exc:  # pragma: no cover - best-effort
        console.log(f"[yellow]SHAP summary failed: {exc}")


def explain_model(model, X_val, y_val, config: Dict, name: str):
    plots_dir = ensure_dir(config["paths"]["plots_dir"])  # type: ignore
    y_scores = get_probabilities(model, X_val)
    y_pred = (y_scores >= config.get("training", {}).get("metric_threshold", 0.5)).astype(int)

    plot_confusion(y_val, y_pred, plots_dir / f"{name}_confusion.png", f"{name} Confusion")
    plot_curves(y_val, y_scores, plots_dir / f"{name}", name)

    shap_cfg = config.get("explainability", {})
    sample_size = min(len(X_val), shap_cfg.get("shap_samples", 2000))
    shap_summary(
        model,
        X_val.sample(sample_size, random_state=42),
        plots_dir / f"{name}_shap.png",
        max_display=shap_cfg.get("max_display", 15),
    )
