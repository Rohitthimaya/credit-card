from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier

try:  # optional dependency while still allowing partial runs
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - handled at runtime
    XGBClassifier = None  # type: ignore

from .utils import console


def _scale_pos_weight(y_train):
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    return float(neg / max(pos, 1))


def build_models(model_cfg: Dict, y_train) -> Dict[str, object]:
    models = {}

    rf_cfg = model_cfg.get("random_forest", {})
    models["random_forest"] = RandomForestClassifier(
        n_estimators=rf_cfg.get("n_estimators", 400),
        max_depth=rf_cfg.get("max_depth"),
        min_samples_leaf=rf_cfg.get("min_samples_leaf", 1),
        class_weight=rf_cfg.get("class_weight", "balanced"),
        n_jobs=rf_cfg.get("n_jobs", -1),
        random_state=42,
    )

    et_cfg = model_cfg.get("extra_trees", {})
    models["extra_trees"] = ExtraTreesClassifier(
        n_estimators=et_cfg.get("n_estimators", 500),
        max_depth=et_cfg.get("max_depth"),
        min_samples_leaf=et_cfg.get("min_samples_leaf", 1),
        class_weight=et_cfg.get("class_weight", "balanced"),
        n_jobs=et_cfg.get("n_jobs", -1),
        random_state=42,
    )

    xgb_cfg = model_cfg.get("xgboost", {})
    if XGBClassifier is None:
        console.log("[yellow]xgboost not installed; skipping XGB model")
    else:
        spw = xgb_cfg.get("scale_pos_weight")
        if spw == "auto":
            spw = _scale_pos_weight(y_train)
        models["xgboost"] = XGBClassifier(
            n_estimators=xgb_cfg.get("n_estimators", 400),
            learning_rate=xgb_cfg.get("learning_rate", 0.1),
            max_depth=xgb_cfg.get("max_depth", 6),
            subsample=xgb_cfg.get("subsample", 0.8),
            colsample_bytree=xgb_cfg.get("colsample_bytree", 0.8),
            reg_alpha=xgb_cfg.get("reg_alpha", 0.0),
            reg_lambda=xgb_cfg.get("reg_lambda", 1.0),
            scale_pos_weight=spw,
            n_jobs=xgb_cfg.get("n_jobs", -1),
            random_state=42,
            eval_metric="auc",
            tree_method="hist",
        )

    mlp_cfg = model_cfg.get("mlp", {})
    models["mlp"] = MLPClassifier(
        hidden_layer_sizes=tuple(mlp_cfg.get("hidden_layer_sizes", [128, 64, 32])),
        activation=mlp_cfg.get("activation", "relu"),
        alpha=mlp_cfg.get("alpha", 1e-4),
        learning_rate_init=mlp_cfg.get("learning_rate_init", 1e-3),
        max_iter=mlp_cfg.get("max_iter", 50),
        early_stopping=mlp_cfg.get("early_stopping", True),
        random_state=42,
    )

    return models
