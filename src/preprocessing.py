from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from imblearn.combine import SMOTETomek
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import TomekLinks
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split
from sklearn.preprocessing import RobustScaler, StandardScaler

from .utils import console


@dataclass
class PreprocessResult:
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    scaler: RobustScaler | StandardScaler


def build_scaler(kind: str):
    if kind == "standard":
        return StandardScaler()
    if kind == "robust":
        return RobustScaler()
    raise ValueError(f"Unsupported scaler: {kind}")


def stratified_split(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    test_size: float,
    val_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    val_fraction = val_size / (1 - test_size)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=1 - val_fraction,
        stratify=y_temp,
        random_state=random_state,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


def preprocess_features(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    config: Dict,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, StandardScaler | RobustScaler]:
    prep_cfg = config.get("preprocessing", {})

    if prep_cfg.get("log_amount", False) and "Amount" in X_train.columns:
        for frame in (X_train, X_val, X_test):
            frame.loc[:, "Amount"] = np.log1p(frame["Amount"].values)

    scaler = build_scaler(prep_cfg.get("scaler", "robust"))
    scaler.fit(X_train)
    columns = X_train.columns
    X_train = pd.DataFrame(scaler.transform(X_train), columns=columns, index=X_train.index)
    X_val = pd.DataFrame(scaler.transform(X_val), columns=columns, index=X_val.index)
    X_test = pd.DataFrame(scaler.transform(X_test), columns=columns, index=X_test.index)

    z_thresh = prep_cfg.get("outlier_z_thresh")
    if z_thresh:
        z_scores = np.abs((X_train - X_train.mean()) / (X_train.std(ddof=0) + 1e-9))
        mask = (z_scores < z_thresh).all(axis=1)
        removed = (~mask).sum()
        if removed:
            console.log(f"Removed {removed} outlier rows using z>{z_thresh}")
            X_train = X_train[mask]
            y_train = y_train.loc[X_train.index]

    smote_cfg = prep_cfg.get("smote", {})
    if smote_cfg.get("enabled", False):
        smote = SMOTE(
            sampling_strategy=smote_cfg.get("sampling_strategy", 0.25),
            k_neighbors=smote_cfg.get("k_neighbors", 5),
            random_state=config.get("split", {}).get("random_state", 42),
        )
        if prep_cfg.get("tomek_links", False):
            sampler = SMOTETomek(
                smote=smote,
                tomek=TomekLinks(),
                random_state=config.get("split", {}).get("random_state", 42),
            )
        else:
            sampler = smote
        X_train, y_train = sampler.fit_resample(X_train, y_train)
        console.log("Applied SMOTE-based resampling on training split")

    return X_train, X_val, X_test, y_train, scaler


def prepare_splits(X: pd.DataFrame, y: pd.Series, config: Dict) -> PreprocessResult:
    split_cfg = config.get("split", {})
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(
        X,
        y,
        test_size=split_cfg.get("test_size", 0.2),
        val_size=split_cfg.get("val_size", 0.2),
        random_state=split_cfg.get("random_state", 42),
    )
    X_train, X_val, X_test, y_train, scaler = preprocess_features(
        X_train, X_val, X_test, y_train, config
    )
    return PreprocessResult(X_train, X_val, X_test, y_train, y_val, y_test, scaler)
