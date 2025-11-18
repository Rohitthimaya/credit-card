from __future__ import annotations

from pathlib import Path
from typing import Tuple

import pandas as pd

from .utils import console, ensure_dir


def load_credit_card_data(csv_path: str | Path, cache_dir: str | Path | None = None) -> pd.DataFrame:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {csv_path}. Download 'creditcard.csv' from Kaggle and place it there."
        )
    console.log(f"Loading dataset from {csv_path}")
    df = pd.read_csv(csv_path)
    console.log(df.describe(include="all").transpose().head())

    if cache_dir:
        cache_dir = ensure_dir(cache_dir)
        parquet_path = cache_dir / "creditcard.parquet"
        df.to_parquet(parquet_path, index=False)
        console.log(f"Cached parquet copy at {parquet_path}")
    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    X = df.drop(columns=["Class"])
    y = df["Class"]
    return X, y
