from __future__ import annotations

import argparse
from pathlib import Path

from src.config import PipelineConfig
from src.data_loader import load_credit_card_data, split_features_target
from src.explain import explain_model
from src.preprocessing import prepare_splits
from src.train import train_models
from src.utils import console


def parse_args():
    parser = argparse.ArgumentParser(description="Credit card fraud detection pipeline")
    parser.add_argument(
        "--config",
        default="configs/default.yaml",
        help="Path to YAML configuration file",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = PipelineConfig.from_yaml(args.config)
    cfg_dict = cfg.to_dict()

    df = load_credit_card_data(cfg.raw_data, cfg.cache_dir)
    X, y = split_features_target(df)
    splits = prepare_splits(X, y, cfg_dict)

    results, best_model_name = train_models(
        splits.X_train,
        splits.y_train,
        splits.X_val,
        splits.y_val,
        splits.X_test,
        splits.y_test,
        cfg_dict,
    )

    console.log(f"Best model based on val PR-AUC: {best_model_name}")

    best_model_path = Path(cfg_dict["paths"]["artifacts_dir"]) / "models" / f"{best_model_name}.joblib"
    if best_model_path.exists():
        import joblib

        model = joblib.load(best_model_path)
        explain_model(model, splits.X_val, splits.y_val, cfg_dict, best_model_name)
    else:  # pragma: no cover
        console.log("[yellow]Best model not found on disk; skipping explainability")


if __name__ == "__main__":
    main()
