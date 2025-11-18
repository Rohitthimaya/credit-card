from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class PipelineConfig:
    raw_data: Path
    cache_dir: Path
    artifacts_dir: Path
    plots_dir: Path
    split: Dict[str, Any]
    preprocessing: Dict[str, Any]
    models: Dict[str, Any]
    training: Dict[str, Any]
    explainability: Dict[str, Any]

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        with open(path, "r", encoding="utf-8") as fp:
            data = yaml.safe_load(fp)
        paths = data.get("paths", {})
        base_path = Path(path).parent.parent
        return cls(
            raw_data=base_path / paths["raw_data"],
            cache_dir=base_path / paths["cache_dir"],
            artifacts_dir=base_path / paths["artifacts_dir"],
            plots_dir=base_path / paths["plots_dir"],
            split=data.get("split", {}),
            preprocessing=data.get("preprocessing", {}),
            models=data.get("models", {}),
            training=data.get("training", {}),
            explainability=data.get("explainability", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "paths": {
                "raw_data": str(self.raw_data),
                "cache_dir": str(self.cache_dir),
                "artifacts_dir": str(self.artifacts_dir),
                "plots_dir": str(self.plots_dir),
            },
            "split": self.split,
            "preprocessing": self.preprocessing,
            "models": self.models,
            "training": self.training,
            "explainability": self.explainability,
        }
