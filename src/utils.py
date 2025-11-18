from __future__ import annotations

import json
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

from rich.console import Console

console = Console()


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


@contextmanager
def log_section(title: str):
    console.rule(f"[bold cyan]{title}")
    start = time.time()
    try:
        yield
    finally:
        elapsed = time.time() - start
        console.log(f"Completed {title} in {elapsed:.2f}s")


@dataclass
class MetricStore:
    path: Path

    def save(self, payload: Dict[str, Any]) -> None:
        ensure_dir(self.path.parent)
        if self.path.exists():
            with self.path.open("r", encoding="utf-8") as fp:
                current = json.load(fp)
        else:
            current = {}
        current.update(payload)
        with self.path.open("w", encoding="utf-8") as fp:
            json.dump(current, fp, indent=2)
        console.log(f"Saved metrics to {self.path}")


def timestamp_name(prefix: str) -> str:
    return f"{prefix}_{int(time.time())}"
