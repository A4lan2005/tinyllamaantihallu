"""Load config.yaml from project root."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_CONFIG = _ROOT / "config.yaml"


def load_config(path: Path | str | None = None) -> dict[str, Any]:
    p = Path(path or os.environ.get("PIPELINE_CONFIG", _DEFAULT_CONFIG))
    if not p.is_file():
        return {}
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def project_root() -> Path:
    return _ROOT
