"""Chargement du paramétrage (config/fraudlens.yaml)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT / "config" / "fraudlens.yaml"


def load_config(path: Path | None = None) -> dict[str, Any]:
    with open(path or CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if os.environ.get("FRAUDLENS_DB"):
        cfg["base"] = os.environ["FRAUDLENS_DB"]
    return cfg


def path(rel: str | Path) -> Path:
    """Chemin absolu à partir d'un chemin relatif à la racine du dépôt."""
    p = Path(rel)
    return p if p.is_absolute() else ROOT / p
