"""Chargement des fichiers YAML de configuration."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Lit un fichier YAML et renvoie un dict (vide si le fichier est vide)."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def resolve(path: str | Path) -> Path:
    """Résout un chemin relatif par rapport à la racine du projet."""
    p = Path(path)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_robot_config(path: str | Path | None = None) -> dict[str, Any]:
    """Charge config/robot.yaml (ou le chemin donné)."""
    return load_yaml(path or CONFIG_DIR / "robot.yaml")


def load_camera_config(path: str | Path | None = None) -> dict[str, Any]:
    """Charge config/camera.yaml (ou le chemin donné)."""
    return load_yaml(path or CONFIG_DIR / "camera.yaml")


def load_slam_config(path: str | Path | None = None) -> dict[str, Any]:
    """Charge config/slam.yaml (ou le chemin donné)."""
    return load_yaml(path or CONFIG_DIR / "slam.yaml")
