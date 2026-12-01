"""Chemins, configuration, fichiers .npz et journaux."""

import datetime as dt
import json
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


def resolve(path) -> Path:
    """Chemin relatif -> chemin depuis la racine du projet."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_config(path=None) -> dict:
    """Lit config.yaml (ou le fichier donné)."""
    with open(resolve(path or "config.yaml"), encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_npz(path, **arrays) -> None:
    path = resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)


def load_npz(path) -> dict:
    """Lit un .npz en dict ; les scalaires redeviennent des float / str, `size` un tuple."""
    d = dict(np.load(resolve(path), allow_pickle=False))
    for k, v in d.items():
        if v.ndim == 0:
            d[k] = v.item()
    if "size" in d:
        d["size"] = tuple(int(v) for v in d["size"])
    return d


def list_images(folder) -> list[Path]:
    folder = resolve(folder)
    return sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))


def list_pairs(folder) -> tuple[list[Path], list[Path]]:
    """Paires <dossier>/left/* et <dossier>/right/*, dans l'ordre des noms."""
    folder = resolve(folder)
    left, right = list_images(folder / "left"), list_images(folder / "right")
    if not left or len(left) != len(right):
        raise FileNotFoundError(f"Paires introuvables ou incomplètes dans {folder}")
    return left, right


def stamp() -> str:
    return dt.datetime.now().strftime("%Y%m%d_%H%M%S")


def new_session(base) -> Path:
    """Nouveau dossier daté <base>/<date>/ avec left/ et right/."""
    d = resolve(base) / stamp()
    (d / "left").mkdir(parents=True)
    (d / "right").mkdir()
    return d


def append_jsonl(path, record: dict) -> None:
    """Ajoute une ligne JSON (les tableaux numpy sont convertis en listes)."""
    path = resolve(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False, default=lambda o: np.asarray(o).tolist()) + "\n")
