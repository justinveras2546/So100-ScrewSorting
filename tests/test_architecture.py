"""Vérifie les dépendances à sens unique entre sous-paquets."""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src" / "sorting"
FORBIDDEN = {
    "vision": ["sorting.robot", "sorting.app", "lerobot"],
    "robot": ["sorting.vision", "sorting.app"],
    "geometry": ["sorting.vision", "sorting.robot", "sorting.app", "lerobot"],
}


def imports(path: Path) -> set[str]:
    return set(re.findall(r"^\s*(?:from|import)\s+([\w.]+)", path.read_text(), re.M))


def test_layering():
    for pkg, banned in FORBIDDEN.items():
        for f in (SRC / pkg).rglob("*.py"):
            bad = [m for m in imports(f) if any(m == b or m.startswith(b + ".") for b in banned)]
            assert not bad, f"{f.relative_to(SRC)} importe {bad}"


def test_only_driver_imports_lerobot():
    users = [f.relative_to(SRC).as_posix() for f in SRC.rglob("*.py") if any(m.startswith("lerobot") for m in imports(f))]
    assert users == ["robot/driver.py"]
