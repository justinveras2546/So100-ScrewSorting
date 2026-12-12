"""Télécharge les pièces 3D (STL) du bras dans urdf/assets, pour le visualiseur Rerun (--viz).

Sans elles le bras est dessiné en squelette. Les noms sont lus dans urdf/so100.urdf et les
fichiers viennent du dépôt officiel TheRobotStudio/SO-ARM100 (Simulation/SO101/assets, ~16 Mo).

  python tools/get_meshes.py
"""

import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "urdf" / "so100.urdf"
BASE_URL = "https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/main/Simulation/SO101/"


def main() -> None:
    names = sorted(set(re.findall(r'filename="(assets/[^"]+\.stl)"', URDF.read_text(encoding="utf-8"))))
    if not names:
        sys.exit(f"Aucun mesh référencé dans {URDF}")
    for name in names:
        dest = URDF.parent / name
        if dest.exists() and dest.stat().st_size > 0:
            print(f"  déjà là   {name}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        print(f"  télécharge {name}")
        with urllib.request.urlopen(BASE_URL + name, timeout=60) as r:
            data = r.read()
        dest.write_bytes(data)
    print(f"-> {len(names)} pièces dans {URDF.parent / 'assets'}")


if __name__ == "__main__":
    main()
