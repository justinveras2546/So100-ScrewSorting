"""Téléchargement explicite, une seule fois, du modèle DINOv2 ; la reconnaissance ne télécharge jamais.

  python tools/download_object_encoder.py
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lance depuis tools/ : rend lib/ importable

from lib import files  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=None, help="modèle DINOv2 (défaut : objects.model)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    ocfg = files.load_config(args.config).get("objects") or {}
    args.model = args.model or ocfg.get("model", "facebook/dinov2-small")
    from transformers import AutoImageProcessor, AutoModel

    AutoImageProcessor.from_pretrained(args.model)
    AutoModel.from_pretrained(args.model)
    print(f"{args.model} en cache : 7_sort_objects.py peut apprendre et reconnaître des objets hors ligne.")


if __name__ == "__main__":
    main()
