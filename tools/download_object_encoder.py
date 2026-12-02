"""Téléchargement explicite, une seule fois, du modèle DINOv2 ; la reconnaissance ne télécharge jamais.

  python tools/download_object_encoder.py
"""

import argparse


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="facebook/dinov2-small")
    args = ap.parse_args()
    from transformers import AutoImageProcessor, AutoModel

    AutoImageProcessor.from_pretrained(args.model)
    AutoModel.from_pretrained(args.model)
    print(f"{args.model} en cache : 7_sort_objects.py peut apprendre et reconnaître des objets hors ligne.")


if __name__ == "__main__":
    main()
