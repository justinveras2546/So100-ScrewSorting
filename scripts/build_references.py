#!/usr/bin/env python
"""Construit data/references/<classe>/ : capture d'images d'un objet, recadrées à la souris.

Exemple : python scripts/build_references.py cube -n 5
Option --check : affiche le nombre de points SIFT par référence existante.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from sorting.config import PROJECT_ROOT, load_camera_config
from sorting.vision.camera import Camera
from sorting.vision.recognition import ReferenceDB

REF_DIR = PROJECT_ROOT / "data" / "references"


def check(root: Path) -> None:
    db = ReferenceDB()
    for cls_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        for img_path in sorted(cls_dir.glob("*.png")):
            n = db.add(cls_dir.name, cv2.imread(str(img_path)))
            print(f"{cls_dir.name}/{img_path.name}: {n} points SIFT")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cls", nargs="?", help="nom de la classe")
    ap.add_argument("-n", type=int, default=3, help="nombre d'images")
    ap.add_argument("--camera-config", default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    if args.check:
        check(REF_DIR)
        return
    if not args.cls:
        ap.error("classe requise")
    out = REF_DIR / args.cls
    out.mkdir(parents=True, exist_ok=True)
    start = len(list(out.glob("*.png")))
    with Camera.from_config(load_camera_config(args.camera_config)) as cam:
        for i in range(args.n):
            while True:
                img = cam.grab(flush=0)
                cv2.imshow("reference", img)
                if cv2.waitKey(1) & 0xFF == ord(" "):
                    break
            x, y, w, h = cv2.selectROI("reference", img)
            crop = img[y : y + h, x : x + w] if w and h else img
            path = out / f"{start + i:03d}.png"
            cv2.imwrite(str(path), crop)
            print(f"-> {path}")
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
