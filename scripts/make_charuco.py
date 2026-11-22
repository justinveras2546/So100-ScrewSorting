#!/usr/bin/env python
"""Génère une mire ChArUco à imprimer à l'échelle 1:1 sur une page A4 (paysage par défaut).

Les paramètres viennent de la section `board` de camera.yaml si elle est de type
charuco, sinon des valeurs par défaut ci-dessous ; chaque option les remplace.

Exemples :
  python scripts/make_charuco.py
  python scripts/make_charuco.py --cols 11 --rows 8 --square 0.022 --marker 0.016

Sorties :
  outputs/charuco/charuco_<cols>x<rows>.pdf   à imprimer (taille réelle, PAS « ajuster à la page »)
  outputs/charuco/charuco_<cols>x<rows>.png   même page en PNG (avec la résolution en métadonnée)

Après impression : coller la feuille sur un support rigide et plat, MESURER au pied à
coulisse la taille d'une case et d'un marqueur, puis reporter les mesures dans camera.yaml.
"""

from __future__ import annotations

import argparse

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from sorting.config import load_camera_config, resolve
from sorting.vision.calibration import Board

A4_MM = (297.0, 210.0)  # paysage
DEFAULTS = {"cols": 9, "rows": 6, "square_size": 0.028, "marker_size": 0.021, "dictionary": "DICT_5X5_100"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cols", type=int, default=None, help="nombre de CASES en largeur")
    ap.add_argument("--rows", type=int, default=None, help="nombre de CASES en hauteur")
    ap.add_argument("--square", type=float, default=None, help="taille d'une case (m)")
    ap.add_argument("--marker", type=float, default=None, help="taille d'un marqueur ArUco (m)")
    ap.add_argument("--dictionary", default=None, help="ex. DICT_5X5_100")
    ap.add_argument("--dpi", type=int, default=600, help="résolution d'impression")
    ap.add_argument("--portrait", action="store_true", help="A4 portrait au lieu de paysage")
    ap.add_argument("--margin-mm", type=float, default=10.0, help="marge blanche minimale autour de la mire")
    ap.add_argument("--camera-config", default=None)
    ap.add_argument("--out", default="outputs/charuco", help="dossier de sortie")
    args = ap.parse_args()

    cfg = load_camera_config(args.camera_config).get("board", {})
    p = {k: cfg[k] for k in DEFAULTS if cfg.get("type") == "charuco" and k in cfg}
    p = {**DEFAULTS, **p}
    for key, val in (("cols", args.cols), ("rows", args.rows), ("square_size", args.square),
                     ("marker_size", args.marker), ("dictionary", args.dictionary)):
        if val is not None:
            p[key] = val
    if p["marker_size"] >= p["square_size"]:
        raise SystemExit("Le marqueur doit être plus petit que la case (typiquement 70-80 %)")
    board = Board(type="charuco", **p)

    page_mm = A4_MM[::-1] if args.portrait else A4_MM
    board_mm = (board.cols * board.square_size * 1000, board.rows * board.square_size * 1000)
    if any(b + 2 * args.margin_mm > pg for b, pg in zip(board_mm, page_mm)):
        raise SystemExit(f"Mire {board_mm[0]:.0f} x {board_mm[1]:.0f} mm trop grande pour l'A4 "
                         f"{page_mm[0]:.0f} x {page_mm[1]:.0f} mm avec {args.margin_mm:.0f} mm de marge "
                         "(réduire --square/--marker ou le nombre de cases, ou --portrait)")

    # Mire rendue au pixel près, puis centrée sur une page blanche de la taille exacte de l'A4
    px_per_m = args.dpi / 0.0254
    img = board.charuco_image(px_per_m)
    page = np.full((round(page_mm[1] / 25.4 * args.dpi), round(page_mm[0] / 25.4 * args.dpi)), 255, np.uint8)
    y0, x0 = (page.shape[0] - img.shape[0]) // 2, (page.shape[1] - img.shape[1]) // 2
    page[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    legend = (f"ChArUco {board.cols}x{board.rows} cases  case {board.square_size * 1000:.1f} mm  "
              f"marqueur {board.marker_size * 1000:.1f} mm  {board.dictionary}  - imprimer a 100 %")
    cv2.putText(page, legend, (x0, page.shape[0] - round(4 / 25.4 * args.dpi)), cv2.FONT_HERSHEY_SIMPLEX,
                args.dpi / 600, 0, max(1, args.dpi // 300))

    # Contrôle : la mire générée doit être détectée en entier
    det = board.detect(page)
    n_corners = (board.cols - 1) * (board.rows - 1)
    if det is None or len(det[0]) != n_corners:
        raise SystemExit(f"Contrôle échoué : {0 if det is None else len(det[0])}/{n_corners} coins détectés")

    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"charuco_{board.cols}x{board.rows}"
    try:
        from PIL import Image

        pil = Image.fromarray(page)
        pil.save(f"{stem}.png", dpi=(args.dpi, args.dpi))
        pil.save(f"{stem}.pdf", resolution=args.dpi)
        files = [f"{stem}.pdf", f"{stem}.png"]
    except ImportError:
        cv2.imwrite(f"{stem}.png", page)
        files = [f"{stem}.png  (Pillow absent : pas de PDF, imprimer à {args.dpi} dpi)"]

    print(f"Mire {board_mm[0]:.0f} x {board_mm[1]:.0f} mm sur A4 {page_mm[0]:.0f} x {page_mm[1]:.0f} mm, "
          f"{n_corners} coins détectés au contrôle")
    for f in files:
        print(f"-> {f}")
    print("\nÀ reporter dans camera.yaml (puis MESURER après impression et corriger) :")
    print(f"board:\n  type: charuco\n  cols: {board.cols}\n  rows: {board.rows}\n"
          f"  square_size: {board.square_size}\n  marker_size: {board.marker_size}\n  dictionary: {board.dictionary}")


if __name__ == "__main__":
    main()
