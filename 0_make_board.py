"""Étape 0 — mire de calibration à imprimer à l'échelle 1:1 sur une page A4 (paysage par défaut).

Les paramètres viennent de la section `board` de config.yaml ; chaque option les remplace.
Types de mire : ceux de lib/board.py (chessboard, charuco).

Exemples :
  python 0_make_board.py
  python 0_make_board.py --type charuco --cols 11 --rows 8 --square 0.022 --marker 0.016
  python 0_make_board.py --type chessboard --cols 9 --rows 6 --square 0.025

Sorties :
  outputs/boards/<type>_<cols>x<rows>.pdf   à imprimer (taille réelle, PAS « ajuster à la page »)
  outputs/boards/<type>_<cols>x<rows>.png   même page en PNG (avec la résolution en métadonnée)

Après impression : coller la feuille sur un support rigide et plat, MESURER au pied à
coulisse la taille d'une case (et d'un marqueur), puis reporter les mesures dans config.yaml.
"""

import argparse

import cv2
import numpy as np

from lib import board, files

A4_MM = (297.0, 210.0)  # paysage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--type", choices=list(board.BOARDS), default=None)
    ap.add_argument("--cols", type=int, default=None, help="charuco : CASES en largeur ; damier : coins intérieurs")
    ap.add_argument("--rows", type=int, default=None)
    ap.add_argument("--square", type=float, default=None, help="taille d'une case (m)")
    ap.add_argument("--marker", type=float, default=None, help="charuco : taille d'un marqueur ArUco (m)")
    ap.add_argument("--dictionary", default=None, help="charuco : ex. DICT_5X5_100")
    ap.add_argument("--dpi", type=int, default=600, help="résolution d'impression")
    ap.add_argument("--portrait", action="store_true", help="A4 portrait au lieu de paysage")
    ap.add_argument("--margin-mm", type=float, default=10.0, help="marge blanche minimale autour de la mire")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="outputs/boards", help="dossier de sortie")
    args = ap.parse_args()

    b = dict(files.load_config(args.config)["board"])
    for key, val in (("type", args.type), ("cols", args.cols), ("rows", args.rows), ("square_size", args.square),
                     ("marker_size", args.marker), ("dictionary", args.dictionary)):
        if val is not None:
            b[key] = val
    if b["type"] == "charuco" and b["marker_size"] >= b["square_size"]:
        raise SystemExit("Le marqueur doit être plus petit que la case (typiquement 70-80 %)")

    # Mire rendue au pixel près, puis centrée sur une page blanche de la taille exacte de l'A4
    px_per_m = args.dpi / 0.0254
    img = board.image(b, px_per_m)
    page_mm = A4_MM[::-1] if args.portrait else A4_MM
    board_mm = (img.shape[1] / px_per_m * 1000, img.shape[0] / px_per_m * 1000)
    if any(bm + 2 * args.margin_mm > pg for bm, pg in zip(board_mm, page_mm)):
        raise SystemExit(f"Mire {board_mm[0]:.0f} x {board_mm[1]:.0f} mm trop grande pour l'A4 "
                         f"{page_mm[0]:.0f} x {page_mm[1]:.0f} mm avec {args.margin_mm:.0f} mm de marge "
                         "(réduire --square ou le nombre de cases, ou --portrait)")
    page = np.full((round(page_mm[1] / 25.4 * args.dpi), round(page_mm[0] / 25.4 * args.dpi)), 255, np.uint8)
    y0, x0 = (page.shape[0] - img.shape[0]) // 2, (page.shape[1] - img.shape[1]) // 2
    page[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    legend = f"{b['type']} {b['cols']}x{b['rows']}  case {b['square_size'] * 1000:.1f} mm"
    if b["type"] == "charuco":
        legend += f"  marqueur {b['marker_size'] * 1000:.1f} mm  {b['dictionary']}"
    cv2.putText(page, legend + "  - imprimer a 100 %", (x0, page.shape[0] - round(4 / 25.4 * args.dpi)),
                cv2.FONT_HERSHEY_SIMPLEX, args.dpi / 600, 0, max(1, args.dpi // 300))

    # Contrôle : la mire générée doit être détectée en entier
    det = board.detect(page, b)
    n_corners = len(board.object_points(b))
    if det is None or len(det[0]) != n_corners:
        raise SystemExit(f"Contrôle échoué : {0 if det is None else len(det[0])}/{n_corners} coins détectés")

    out = files.resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{b['type']}_{b['cols']}x{b['rows']}"
    try:
        from PIL import Image

        pil = Image.fromarray(page)
        pil.save(f"{stem}.png", dpi=(args.dpi, args.dpi))
        pil.save(f"{stem}.pdf", resolution=args.dpi)
        written = [f"{stem}.pdf", f"{stem}.png"]
    except ImportError:
        cv2.imwrite(f"{stem}.png", page)
        written = [f"{stem}.png  (Pillow absent : pas de PDF, imprimer à {args.dpi} dpi)"]

    print(f"Mire {board_mm[0]:.0f} x {board_mm[1]:.0f} mm sur A4 {page_mm[0]:.0f} x {page_mm[1]:.0f} mm, "
          f"{n_corners} coins détectés au contrôle")
    for f in written:
        print(f"-> {f}")
    print("\nÀ reporter dans config.yaml (puis MESURER après impression et corriger) :")
    print("board:\n" + "".join(f"  {k}: {v}\n" for k, v in b.items()))


if __name__ == "__main__":
    main()
