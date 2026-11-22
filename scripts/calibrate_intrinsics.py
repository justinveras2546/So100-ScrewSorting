#!/usr/bin/env python
"""Étape 4.1 — calibration intrinsèque d'UNE caméra (méthode de Zhang ou modèle fisheye).

Exemples :
  python scripts/calibrate_intrinsics.py --cam left  --images "data/stereo/left/*.png" "data/stereo/cam_gauche_alone/*.jpg"
  python scripts/calibrate_intrinsics.py --cam right --images "data/stereo/right/*.png" "data/stereo/cam_droite_alone/*.jpg"
  python scripts/calibrate_intrinsics.py --cam left --model pinhole --rational ...

Sorties :
  config/calib/intrinsics_<cam>.npz           K, D, RMS, erreurs par vue
  outputs/calib/<cam>_coverage.png            tous les coins détectés (zones vides = mal couvertes)
  outputs/calib/<cam>_undistort.png           image redressée (les droites doivent être droites)
Objectif : RMS < 0,5 px (idéalement ~0,3 px).
"""

from __future__ import annotations

import argparse
import glob

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from sorting.config import PROJECT_ROOT, load_camera_config, resolve
from sorting.vision.calibration import (Board, calibrate_mono, coverage, coverage_image, detect_views,
                                        undistort_image)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", choices=["left", "right"], required=True)
    ap.add_argument("--images", nargs="+", required=True, help="un ou plusieurs motifs glob")
    ap.add_argument("--model", choices=["pinhole", "fisheye"], default=None, help="défaut : camera.yaml")
    ap.add_argument("--rational", action="store_true", help="pinhole : modèle rationnel (k1..k6), utile en grand-angle")
    ap.add_argument("--reject-factor", type=float, default=2.0, help="rejet si erreur > facteur x médiane")
    ap.add_argument("--min-views", type=int, default=15)
    ap.add_argument("--camera-config", default=None)
    ap.add_argument("--out", default=None, help="défaut : intrinsics_<cam> de camera.yaml")
    args = ap.parse_args()

    cfg = load_camera_config(args.camera_config)
    model = args.model or cfg.get("model", "pinhole")
    board = Board(**cfg["board"])
    paths = sorted({p for pattern in args.images for p in glob.glob(str(resolve(pattern)))})
    if not paths:
        raise SystemExit(f"Aucune image pour {args.images}")
    print(f"{len(paths)} images, mire {board.type} {board.cols}x{board.rows}, modèle {model}")

    views, size = detect_views(((p, cv2.imread(p)) for p in paths), board)
    print(f"Mire détectée dans {len(views)}/{len(paths)} images ({size[0]}x{size[1]})")

    calib = calibrate_mono(views, size, model, rational=args.rational,
                           reject_factor=args.reject_factor, min_views=args.min_views)
    kept = [v for v in views if v.name in set(calib.view_names)]

    print("\nErreur de reprojection par vue (px) :")
    for name, e in sorted(zip(calib.view_names, calib.view_errors), key=lambda x: -x[1]):
        print(f"  {e:6.3f}  {name}")
    cov, occ = coverage(kept, size)
    print(f"\nRMS = {calib.rms:.3f} px sur {len(kept)} vues ({len(calib.rejected)} rejetées)")
    print(f"Couverture de l'image (grille 8x6) : {cov * 100:.0f} %")
    print("  " + "\n  ".join("".join("#" if c else "." for c in row) for row in occ))
    print(f"K =\n{np.round(calib.K, 2)}\nD = {np.round(calib.D.ravel(), 5)}")
    if calib.rms > 0.5:
        print("ATTENTION : RMS > 0,5 px (mire pas plane ? flou ? mauvais modèle ? taille de case ?)")
    if cov < 0.7:
        print("ATTENTION : coins et bords de l'image mal couverts -> distorsion mal estimée aux bords")

    out = resolve(args.out or cfg[f"intrinsics_{args.cam}"])
    calib.save(out)
    print(f"-> {out}")

    report = PROJECT_ROOT / "outputs" / "calib"
    report.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(report / f"{args.cam}_coverage.png"), coverage_image(kept, size))
    sample = cv2.imread(kept[0].name)
    und = undistort_image(sample, calib.K, calib.D, model)
    cv2.imwrite(str(report / f"{args.cam}_undistort.png"),
                np.hstack([cv2.resize(sample, (960, 540)), cv2.resize(und, (960, 540))]))
    print(f"Contrôles visuels dans {report}")


if __name__ == "__main__":
    main()
