"""Étape 2 — calibration intrinsèque d'UNE caméra.

Modèles (camera.model de config.yaml, ou --model) : ceux de lib/calib.py (pinhole, rational,
fisheye). Mire : section `board` de config.yaml (chessboard ou charuco).

Exemples :
  python 2_calib_intrinsics.py --cam left  --images "data/stereo/left/*.png" "data/stereo/cam_gauche_alone/*.jpg"
  python 2_calib_intrinsics.py --cam right --images "data/stereo/right/*.png" "data/stereo/cam_droite_alone/*.jpg"
  python 2_calib_intrinsics.py --cam left --model rational --images ...

Sorties :
  calib/intrinsics_<cam>.npz            K, D, RMS, erreurs par vue
  outputs/calib/<cam>_coverage.png      tous les coins détectés (zones vides = mal couvertes)
  outputs/calib/<cam>_undistort.png     image redressée (les droites doivent être droites)
Objectif : RMS < 0,5 px (idéalement ~0,3 px).
"""

import argparse
import glob

import cv2
import numpy as np

from lib import calib, files


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cam", choices=["left", "right"], required=True)
    ap.add_argument("--images", nargs="+", required=True, help="un ou plusieurs motifs glob")
    ap.add_argument("--model", choices=list(calib.MODELS), default=None, help="défaut : camera.model de la config")
    ap.add_argument("--rational", action="store_true", help="raccourci pour --model rational")
    ap.add_argument("--reject-factor", type=float, default=2.0, help="rejet si erreur > facteur x médiane")
    ap.add_argument("--min-views", type=int, default=15)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="défaut : calib.intrinsics_<cam> de la config")
    args = ap.parse_args()

    cfg = files.load_config(args.config)
    model = "rational" if args.rational else args.model or cfg["camera"].get("model", "pinhole")
    b = cfg["board"]
    paths = sorted({p for pattern in args.images for p in glob.glob(str(files.resolve(pattern)))})
    if not paths:
        raise SystemExit(f"Aucune image pour {args.images}")
    print(f"{len(paths)} images, mire {b['type']} {b['cols']}x{b['rows']}, modèle {model}")

    views, size = calib.detect_views(((p, cv2.imread(p)) for p in paths), b)
    print(f"Mire détectée dans {len(views)}/{len(paths)} images ({size[0]}x{size[1]})")

    mono = calib.calibrate_mono(views, size, model, reject_factor=args.reject_factor, min_views=args.min_views)
    kept = [v for v in views if v["name"] in set(mono["view_names"])]

    print("\nErreur de reprojection par vue (px) :")
    for name, e in sorted(zip(mono["view_names"], mono["view_errors"]), key=lambda x: -x[1]):
        print(f"  {e:6.3f}  {name}")
    cov, occ = calib.coverage(kept, size)
    print(f"\nRMS = {mono['rms']:.3f} px sur {len(kept)} vues ({len(mono['rejected'])} rejetées)")
    print(f"Couverture de l'image (grille 8x6) : {cov * 100:.0f} %")
    print("  " + "\n  ".join("".join("#" if c else "." for c in row) for row in occ))
    print(f"K =\n{np.round(mono['K'], 2)}\nD = {np.round(mono['D'].ravel(), 5)}")
    if mono["rms"] > 0.5:
        print("ATTENTION : RMS > 0,5 px (mire pas plane ? flou ? mauvais modèle ? taille de case ?)")
    if cov < 0.7:
        print("ATTENTION : coins et bords de l'image mal couverts -> distorsion mal estimée aux bords")

    out = files.resolve(args.out or cfg["calib"][f"intrinsics_{args.cam}"])
    calib.save_mono(out, mono)
    print(f"-> {out}")

    report = files.resolve("outputs/calib")
    report.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(report / f"{args.cam}_coverage.png"), calib.coverage_image(kept, size))
    sample = cv2.imread(kept[0]["name"])
    und = calib.undistort_image(sample, mono["K"], mono["D"], model)
    cv2.imwrite(str(report / f"{args.cam}_undistort.png"),
                np.hstack([cv2.resize(sample, (960, 540)), cv2.resize(und, (960, 540))]))
    print(f"Contrôles visuels dans {report}")


if __name__ == "__main__":
    main()
