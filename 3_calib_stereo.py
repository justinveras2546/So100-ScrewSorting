"""Étape 3 — calibration stéréo (intrinsèques figés) et rectification.

Prérequis : calib/intrinsics_left.npz et calib/intrinsics_right.npz (2_calib_intrinsics.py).
Paires : <dir>/left/left_XXXX.png et <dir>/right/right_XXXX.png (1_capture.py).

Exemple :
  python 3_calib_stereo.py --pairs data/stereo

Sorties :
  calib/stereo.npz                       chargé au démarrage par les étapes suivantes
  outputs/calib/rectified_XXXX.png       paires rectifiées + lignes horizontales
Contrôles imprimés :
  - écart vertical |y_G - y_D| après rectification (doit être << 1 px)
  - erreur 3D sur les distances connues de la mire (mm)
  - baseline estimée (doit valoir ~50 mm : sinon la taille de case est fausse)
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from lib import calib, files

EXPECTED_BASELINE_MM = 50.0


def load_dir(folder):
    return ((str(p), cv2.imread(str(p))) for p in files.list_images(folder))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="data/stereo", help="dossier contenant left/ et right/")
    ap.add_argument("--alpha", type=float, default=0.0,
                    help="0 = ne garder que les pixels valides, 1 = garder toute l'image (balance en fisheye)")
    ap.add_argument("--reject-factor", type=float, default=2.5, help="rejet des paires dont |dy| > facteur x médiane")
    ap.add_argument("--min-pairs", type=int, default=15)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default=None, help="défaut : calib.stereo de la config")
    args = ap.parse_args()

    cfg = files.load_config(args.config)
    b = cfg["board"]
    left = files.load_npz(cfg["calib"]["intrinsics_left"])
    right = files.load_npz(cfg["calib"]["intrinsics_right"])
    print(f"Intrinsèques : G RMS {left['rms']:.3f} px, D RMS {right['rms']:.3f} px, modèle {left['model']}")

    root = files.resolve(args.pairs)
    print("Détection gauche :")
    vl, size_l = calib.detect_views(load_dir(root / "left"), b, verbose=False)
    print("Détection droite :")
    vr, size_r = calib.detect_views(load_dir(root / "right"), b, verbose=False)
    if size_l != left["size"] or size_r != right["size"]:
        raise SystemExit(f"Résolution des paires {size_l}/{size_r} != calibration {left['size']}")
    pairs = calib.match_stereo_views(vl, vr)
    print(f"{len(vl)} vues G, {len(vr)} vues D, {len(pairs)} paires avec la mire dans les deux images")

    # calibration + rejet itératif des paires aberrantes (critère : écart vertical rectifié)
    while True:
        cal = calib.stereo_calibrate(pairs, left, right, alpha=args.alpha)
        dy = calib.rectification_errors(cal, pairs)
        worst = int(np.argmax(dy))
        thr = max(args.reject_factor * float(np.median(dy)), 0.3)
        if dy[worst] <= thr or len(pairs) - 1 < args.min_pairs:
            break
        print(f"  rejet paire {Path(pairs[worst][0]['name']).stem} : |dy| = {dy[worst]:.2f} px > {thr:.2f} px")
        pairs.pop(worst)

    m_err = calib.metric_errors(cal, pairs) * 1000
    print("\nPar paire : |dy| rectifié (px), erreur 3D distances (mm)")
    for (l, _), d, m in zip(pairs, dy, m_err):
        print(f"  {Path(l['name']).stem:>12s}  {d:6.3f}  {m:6.3f}")
    print()
    print(calib.summary(cal))
    print(f"|dy| moyen        : {dy.mean():.3f} px (max {dy.max():.3f})")
    print(f"erreur 3D         : {np.sqrt(np.mean(m_err ** 2)):.3f} mm RMS sur les distances de la mire")

    bl = calib.baseline(cal) * 1000
    if abs(bl - EXPECTED_BASELINE_MM) > 5:
        print(f"ATTENTION : baseline {bl:.1f} mm au lieu de ~{EXPECTED_BASELINE_MM:.0f} mm. Taille de case réelle "
              f"probable : {b['square_size'] * EXPECTED_BASELINE_MM / bl * 1000:.2f} mm "
              f"(config.yaml dit {b['square_size'] * 1000:.2f} mm) -> mesurer la mire et relancer.")

    out = files.resolve(args.out or cfg["calib"]["stereo"])
    calib.save_stereo(out, cal)
    print(f"-> {out}")

    # contrôle visuel : quelques paires rectifiées avec des lignes horizontales
    report = files.resolve("outputs/calib")
    report.mkdir(parents=True, exist_ok=True)
    for l, r in pairs[:: max(1, len(pairs) // 4)][:4]:
        rl, rr = calib.rectify(cal, cv2.imread(l["name"]), cv2.imread(r["name"]))
        vis = np.hstack([rl, rr])
        for y in range(0, vis.shape[0], 40):
            cv2.line(vis, (0, y), (vis.shape[1], y), (0, 255, 255), 1)
        cv2.imwrite(str(report / f"rectified_{Path(l['name']).stem.split('_')[-1]}.png"),
                    cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2)))
    print(f"Paires rectifiées dans {report}")


if __name__ == "__main__":
    main()
