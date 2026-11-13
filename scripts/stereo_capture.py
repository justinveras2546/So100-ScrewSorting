"""
Capture de paires stéréo (gauche + droite au même instant).

Touches dans la fenêtre :
  ESPACE  enregistre une paire
  s       inverse gauche / droite (si les caméras sont dans le mauvais ordre)
  l       affiche / masque des lignes horizontales (contrôle de rectification)
  q / ESC quitte

Les images sont enregistrées dans :
  <dossier>/left/left_0001.png   et   <dossier>/right/right_0001.png
Par défaut, <dossier> = data/stereo/ du repo.

Usage :
  python scripts/stereo_capture.py                  # gauche = index 2, droite = index 0 (index 1 = cam intégrée)
  python scripts/stereo_capture.py --left 0 --right 1
  python capture_stereo.py --out "C:/chemin/vers/dossier"
"""
import argparse
import platform
import sys
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 1920, 1080, 30


DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "stereo"


def open_cam(index: int) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)  # repli sur le backend par défaut
    if not cap.isOpened():
        sys.exit(f"Impossible d'ouvrir la caméra {index}.")
    # MJPEG obligatoire pour faire passer deux flux 1080p sur l'USB 2.0
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Caméra {index} : {w}x{h}")
    return cap


def next_index(left_dir: Path) -> int:
    nums = [int(p.stem.split("_")[-1]) for p in left_dir.glob("left_*.png") if p.stem.split("_")[-1].isdigit()]
    return max(nums, default=0) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", type=int, default=2, help="index de la caméra gauche")
    ap.add_argument("--right", type=int, default=0, help="index de la caméra droite (1 = caméra intégrée du PC)")
    ap.add_argument("--out", type=str, default=None, help="dossier de sortie")
    args = ap.parse_args()

    out = Path(args.out) if args.out else DEFAULT_OUT
    left_dir, right_dir = out / "left", out / "right"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)
    print(f"Enregistrement dans : {out}")

    cams = [open_cam(args.left), open_cam(args.right)]
    idx = next_index(left_dir)
    show_lines = False
    flash = 0

    while True:
        # grab() sur les deux puis retrieve() : les deux images sont prises au plus près du même instant
        ok0, ok1 = cams[0].grab(), cams[1].grab()
        if not (ok0 and ok1):
            print("Lecture impossible sur une des caméras.")
            break
        _, img_l = cams[0].retrieve()
        _, img_r = cams[1].retrieve()

        # aperçu
        prev = np.hstack([cv2.resize(img_l, (960, 540)), cv2.resize(img_r, (960, 540))])
        if show_lines:
            for y in range(30, 540, 45):
                cv2.line(prev, (0, y), (1919, y), (0, 255, 255), 1)
        cv2.putText(prev, "GAUCHE", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(prev, "DROITE", (972, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(prev, f"paires : {idx - 1}   [ESPACE] capture  [s] inverser  [l] lignes  [q] quitter",
                    (12, 525), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if flash > 0:
            cv2.rectangle(prev, (0, 0), (1919, 539), (255, 255, 255), 12)
            flash -= 1
        cv2.imshow("Capture stereo", prev)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            fl = left_dir / f"left_{idx:04d}.png"
            fr = right_dir / f"right_{idx:04d}.png"
            cv2.imwrite(str(fl), img_l)
            cv2.imwrite(str(fr), img_r)
            print(f"Paire {idx:04d} enregistrée")
            idx += 1
            flash = 4
        elif key == ord("s"):
            cams.reverse()
            print("Gauche et droite inversées")
        elif key == ord("l"):
            show_lines = not show_lines

    for c in cams:
        c.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()