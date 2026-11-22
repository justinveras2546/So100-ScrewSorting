"""
Capture de paires stéréo (gauche + droite au même instant).

Touches dans la fenêtre :
  ESPACE  enregistre une paire (avec --robot : bloque d'abord le bras sur place)
  r       avec --robot : recoupe le couple pour déplacer le bras (TENIR LE BRAS)
  s       inverse gauche / droite (si les caméras sont dans le mauvais ordre)
  l       affiche / masque des lignes horizontales (contrôle de rectification)
  q / ESC quitte

Avec --robot (caméras montées sur le SO-100) : le couple est coupé au démarrage, tu
places le bras à la main ; ESPACE le bloque sans à-coup puis capture. Tant qu'il est
bloqué, tu peux déplacer la mire et capturer plusieurs paires.

Les images sont enregistrées dans :
  <dossier>/left/left_0001.png   et   <dossier>/right/right_0001.png
Par défaut, <dossier> = data/stereo/ du repo.

Usage :
  python scripts/stereo_capture.py                  # caméras gauche / droite de config/camera.yaml
  python scripts/stereo_capture.py --left 0 --right 1
  python capture_stereo.py --out "C:/chemin/vers/dossier"
  python scripts/stereo_capture.py --robot --out data/stereo_charuco   # caméras sur le bras
"""
import argparse
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

WIDTH, HEIGHT, FPS = 1920, 1080, 30


DEFAULT_OUT = Path(__file__).resolve().parents[1] / "data" / "stereo"


def open_cam(index: int | str) -> cv2.VideoCapture:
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
    if (w, h) != (WIDTH, HEIGHT):
        sys.exit(f"Caméra {index} : {w}x{h} au lieu de {WIDTH}x{HEIGHT}. La calibration n'est valable qu'à cette résolution.")
    return cap


def grab_pair(cams, flush: int = 0):
    """Vide `flush` images du tampon puis prend une paire (grab, grab, retrieve)."""
    for _ in range(flush):
        for c in cams:
            c.grab()
    if not (cams[0].grab() and cams[1].grab()):
        return None
    ok0, img_l = cams[0].retrieve()
    ok1, img_r = cams[1].retrieve()
    return (img_l, img_r) if ok0 and ok1 else None


def motion(a: np.ndarray, b: np.ndarray) -> float:
    """Différence moyenne (niveaux de gris, image réduite) entre deux images."""
    ga = cv2.cvtColor(cv2.resize(a, (480, 270)), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(b, (480, 270)), cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(ga, gb)))


def capture_still_pair(cams, flush: int, motion_thr: float):
    """Paire fraîche, prise deux fois de suite : refusée (None, raison) si la scène bouge."""
    first = grab_pair(cams, flush)
    second = grab_pair(cams)
    if first is None or second is None:
        return None, "lecture impossible"
    m = max(motion(first[0], second[0]), motion(first[1], second[1]))
    if m > motion_thr:
        return None, f"mouvement détecté ({m:.1f} > {motion_thr})"
    return second, ""


def cam_source(value: str) -> int | str:
    """Index OpenCV (« 2 ») ou chemin de périphérique (« /dev/v4l/by-path/... »)."""
    return int(value) if value.isdigit() else value


def next_index(left_dir: Path) -> int:
    nums = [int(p.stem.split("_")[-1]) for p in left_dir.glob("left_*.png") if p.stem.split("_")[-1].isdigit()]
    return max(nums, default=0) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--left", type=cam_source, default=None, help="index ou chemin de la caméra gauche (défaut : camera.yaml)")
    ap.add_argument("--right", type=cam_source, default=None, help="index ou chemin de la caméra droite (défaut : camera.yaml)")
    ap.add_argument("--out", type=str, default=None, help="dossier de sortie")
    ap.add_argument("--flush", type=int, default=3, help="images vidées du tampon avant chaque capture")
    ap.add_argument("--motion-thr", type=float, default=3.0,
                    help="refuse la paire si deux prises successives diffèrent de plus (niveaux de gris)")
    ap.add_argument("--robot", action="store_true", help="caméras sur le bras : couple coupé, ESPACE bloque le bras")
    ap.add_argument("--fake", action="store_true", help="avec --robot : bras simulé (FakeDriver)")
    ap.add_argument("--robot-config", default=None)
    ap.add_argument("--settle", type=float, default=0.8, help="attente après blocage du bras (s)")
    args = ap.parse_args()
    if args.left is None or args.right is None:
        import _bootstrap  # noqa: F401
        from sorting.config import load_camera_config

        ccfg = load_camera_config()
        args.left = ccfg["left"] if args.left is None else args.left
        args.right = ccfg["right"] if args.right is None else args.right

    out = Path(args.out) if args.out else DEFAULT_OUT
    left_dir, right_dir = out / "left", out / "right"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)
    print(f"Enregistrement dans : {out}")

    # caméras d'abord : si l'une ne s'ouvre pas, on s'arrête avant d'avoir coupé le couple du bras
    cams = [open_cam(args.left), open_cam(args.right)]

    ctrl = None
    if args.robot:
        import _bootstrap  # noqa: F401
        from sorting.app.setup import make_controller
        from sorting.config import load_robot_config

        ctrl = make_controller(load_robot_config(args.robot_config), args.fake, with_kinematics=False)
        ctrl.driver.connect()
        input("TENEZ LE BRAS : le couple va être coupé. Entrée pour commencer...")
        ctrl.release()
    held = False

    idx = next_index(left_dir)
    show_lines = False
    flash = 0

    while True:
        # grab() sur les deux puis retrieve() : les deux images sont prises au plus près du même instant
        pair = grab_pair(cams)
        if pair is None:
            print("Lecture impossible sur une des caméras.")
            break
        img_l, img_r = pair

        # aperçu
        prev = np.hstack([cv2.resize(img_l, (960, 540)), cv2.resize(img_r, (960, 540))])
        if show_lines:
            for y in range(30, 540, 45):
                cv2.line(prev, (0, y), (1919, y), (0, 255, 255), 1)
        cv2.putText(prev, "GAUCHE", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(prev, "DROITE", (972, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(prev, f"paires : {idx - 1}   [ESPACE] capture  [s] inverser  [l] lignes  [q] quitter",
                    (12, 525), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if ctrl is not None:
            state = "BRAS BLOQUE ([r] relacher)" if held else "BRAS LIBRE ([espace] bloquer + capturer)"
            cv2.putText(prev, state, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if held else (0, 255, 255), 2)
        if flash > 0:
            cv2.rectangle(prev, (0, 0), (1919, 539), (255, 255, 255), 12)
            flash -= 1
        cv2.imshow("Capture stereo", prev)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        elif key == ord(" "):
            if ctrl is not None and not held:
                ctrl.hold_current()  # couple réactivé sans à-coup
                held = True
                time.sleep(args.settle)
            # l'image de l'aperçu peut dater de plusieurs images : on en prend une fraîche, scène immobile
            pair, why = capture_still_pair(cams, args.flush, args.motion_thr)
            if pair is None:
                print(f"Paire NON enregistrée : {why}. Ne plus bouger et recommencer.")
                continue
            fl = left_dir / f"left_{idx:04d}.png"
            fr = right_dir / f"right_{idx:04d}.png"
            cv2.imwrite(str(fl), pair[0])
            cv2.imwrite(str(fr), pair[1])
            print(f"Paire {idx:04d} enregistrée")
            idx += 1
            flash = 4
        elif key == ord("r") and held:
            ctrl.release()
            held = False
            print("Couple coupé : bras libre.")
        elif key == ord("s"):
            cams.reverse()
            print("Gauche et droite inversées")
        elif key == ord("l"):
            show_lines = not show_lines

    for c in cams:
        c.release()
    cv2.destroyAllWindows()
    if ctrl is not None:
        if not held:
            ctrl.hold_current()
        # LeRobot coupe le couple à la déconnexion : le bras retombe
        input("TENEZ LE BRAS : le couple va être coupé à la déconnexion. Entrée pour terminer...")
        ctrl.driver.disconnect()


if __name__ == "__main__":
    main()