"""Étape 1 — capture de paires stéréo (gauche + droite au même instant).

Touches dans la fenêtre :
  ESPACE  enregistre une paire (avec --robot : bloque d'abord le bras sur place)
  r       avec --robot : recoupe le couple pour déplacer le bras (TENIR LE BRAS)
  s       inverse gauche / droite (si les caméras sont dans le mauvais ordre)
  l       affiche / masque des lignes horizontales (contrôle de rectification)
  q / ESC quitte

Avec --robot (caméras montées sur le bras) : le couple est coupé au démarrage, tu places le
bras à la main ; ESPACE le bloque sans à-coup puis capture. Tant qu'il est bloqué, tu peux
déplacer la mire et capturer plusieurs paires.

Avec --robot --obs : le bras va à la pose d'observation automatique de 6_pick.py (même vue large
que le pipeline) et y reste bloqué ; ESPACE capture, entre deux paires on change les vis sur la
table (dataset de tas de vis, réglage de la séparation).

Images : <dossier>/left/left_0001.png et <dossier>/right/right_0001.png
(défaut : data/stereo/). Une paire n'est enregistrée que si la scène est immobile.

Exemples :
  python 1_capture.py                          caméras de config.yaml
  python 1_capture.py --left 0 --right 1
  python 1_capture.py --robot --out data/stereo_charuco
  python 1_capture.py --robot --obs --out data/screws/tas_dataset
"""

import argparse
import time

import cv2
import numpy as np

from lib import calib, cam, files, kin, robot


def cam_source(value: str):
    """Index OpenCV (« 2 ») ou chemin de périphérique (« /dev/v4l/by-path/... »)."""
    return int(value) if value.isdigit() else value


def next_index(left_dir) -> int:
    nums = [int(p.stem.split("_")[-1]) for p in left_dir.glob("left_*.png") if p.stem.split("_")[-1].isdigit()]
    return max(nums, default=0) + 1


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left", type=cam_source, default=None, help="index ou chemin de la caméra gauche (défaut : config)")
    ap.add_argument("--right", type=cam_source, default=None, help="index ou chemin de la caméra droite (défaut : config)")
    ap.add_argument("--out", default="data/stereo", help="dossier de sortie")
    ap.add_argument("--flush", type=int, default=3, help="images vidées du tampon avant chaque capture")
    ap.add_argument("--motion-thr", type=float, default=3.0,
                    help="refuse la paire si deux prises successives diffèrent de plus (niveaux de gris)")
    ap.add_argument("--robot", action="store_true", help="caméras sur le bras : couple coupé, ESPACE bloque le bras")
    ap.add_argument("--obs", action="store_true",
                    help="avec --robot : bras à la pose d'observation automatique de 6_pick.py, bloqué")
    ap.add_argument("--fake", action="store_true", help="avec --robot : bras simulé")
    ap.add_argument("--settle", type=float, default=0.8, help="attente après blocage du bras (s)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = files.load_config(args.config)

    out = files.resolve(args.out)
    left_dir, right_dir = out / "left", out / "right"
    left_dir.mkdir(parents=True, exist_ok=True)
    right_dir.mkdir(parents=True, exist_ok=True)
    print(f"Enregistrement dans : {out}")

    # caméras d'abord : si l'une ne s'ouvre pas, on s'arrête avant d'avoir coupé le couple du bras
    caps = cam.open_cams(cfg["camera"], args.left, args.right)
    grab = lambda flush=0: cam.grab_pair(caps, flush)  # noqa: E731

    bot = None
    held = False
    if args.robot and args.obs:
        # même calcul que 6_pick.py : la caméra gauche vise observation.target_xy depuis observation.distance
        rcfg = cfg["robot"]
        bot = robot.connect(rcfg, args.fake)
        ocfg = rcfg.get("observation", {})
        aim = np.array([*ocfg.get("target_xy", (0.056, -0.168)), float(rcfg.get("table_z", 0.046))])
        hint = np.array(ocfg.get("q_hint", (20.0, -40.0, 0.0, 95.0, 95.0)), float)
        q_obs = kin.look_at(bot["kin"], calib.load(cfg)["T_gripper_camL"], aim, float(ocfg.get("distance", 0.26)),
                            hint, z_min=bot["z_min"] + 0.05)
        robot.hold(bot)
        input(f"Le bras va à la pose d'observation {np.round(q_obs, 1)}. Mains hors de la table, Entrée...")
        robot.move_q(bot, q_obs, speed_deg_s=40.0, check=False, correct=False)
        held = True
        print("Bras bloqué à la pose d'observation : [ESPACE] capture, change les vis entre deux paires.")
    elif args.robot:
        bot = robot.connect(cfg["robot"], args.fake, with_kin=False)
        input("TENEZ LE BRAS : le couple va être coupé. Entrée pour commencer...")
        robot.release(bot)
    idx, show_lines, flash = next_index(left_dir), False, 0

    while True:
        try:
            img_l, img_r = grab()
        except RuntimeError as e:
            print(e)
            break
        prev = np.hstack([cv2.resize(img_l, (960, 540)), cv2.resize(img_r, (960, 540))])
        if show_lines:
            for y in range(30, 540, 45):
                cv2.line(prev, (0, y), (1919, y), (0, 255, 255), 1)
        cv2.putText(prev, "GAUCHE", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(prev, "DROITE", (972, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(prev, f"paires : {idx - 1}   [ESPACE] capture  [s] inverser  [l] lignes  [q] quitter",
                    (12, 525), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        if bot is not None:
            state = "BRAS BLOQUE ([r] relacher)" if held else "BRAS LIBRE ([espace] bloquer + capturer)"
            cv2.putText(prev, state, (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255) if held else (0, 255, 255), 2)
        if flash > 0:
            cv2.rectangle(prev, (0, 0), (1919, 539), (255, 255, 255), 12)
            flash -= 1
        cv2.imshow("Capture stereo", prev)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            if bot is not None and not held:
                robot.hold(bot)  # couple réactivé sans à-coup
                held = True
                time.sleep(args.settle)
            # l'image de l'aperçu peut dater de plusieurs images : on en prend une fraîche, scène immobile
            pair, why = cam.grab_still(grab, args.flush, args.motion_thr)
            if pair is None:
                print(f"Paire NON enregistrée : {why}. Ne plus bouger et recommencer.")
                continue
            cv2.imwrite(str(left_dir / f"left_{idx:04d}.png"), pair[0])
            cv2.imwrite(str(right_dir / f"right_{idx:04d}.png"), pair[1])
            print(f"Paire {idx:04d} enregistrée")
            idx, flash = idx + 1, 4
        elif key == ord("r") and held:
            robot.release(bot)
            held = False
            print("Couple coupé : bras libre.")
        elif key == ord("s"):
            caps.reverse()
            print("Gauche et droite inversées")
        elif key == ord("l"):
            show_lines = not show_lines

    cam.close_cams(caps)
    cv2.destroyAllWindows()
    if bot is not None:
        if not held:
            robot.hold(bot)
        rest = cfg["robot"].get("rest_pose")
        if args.obs and rest is not None:
            input("Retour à la pose de repos (le bras replié tient seul). Mains hors de la table, Entrée...")
            robot.move_q(bot, np.array(rest, float), speed_deg_s=40.0, check=False, correct=False)
        else:
            input("TENEZ LE BRAS : le couple va être coupé à la déconnexion. Entrée pour terminer...")
        robot.disconnect(bot)


if __name__ == "__main__":
    main()
