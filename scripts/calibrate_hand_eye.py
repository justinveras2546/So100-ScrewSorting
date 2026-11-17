#!/usr/bin/env python
"""Étape 4.3 — calibration main-oeil (eye-in-hand) : pilotage du SO-100 + cv2.calibrateHandEye.

Mire FIXE sur la table pendant toute la session. Caméra de référence : la GAUCHE.

Sous-commandes
--------------
teach    Couple coupé, tu places le bras à la main. [ESPACE] : le bras se bloque sur place
         (couple réactivé sans à-coup), attend qu'il soit immobile, prend une paire stéréo
         et lit les angles. [r] : recoupe le couple (TENIR LE BRAS). [q] : fin.
         -> data/hand_eye/<date>/ (left/, right/, poses.json)
collect  Rejoue automatiquement les poses d'une session teach (bras immobile à chaque
         prise). --repeat N repasse N fois : mesure la répétabilité du SO-100.
solve    Hors ligne : PnP de la mire + FK du bras -> cv2.calibrateHandEye avec Tsai,
         Park, Horaud, Andreff, Daniilidis ; compare la cohérence et enregistre
         T_gripper_camL dans config/calib/calibration.npz.
touch    Validation physique : détecte un coin de la mire, envoie la pince juste
         au-dessus. Tu mesures l'écart à la règle.

Conseils (guidelines 4.3) : 15 à 20 poses, rotations >= 30° sur plusieurs axes
(pas seulement wrist_roll), mire entière dans l'image gauche, distances variées.

Exemples
--------
  python scripts/calibrate_hand_eye.py teach
  python scripts/calibrate_hand_eye.py collect --poses data/hand_eye/20261117_150000/poses.json --repeat 2
  python scripts/calibrate_hand_eye.py solve data/hand_eye/20261117_150000 --save
  python scripts/calibrate_hand_eye.py touch --corner 0
  (--fake : bras simulé, --fake-cam data/stereo : caméras simulées, pour tester sans matériel)
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from sorting.app.setup import make_controller
from sorting.config import PROJECT_ROOT, load_camera_config, load_robot_config, resolve
from sorting.geometry.transforms import make_T, transform_points
from sorting.types import JointState
from sorting.vision.calibration import (HAND_EYE_METHODS, Board, Calibration, View, board_pose,
                                        calibrate_hand_eye, fix_chessboard_flips, hand_eye_consistency,
                                        motion_diversity, project_points, rot_angle_deg)
from sorting.vision.camera import FolderStereoCamera, OpenCVStereoCamera, StereoCamera

SESSIONS = PROJECT_ROOT / "data" / "hand_eye"


# ----------------------------------------------------------------------
# Outils communs
# ----------------------------------------------------------------------
def make_camera(ccfg: dict, fake_cam: str | None) -> StereoCamera:
    return FolderStereoCamera(resolve(fake_cam)) if fake_cam else OpenCVStereoCamera.from_config(ccfg)


def load_calib_or_none(ccfg: dict) -> Calibration | None:
    p = resolve(ccfg["calibration"])
    return Calibration.load(p) if p.exists() else None


def detect(board: Board, img: np.ndarray, name: str = "") -> View | None:
    det = board.detect(img)
    if det is None:
        return None
    ids, pts = det
    return View(name, ids, pts, board.object_points()[ids])


def new_session() -> Path:
    d = SESSIONS / dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    (d / "left").mkdir(parents=True)
    (d / "right").mkdir()
    return d


class Recorder:
    """Enregistre paires + angles d'une session (poses.json réécrit à chaque prise)."""

    def __init__(self, folder: Path, source: str):
        self.folder = folder
        self.meta = {"source": source, "date": dt.datetime.now().isoformat(timespec="seconds"), "poses": []}

    def add(self, img_l, img_r, q: JointState, pose_id: int, board_seen: bool) -> int:
        k = len(self.meta["poses"]) + 1
        cv2.imwrite(str(self.folder / "left" / f"left_{k:04d}.png"), img_l)
        cv2.imwrite(str(self.folder / "right" / f"right_{k:04d}.png"), img_r)
        self.meta["poses"].append({"index": k, "pose_id": pose_id, "q_arm": q.arm().tolist(),
                                   "gripper": q.gripper, "board_seen": board_seen,
                                   "t": dt.datetime.now().isoformat(timespec="seconds")})
        (self.folder / "poses.json").write_text(json.dumps(self.meta, indent=2), encoding="utf-8")
        return k


def capture_static(ctrl, cam: StereoCamera, settle_s: float):
    """Attend que le bras soit immobile, puis prend la paire et lit les angles RÉELS."""
    time.sleep(settle_s)
    q_before = ctrl.current().arm()
    img_l, img_r = cam.grab_pair(flush=3)
    q = ctrl.current()
    moved = float(np.max(np.abs(q.arm() - q_before)))
    if moved > 0.5:
        print(f"  ATTENTION : le bras a bougé de {moved:.2f}° pendant la prise")
    return img_l, img_r, q


def overlay(img: np.ndarray, view: View | None, calib: Calibration | None, text: list[str]) -> np.ndarray:
    vis = img.copy()
    if view is not None:
        for x, y in view.img_pts:
            cv2.circle(vis, (int(x), int(y)), 5, (0, 255, 0), -1)
        if calib is not None:
            T, err = board_pose(view, calib.K1, calib.D1, calib.model)
            axes = np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0], [0, 0, 0.05]], float)
            rvec = cv2.Rodrigues(T[:3, :3])[0]
            p = project_points(axes, rvec, T[:3, 3], calib.K1, calib.D1, calib.model).astype(int)
            for i, c in zip((1, 2, 3), ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
                cv2.line(vis, tuple(p[0]), tuple(p[i]), c, 4)
            text = text + [f"mire a {T[2, 3] * 1000:.0f} mm, reproj {err:.2f} px"]
    else:
        text = text + ["MIRE NON DETECTEE"]
    vis = cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2))
    for i, t in enumerate(text):
        cv2.putText(vis, t, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
    return vis


def confirm(msg: str) -> bool:
    return input(f"{msg} [o/N] ").strip().lower() in ("o", "oui", "y", "yes")


# ----------------------------------------------------------------------
# teach : bras guidé à la main
# ----------------------------------------------------------------------
def cmd_teach(args, rcfg, ccfg) -> None:
    board = Board(**ccfg["board"])
    calib = load_calib_or_none(ccfg)
    ctrl = make_controller(rcfg, args.fake, with_kinematics=False)
    folder = new_session()
    rec = Recorder(folder, "teach")
    print(f"Session : {folder}")
    print("TENEZ LE BRAS : le couple va être coupé.")
    input("Entrée pour commencer...")
    held = False
    with ctrl.driver, make_camera(ccfg, args.fake_cam) as cam:
        ctrl.release()
        try:
            while True:
                img_l, _ = cam.grab_pair(flush=0)
                view = detect(board, img_l)
                state = "BLOQUE ([r] relacher)" if held else "LIBRE ([espace] bloquer+capturer)"
                cv2.imshow("hand-eye teach (gauche)", overlay(img_l, view, calib, [
                    f"{len(rec.meta['poses'])} poses   bras {state}   [q] fin"]))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r") and held:
                    ctrl.release()
                    held = False
                    print("Couple coupé.")
                if key == ord(" "):
                    if not held:
                        ctrl.hold_current()
                        held = True
                    img_l, img_r, q = capture_static(ctrl, cam, args.settle)
                    view = detect(board, img_l)
                    k = rec.add(img_l, img_r, q, len(rec.meta["poses"]), view is not None)
                    print(f"pose {k} : q = {np.round(q.arm(), 1)}" + ("" if view else "  (mire NON vue : inutilisable)"))
        finally:
            cv2.destroyAllWindows()
            if not held:
                print("Fin : le bras est bloqué sur sa position actuelle.")
                ctrl.hold_current()
    print(f"{len(rec.meta['poses'])} poses -> {folder / 'poses.json'}")


# ----------------------------------------------------------------------
# collect : rejeu automatique
# ----------------------------------------------------------------------
def cmd_collect(args, rcfg, ccfg) -> None:
    board = Board(**ccfg["board"])
    src = json.loads(resolve(args.poses).read_text(encoding="utf-8"))
    poses = [p for p in src["poses"] if p.get("board_seen", True)]
    print(f"{len(poses)} poses à rejouer x {args.repeat}, vitesse max {args.speed}°/s")
    ctrl = make_controller(rcfg, args.fake, with_kinematics=False)
    folder = new_session()
    rec = Recorder(folder, f"collect:{args.poses}")
    if not args.fake and not confirm("Le bras va bouger seul. Zone dégagée, main sur l'alimentation ?"):
        return
    with ctrl.driver, make_camera(ccfg, args.fake_cam) as cam:
        ctrl.hold_current()
        try:
            for r in range(args.repeat):
                for p in poses:
                    target = JointState.from_arm(p["q_arm"])
                    ctrl.move_to_joints(target, speed_deg_s=args.speed, check=False)
                    img_l, img_r, q = capture_static(ctrl, cam, args.settle)
                    view = detect(board, img_l)
                    err = float(np.max(np.abs(q.arm() - target.arm())))
                    k = rec.add(img_l, img_r, q, p["pose_id"], view is not None)
                    print(f"[{r + 1}/{args.repeat}] pose {p['pose_id']:2d} -> image {k:3d}  "
                          f"écart consigne {err:.2f}°" + ("" if view else "  MIRE NON VUE"))
        except KeyboardInterrupt:
            print("Interrompu : le bras reste sur place.")
    print(f"-> {folder}")


# ----------------------------------------------------------------------
# solve : calcul hors ligne
# ----------------------------------------------------------------------
def load_session(folder: Path, board: Board, calib: Calibration, kin, max_reproj: float):
    meta = json.loads((folder / "poses.json").read_text(encoding="utf-8"))
    out = []
    for p in meta["poses"]:
        k = p["index"]
        img = cv2.imread(str(folder / "left" / f"left_{k:04d}.png"))
        view = detect(board, img, f"{folder.name}/{k:04d}")
        if view is None:
            print(f"  {folder.name}/{k:04d} : mire non détectée, ignorée")
            continue
        T_cb, err = board_pose(view, calib.K1, calib.D1, calib.model)
        if err > max_reproj:
            print(f"  {folder.name}/{k:04d} : reprojection PnP {err:.2f} px > {max_reproj}, ignorée")
            continue
        T_bg = kin.fk(np.array(p["q_arm"]))
        out.append({"name": view.name, "pose_id": (folder.name, p["pose_id"]), "T_bg": T_bg, "T_cb": T_cb,
                    "view": view, "pnp_err": err})
    return out


def cmd_solve(args, rcfg, ccfg) -> None:
    board = Board(**ccfg["board"])
    calib_path = resolve(ccfg["calibration"])
    calib = Calibration.load(calib_path)  # il faut la calibration stéréo/intrinsèque d'abord
    ctrl = make_controller(rcfg, fake=True, with_kinematics=True)  # seule la FK sert ici
    data = []
    for s in args.sessions:
        data += load_session(resolve(s), board, calib, ctrl.kin, args.max_reproj)
    if len(data) < 3:
        raise SystemExit(f"{len(data)} vues utilisables : il en faut au moins 3 (15-20 conseillées)")
    T_bg = [d["T_bg"] for d in data]
    T_cb = fix_chessboard_flips(T_bg, [d["T_cb"] for d in data], board)

    div = motion_diversity(T_bg)
    print(f"\n{len(data)} vues. Rotation max entre poses : {div['max_angle_deg']:.0f}°, "
          f"répartition des axes : {div['axis_spread']:.2f} (0 = un seul axe)")
    if div["max_angle_deg"] < 30 or div["axis_spread"] < 0.3:
        print("ATTENTION : poses trop peu variées -> résultat mal conditionné (guidelines : >= 30° sur plusieurs axes)")

    # répétabilité : même pose commandée visitée plusieurs fois (collect --repeat)
    groups: dict = {}
    for d, T in zip(data, T_cb):
        groups.setdefault(d["pose_id"], []).append(T)
    rep = [g for g in groups.values() if len(g) > 1]
    if rep:
        dp = [np.linalg.norm(T[:3, 3] - np.mean([t[:3, 3] for t in g], axis=0)) * 1000 for g in rep for T in g]
        dr = [rot_angle_deg(T[:3, :3] @ g[0][:3, :3].T) for g in rep for T in g]
        print(f"Répétabilité (mire vue depuis une même pose rejouée) : {np.sqrt(np.mean(np.square(dp))):.2f} mm RMS, "
              f"{np.max(dr):.2f}° max, sur {len(rep)} poses")

    methods = list(HAND_EYE_METHODS) if args.method == "all" else [args.method]
    results = {}
    print(f"\n{'méthode':<11s} {'t_gripper_cam (mm)':>28s} {'disp. pos':>10s} {'max':>7s} {'disp. rot':>9s} {'reproj':>7s}")
    for m in methods:
        T_gc = calibrate_hand_eye(T_bg, T_cb, m)
        c = hand_eye_consistency(T_bg, T_cb, T_gc)
        # reprojection de la mire moyenne (repère base) dans chaque image, via toute la chaîne
        errs = []
        for d, bg in zip(data, T_bg):
            T_cam_board = np.linalg.inv(bg @ T_gc) @ c["T_base_board"]
            rvec = cv2.Rodrigues(T_cam_board[:3, :3])[0]
            proj = project_points(d["view"].obj_pts, rvec, T_cam_board[:3, 3], calib.K1, calib.D1, calib.model)
            errs.append(np.sqrt(np.mean(np.sum((proj - d["view"].img_pts) ** 2, axis=1))))
        c["reproj_px"] = float(np.sqrt(np.mean(np.square(errs))))
        results[m] = (T_gc, c)
        print(f"{m:<11s} {str(np.round(T_gc[:3, 3] * 1000, 1)):>28s} {c['pos_rms_mm']:8.2f}mm "
              f"{c['pos_max_mm']:5.1f}mm {c['rot_rms_deg']:7.2f}° {c['reproj_px']:6.1f}px")

    best = min(results, key=lambda m: results[m][1]["pos_rms_mm"])
    T_gc, c = results[best]
    print(f"\nMeilleure cohérence : {best}")
    print(f"T_gripper_camL =\n{np.round(T_gc, 4)}")
    worst = np.argsort(-c["per_view_mm"])[:3]
    print("Vues les moins cohérentes : " + ", ".join(f"{data[i]['name']} ({c['per_view_mm'][i]:.1f} mm)" for i in worst))
    if args.save:
        calib.T_gripper_camL = T_gc
        calib.hand_eye_method = best
        calib.save(calib_path)
        print(f"-> enregistré dans {calib_path}")
    else:
        print("(ajouter --save pour l'enregistrer dans la calibration)")


# ----------------------------------------------------------------------
# touch : validation physique
# ----------------------------------------------------------------------
def cmd_touch(args, rcfg, ccfg) -> None:
    board = Board(**ccfg["board"])
    calib = Calibration.load(resolve(ccfg["calibration"]))
    if calib.T_gripper_camL is None:
        raise SystemExit("Pas de main-oeil dans la calibration : lancer 'solve --save' d'abord")
    ctrl = make_controller(rcfg, args.fake, with_kinematics=True)
    obs = rcfg.get("scan_poses", [])[args.obs] if args.obs_q is None else args.obs_q
    with ctrl.driver, make_camera(ccfg, args.fake_cam) as cam:
        ctrl.hold_current()
        if not args.fake and not confirm(f"Aller à la pose d'observation {np.round(obs, 1)} ?"):
            return
        ctrl.move_to_joints(JointState.from_arm(obs), check=False)
        img_l, _, q = capture_static(ctrl, cam, args.settle)
        view = detect(board, img_l)
        if view is None or args.corner not in set(view.ids.tolist()):
            raise SystemExit(f"Coin {args.corner} non détecté dans l'image gauche")
        T_cb, err = board_pose(view, calib.K1, calib.D1, calib.model)
        T_base_cam = ctrl.kin.fk(q.arm()) @ calib.T_gripper_camL
        p = transform_points(T_base_cam @ T_cb, board.object_points()[args.corner])[0]
        print(f"Coin {args.corner} estimé dans le repère base : {np.round(p * 1000, 1)} mm (PnP {err:.2f} px)")
        for h, label in ((args.hover, "au-dessus"), (args.touch_height, "au contact")):
            T = make_T(np.eye(3), p + np.array([0, 0, h]))
            if not args.fake and not confirm(f"Descendre {label} (z + {h * 1000:.0f} mm) ?"):
                break
            ctrl.move_to_pose(T, speed_deg_s=args.speed)
        print("Mesure à la règle l'écart entre la pointe de la pince et le coin, puis Entrée.")
        input()
        ctrl.move_to_pose(make_T(np.eye(3), p + np.array([0, 0, args.hover])), speed_deg_s=args.speed)
        ctrl.move_to_joints(JointState.from_arm(obs), check=False)


# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="bras simulé (FakeDriver)")
    ap.add_argument("--fake-cam", default=None, help="dossier de paires (left/, right/) à la place des caméras")
    ap.add_argument("--robot-config", default=None)
    ap.add_argument("--camera-config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("teach", help="poses guidées à la main + capture")
    t.add_argument("--settle", type=float, default=0.8, help="attente avant capture (s)")

    c = sub.add_parser("collect", help="rejoue les poses d'une session")
    c.add_argument("--poses", required=True, help="poses.json d'une session teach")
    c.add_argument("--repeat", type=int, default=1)
    c.add_argument("--speed", type=float, default=20.0, help="vitesse articulaire max (°/s)")
    c.add_argument("--settle", type=float, default=1.0)

    s = sub.add_parser("solve", help="calcul hors ligne")
    s.add_argument("sessions", nargs="+", help="dossier(s) de session")
    s.add_argument("--method", default="all", choices=["all", *HAND_EYE_METHODS])
    s.add_argument("--max-reproj", type=float, default=2.0, help="rejette les vues dont le PnP dépasse (px)")
    s.add_argument("--save", action="store_true")

    v = sub.add_parser("touch", help="validation : pince sur un coin de la mire")
    v.add_argument("--corner", type=int, default=0, help="id du coin visé")
    v.add_argument("--obs", type=int, default=0, help="indice de scan_poses (robot.yaml)")
    v.add_argument("--obs-q", type=float, nargs=5, default=None, help="ou 5 angles d'observation (°)")
    v.add_argument("--hover", type=float, default=0.03, help="hauteur d'approche (m)")
    v.add_argument("--touch-height", type=float, default=0.003, help="hauteur finale au-dessus du coin (m)")
    v.add_argument("--speed", type=float, default=15.0)
    v.add_argument("--settle", type=float, default=1.0)

    args = ap.parse_args()
    rcfg = load_robot_config(args.robot_config)
    ccfg = load_camera_config(args.camera_config)
    {"teach": cmd_teach, "collect": cmd_collect, "solve": cmd_solve, "touch": cmd_touch}[args.cmd](args, rcfg, ccfg)


if __name__ == "__main__":
    main()
