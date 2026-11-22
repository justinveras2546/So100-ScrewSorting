#!/usr/bin/env python
"""Approche et prise d'une vis : vue large -> vue rapprochée -> saisie -> dépose.

Déroulé (look-then-move, bras immobile à chaque prise de vue) :
  1. pose d'observation : automatique (la caméra vise le centre de la zone de travail, section
     `observation` de robot.yaml), ou --here (placée à la main avec aperçu), ou --obs-q ;
  2. vue large : segmentation + stéréo -> vis choisie (la plus centrale), point de saisie sur
     l'axe à --from-head x longueur depuis la tête, axe de la vis, hauteur de table ;
  3. vue rapprochée : la caméra vise la vis à --close-dist, nouvelle mesure (corrige l'erreur
     du bras sur le grand déplacement) ;
  4. pince ouverte, pré-approche --approach au-dessus du point, pince verticale, mors fermant
     en travers de la tige ; descente à --grasp-height au-dessus de la table ; fermeture ; remontée ;
  5. retour à la pose d'observation, ouverture (dépose) sur confirmation.
Tout s'enchaîne sans confirmation (--confirm pour valider chaque mouvement) ; le retour vidéo
est continu. --dry-run s'arrête 5 s à la pré-approche puis revient au repos.

Exemples :
  python scripts/pick_screw.py --seg classical --dry-run     (pose d'observation automatique)
  python scripts/pick_screw.py --here --seg classical         (pose placée à la main)
  python scripts/pick_screw.py --obs-q 19 -40 -6 100 102 --seg yolo

Journal : data/picks/pick_log.jsonl (+ images des deux vues).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import threading
import time

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from sorting.app.frames import cam_to_base, dir_cam_to_base, look_at
from sorting.app.setup import make_controller
from sorting.config import PROJECT_ROOT, load_camera_config, load_robot_config, resolve
from sorting.geometry.kinematics import IKError
from sorting.geometry.transforms import make_T, rot_z
from sorting.robot_control.controller import SafetyError
from sorting.types import ARM_JOINTS, JointState
from sorting.vision.calibration import Calibration, project_points
from sorting.vision.camera import FolderStereoCamera, OpenCVStereoCamera
from sorting.vision.screws import analyse_pair, grasp_point
from sorting.vision.segmentation import YoloSegmenter, classical_masks
from sorting.vision.stereo import StereoDepth

DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "screw_segmentation" / "weights" / "best.pt"


def confirm(args, msg: str) -> bool:
    """Sans --confirm, tout s'enchaîne ; avec, chaque mouvement attend un « o »."""
    if not args.confirm or args.fake:
        print(msg.rstrip(" ?") + " : oui")
        return True
    return input(f"{msg} [o/N] ").strip().lower() in ("o", "oui", "y", "yes")


def capture(ctrl, live, settle: float):
    """Paire prise bras immobile (image postérieure à la stabilisation) + angles réels."""
    time.sleep(settle)
    img_l, img_r = live.pair_after(time.time())
    return img_l, img_r, ctrl.current().arm()


def reachable(ctrl, T) -> bool:
    try:
        ctrl.check_pose(T)
        ctrl.kin.ik(T, q_init=ctrl.current().arm())
        return True
    except (IKError, SafetyError):
        return False


def locate(scene, depth, q, kin, X, offset, args, near_base=None):
    """Vis visée dans la scène : la plus centrale, ou la plus proche de `near_base` (repère base).

    Renvoie un dict : point de saisie, centre, axe, hauteur de table (repère base) + mesures.
    """
    h, w = scene.rect_l.shape[:2]
    cands = []
    for k, part in enumerate(scene.parts, start=1):
        if part.measure is None:
            print(f"  candidat #{k} : ignoré ({part.error})")
            continue
        m = part.measure
        g_rect = grasp_point(m, args.from_head)
        g_base = cam_to_base(depth.rect_to_cam(g_rect), q, kin, X, offset)
        n_b = dir_cam_to_base(depth.rect_to_cam(m.plane[0]), q, kin, X)
        z_tab = float((g_base - np.sign(n_b[2]) * n_b * m.shank_width / 2)[2])
        info = (f"  candidat #{k} : {part.kind}, L {m.length * 1000:.1f} mm, tige {m.shank_width * 1000:.1f}, "
                f"tête {m.head_width * 1000:.1f}, disparité sur la pièce {m.stereo_coverage * 100:.0f} %, "
                f"table z {z_tab * 1000:.0f} mm")
        # garde-fous : vraie vis, vue par les deux caméras, posée sur la table connue
        why = ("pas une vis" if part.kind != "vis" else
               "hors de la zone vue par les deux caméras" if m.stereo_coverage < 0.3 else
               f"table incohérente (réf. {args.table_ref * 1000:.0f} mm)"
               if abs(z_tab - args.table_ref) > args.table_tol and not args.fake else "")
        if not why and near_base is not None and np.linalg.norm(g_base[:2] - near_base[:2]) > args.match_radius:
            why = "trop loin de la vis de la vue large"
        print(info + (f" -> écarté : {why}" if why else ""))
        if why:
            continue
        score = (np.linalg.norm(part.centroid_px - [w / 2, h / 2]) if near_base is None
                 else np.linalg.norm(g_base[:2] - near_base[:2]))
        cands.append((score, k, part, g_rect, g_base))
    if not cands:
        return None
    _, k, part, g_rect, g_base = min(cands, key=lambda c: c[0])
    print(f"  -> vis choisie : candidat #{k}")
    m = part.measure
    axis = dir_cam_to_base(depth.rect_to_cam(m.axis), q, kin, X)
    n_base = dir_cam_to_base(depth.rect_to_cam(m.plane[0]), q, kin, X)  # normale de la table (vers le haut)
    if n_base[2] < 0:
        n_base = -n_base
    # le point de saisie est sur l'axe de la vis, à un rayon au-dessus de la table
    table_z = float((g_base - n_base * m.shank_width / 2)[2])
    return {"grasp": g_base, "center": cam_to_base(depth.rect_to_cam(m.center), q, kin, X, offset),
            "axis": axis, "table_z": table_z, "length_mm": m.length * 1000, "shank_mm": m.shank_width * 1000,
            "head_mm": m.head_width * 1000, "depth_mm": m.depth_plane * 1000, "mask": part.instance.mask,
            "axis_px": m.axis_px}


class LiveCamera(threading.Thread):
    """Retour vidéo continu. Ce fil est le SEUL à lire les caméras et à toucher aux fenêtres
    OpenCV : il affiche la caméra gauche en permanence (cible de saisie reprojetée avec les
    derniers angles commandés, étape en cours) et garde la dernière paire pour les mesures."""

    def __init__(self, cam, kin, calib, X, display: bool = True):
        super().__init__(daemon=True)
        self.cam, self.kin, self.calib, self.X, self.display = cam, kin, calib, X, display
        self.lock = threading.Lock()
        self.pair, self.t_pair = None, 0.0
        self.q_cmd = None    # derniers angles bras commandés (mis à jour par le driver)
        self.target = None   # point (repère base) à marquer
        self.status = ""
        self.panel = None    # image d'analyse à afficher dans une seconde fenêtre
        self.key = -1        # dernière touche pressée dans une fenêtre
        self.running = True

    def run(self) -> None:
        while self.running:
            try:
                l, r = self.cam.grab_pair(flush=0)
            except Exception as e:  # une image perdue ne doit pas arrêter le retour vidéo
                print(f"(caméra : {e})")
                time.sleep(0.1)
                continue
            with self.lock:
                self.pair, self.t_pair = (l, r), time.time()
            if self.display:
                try:
                    self._show(l)
                except Exception as e:
                    print(f"(retour vidéo désactivé : {e})")
                    self.display = False
            time.sleep(0.005)
        if self.display:
            cv2.destroyAllWindows()

    def _show(self, img) -> None:
        vis = img.copy()
        if self.target is not None and self.q_cmd is not None:
            T_cb = np.linalg.inv(self.kin.fk(self.q_cmd) @ self.X)  # base -> caméra gauche
            p = T_cb[:3, :3] @ self.target + T_cb[:3, 3]
            if p[2] > 0.01:
                u, v = project_points(p.reshape(1, 3), np.zeros(3), np.zeros(3), self.calib.K1, self.calib.D1,
                                      self.calib.model)[0].astype(int)
                cv2.drawMarker(vis, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 60, 4)
                cv2.circle(vis, (u, v), 30, (0, 0, 255), 3)
                cv2.putText(vis, f"cible a {p[2] * 1000:.0f} mm", (u + 40, v - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                            (0, 0, 255), 3)
        cv2.putText(vis, self.status, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
        cv2.imshow("prise : retour camera", cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2)))
        if self.panel is not None:
            panel, self.panel = self.panel, None
            cv2.imshow("prise : analyse", cv2.resize(panel, (panel.shape[1] // 2, panel.shape[0] // 2)))
        k = cv2.waitKey(1)
        if k != -1:
            self.key = k & 0xFF

    def pair_after(self, t: float, timeout: float = 5.0):
        """Première paire saisie après l'instant t (bras déjà immobile)."""
        t_end = time.time() + timeout
        while time.time() < t_end:
            with self.lock:
                if self.pair is not None and self.t_pair > t:
                    return self.pair[0].copy(), self.pair[1].copy()
            time.sleep(0.01)
        raise RuntimeError("pas d'image des caméras depuis 5 s")

    def wait_key(self, keys: str) -> str:
        self.key = -1
        while self.key == -1 or chr(self.key) not in keys:
            time.sleep(0.03)
        return chr(self.key)

    def stop(self) -> None:
        self.running = False
        self.join(timeout=2)


def go_rest(ctrl, rcfg, args) -> bool:
    """Retour à la pose de repos de robot.yaml (bras replié) ; renvoie True si le bras y est."""
    rest = rcfg.get("rest_pose")
    if rest is None or not confirm(args, f"Retour à la pose de repos {np.round(rest, 1)} ?"):
        return False
    ctrl.set_gripper(ctrl.grip_closed)  # mors fermés pour se replier sans accrocher
    ctrl.move_to_joints(JointState.from_arm(rest), speed_deg_s=args.speed, check=False)
    return True


def analysis_panel(scene, target, title: str):
    vis = scene.rect_l.copy()
    for part in scene.parts:
        cnts, _ = cv2.findContours(part.instance.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnts, -1, (0, 200, 0) if part.ok else (0, 0, 255), 2)
    if target is not None:
        a, b = (tuple(int(v) for v in p) for p in target["axis_px"])
        cv2.line(vis, a, b, (255, 0, 255), 3)
        cv2.putText(vis, f"L {target['length_mm']:.1f}  tige {target['shank_mm']:.1f}  tete {target['head_mm']:.1f} mm",
                    (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 255), 3)
    cv2.putText(vis, title, (30, vis.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    return vis


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    obs = ap.add_mutually_exclusive_group()
    obs.add_argument("--here", action="store_true", help="pose d'observation placée à la main (aperçu)")
    obs.add_argument("--obs-q", type=float, nargs=5, help="angles de la pose d'observation (deg)")
    # par défaut : pose calculée pour que la caméra regarde le centre de la zone de travail
    # (robot.yaml, section observation)
    ap.add_argument("--seg", choices=["yolo", "classical"], default="yolo")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--close-dist", type=float, default=0.18, help="distance caméra-vis de la vue rapprochée (m)")
    ap.add_argument("--no-close-view", action="store_true", help="saute la vue rapprochée")
    ap.add_argument("--approach", type=float, default=0.05, help="hauteur de pré-approche au-dessus du point (m)")
    ap.add_argument("--grasp-height", type=float, default=0.003,
                    help="hauteur du TCP au-dessus de la table à la saisie (m) ; trop bas, le bout du mors mobile "
                         "touche la table en se fermant et soulève le bras (voir gripper.pick_open)")
    ap.add_argument("--pick-open", type=float, default=None,
                    help="ouverture de pince avant la descente (0-100, défaut : gripper.pick_open de robot.yaml)")
    ap.add_argument("--from-head", type=float, default=0.35, help="point de saisie, en fraction de longueur depuis la tête")
    ap.add_argument("--match-radius", type=float, default=0.04, help="rayon de recherche de la vis en vue rapprochée (m)")
    ap.add_argument("--table-tol", type=float, default=0.015,
                    help="écart max (m) entre la table vue et table_z de robot.yaml avant d'annuler")
    ap.add_argument("--speed", type=float, default=15.0)
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true", help="s'arrête à la pré-approche (ni descente ni fermeture)")
    ap.add_argument("--confirm", action="store_true", help="demande une confirmation avant chaque mouvement")
    ap.add_argument("--no-live", action="store_true", help="pas de fenêtre de retour vidéo")
    ap.add_argument("--fake", action="store_true", help="bras simulé")
    ap.add_argument("--fake-cam", default=None, help="dossier de paires à la place des caméras")
    args = ap.parse_args()

    rcfg, ccfg = load_robot_config(), load_camera_config()
    args.table_ref = float(rcfg.get("table_z", 0.046))
    calib = Calibration.load(resolve(ccfg["calibration"]))
    if calib.T_gripper_camL is None:
        raise SystemExit("Pas de calibration main-oeil : lancer calibrate_hand_eye.py solve --save")
    X = calib.T_gripper_camL
    offset = np.asarray(rcfg.get("vision_offset_mm", (0, 0, 0)), float) / 1000
    depth = StereoDepth(calib, 0.10, 0.45)
    segment = YoloSegmenter(args.weights) if args.seg == "yolo" else classical_masks
    ctrl = make_controller(rcfg, args.fake, with_kinematics=True)
    kin = ctrl.kin
    cam = FolderStereoCamera(resolve(args.fake_cam)) if args.fake_cam else OpenCVStereoCamera.from_config(ccfg)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log = {"t": stamp, "seg": args.seg, "offset_mm": (offset * 1000).tolist()}
    log_dir = PROJECT_ROOT / "data" / "picks"
    log_dir.mkdir(parents=True, exist_ok=True)

    at_rest = False
    with ctrl.driver, cam:
        live = LiveCamera(cam, kin, calib, X, display=not args.no_live)
        write = ctrl.driver.write_joints

        def write_and_track(q):  # le retour vidéo reprojette la cible avec les angles commandés
            if all(n in q.positions for n in ARM_JOINTS):
                live.q_cmd = q.arm()
            return write(q)

        ctrl.driver.write_joints = write_and_track
        live.q_cmd = ctrl.current().arm()
        live.start()
        try:
            # 1. pose d'observation
            if args.here:
                input("TENEZ LE BRAS : le couple va être coupé. Entrée...")
                ctrl.release()
                live.status = "placer le bras : [espace] valider, [q] annuler"
                print("Place la caméra au-dessus des vis (20-30 cm), puis [ESPACE] dans la fenêtre. [q] annule.")
                if live.wait_key(" q") == "q":
                    return
                q_obs = ctrl.hold_current().arm()
            else:
                ctrl.hold_current()
                if args.obs_q is not None:
                    q_obs = np.array(args.obs_q)
                else:
                    ocfg = rcfg.get("observation", {})
                    aim = np.array([*ocfg.get("target_xy", (0.056, -0.168)), args.table_ref])
                    # posture de référence fixe (et non la position courante) : même pose à chaque essai
                    hint = np.array(ocfg.get("q_hint", (20.0, -40.0, 0.0, 95.0, 95.0)), float)
                    q_obs = look_at(kin, X, aim, float(ocfg.get("distance", 0.26)), hint, z_min=ctrl.z_min + 0.05)
                    print(f"Pose d'observation automatique : la caméra vise {np.round(aim * 1000)} mm (base) "
                          f"à {ocfg.get('distance', 0.26) * 100:.0f} cm")
                if not confirm(args, f"Aller à la pose d'observation {np.round(q_obs, 1)} ?"):
                    return
                live.status = "vers la pose d'observation"
                ctrl.move_to_joints(JointState.from_arm(q_obs), speed_deg_s=args.speed, check=False)

            # 2. vue large
            live.status = "analyse vue large"
            img_l, img_r, q = capture(ctrl, live, args.settle)
            scene = analyse_pair(depth, segment, img_l, img_r)
            target = locate(scene, depth, q, kin, X, offset, args)
            cv2.imwrite(str(log_dir / f"{stamp}_vue_large_G.png"), img_l)
            cv2.imwrite(str(log_dir / f"{stamp}_vue_large_D.png"), img_r)
            if target is None:
                raise SystemExit("Aucune vis mesurable dans la vue large")
            live.panel = analysis_panel(scene, target, "vue large")
            live.target, live.status = target["grasp"], "vers la vue rapprochee"
            print(f"Vue large : vis L {target['length_mm']:.1f} mm, tige {target['shank_mm']:.1f}, "
                  f"tête {target['head_mm']:.1f} | saisie {np.round(target['grasp'] * 1000, 1)} mm (base), "
                  f"table z {target['table_z'] * 1000:.1f} mm")
            log.update(q_obs=q.round(3).tolist(), wide={k: v for k, v in target.items() if k not in ("mask", "axis_px")})

            # 3. vue rapprochée
            if not args.no_close_view:
                q_cv = look_at(kin, X, target["center"], args.close_dist, q, z_min=ctrl.z_min)
                if confirm(args, f"Vue rapprochée à {args.close_dist * 100:.0f} cm (q = {np.round(q_cv, 1)}) ?"):
                    ctrl.move_to_joints(JointState.from_arm(q_cv), speed_deg_s=args.speed)
                    live.status = "analyse vue rapprochee"
                    img_l, img_r, q = capture(ctrl, live, args.settle)
                    scene = analyse_pair(depth, segment, img_l, img_r)
                    cv2.imwrite(str(log_dir / f"{stamp}_vue_rapprochee_G.png"), img_l)
                    cv2.imwrite(str(log_dir / f"{stamp}_vue_rapprochee_D.png"), img_r)
                    close = locate(scene, depth, q, kin, X, offset, args, near_base=target["grasp"])
                    if close is None:
                        print("Vis non retrouvée en vue rapprochée : on garde la mesure de la vue large")
                    else:
                        moved = np.linalg.norm(close["grasp"] - target["grasp"]) * 1000
                        print(f"Vue rapprochée : saisie {np.round(close['grasp'] * 1000, 1)} mm (écart avec la vue "
                              f"large {moved:.1f} mm), L {close['length_mm']:.1f} mm")
                        live.panel = analysis_panel(scene, close, "vue rapprochee")
                        target = close
                        live.target = close["grasp"]
                        log["close"] = {k: v for k, v in close.items() if k not in ("mask", "axis_px")}
                        log["q_close"] = q.round(3).tolist()

            # garde-fou : la table vue par la caméra doit être là où on l'a mesurée au toucher
            table_ref = args.table_ref
            if abs(target["table_z"] - table_ref) > args.table_tol and not args.fake:
                raise SystemExit(f"Table vue à z = {target['table_z'] * 1000:.0f} mm au lieu de {table_ref * 1000:.0f} mm "
                                 f"(robot.yaml) : calibration, caméras ou angles incohérents, saisie annulée")

            # 4. saisie : pince verticale, mors fermant en travers de la tige (axe x du TCP
            #    perpendiculaire à la vis) ; lacet +-180° selon ce que l'IK atteint
            g = target["grasp"]
            # sécurité relative à la table mesurée à l'instant (le garde-fou table_tol a vérifié
            # qu'elle est cohérente avec robot.yaml) : le TCP ne descend jamais à moins de 1 mm
            ctrl.z_min = min(ctrl.z_min, target["table_z"] + 0.001)
            z_grasp = max(target["table_z"] + args.grasp_height, ctrl.z_min)
            yaw0 = float(np.degrees(np.arctan2(target["axis"][1], target["axis"][0]))) + 90.0
            T_pre = T_grasp = None
            for yaw in (yaw0, yaw0 + 180.0):
                Tp = make_T(rot_z(yaw), [g[0], g[1], z_grasp + args.approach])
                Tg = make_T(rot_z(yaw), [g[0], g[1], z_grasp])
                if reachable(ctrl, Tp) and reachable(ctrl, Tg):
                    T_pre, T_grasp = Tp, Tg
                    break
            if T_pre is None:
                raise SystemExit("Point de saisie hors d'atteinte (pince verticale) : rapprocher la vis du robot")
            log["grasp_target_mm"] = (T_grasp[:3, 3] * 1000).round(1).tolist()
            # ouverture réduite : un grand arc du mors mobile touche la table et soulève le bras
            ctrl.set_gripper(args.pick_open if args.pick_open is not None
                             else float(rcfg.get("gripper", {}).get("pick_open", ctrl.grip_open)))
            if not confirm(args, f"Pré-approche à {args.approach * 100:.0f} cm au-dessus de la vis ?"):
                return
            live.status = "pre-approche"
            ctrl.move_to_pose(T_pre, speed_deg_s=args.speed)
            if args.dry_run:
                live.status = "dry-run : verifier les mors"
                print("--dry-run : arrêt 5 s à la pré-approche. Vérifie que les mors sont en travers de la tige.")
                time.sleep(5)
                live.status = "retour au repos"
                at_rest = go_rest(ctrl, rcfg, args)
                return
            if not confirm(args, f"Descendre à {z_grasp * 1000:.0f} mm (table {target['table_z'] * 1000:.0f} mm) et saisir ?"):
                return
            live.status = "descente"
            ctrl.move_to_pose(T_grasp, speed_deg_s=args.speed / 2)
            live.status = "fermeture"
            ctrl.close_gripper()
            grip = ctrl.current().gripper
            held = grip is not None and grip > ctrl.grip_closed + 2.0  # mors bloqués par la pièce
            print(f"Pince : position {grip:.1f} (consigne {ctrl.grip_closed}) -> "
                  f"{'pièce probablement tenue' if held else 'pince fermée à vide ?'}")
            log["gripper_after_close"] = grip
            live.status, live.target = "remontee", None
            ctrl.move_to_pose(T_pre, speed_deg_s=args.speed / 2)

            # 5. dépose puis repos
            live.status = "depose"
            ctrl.move_to_joints(JointState.from_arm(q_obs), speed_deg_s=args.speed, check=False)
            if confirm(args, "Ouvrir la pince (dépose) ?"):
                ctrl.open_gripper()
            live.status = "retour au repos"
            at_rest = go_rest(ctrl, rcfg, args)
            live.status = "termine"
            log["result"] = (input("Résultat (ok / rate / double / autre, Entrée = non noté) : ").strip()
                             if not args.fake else "simulé")
        finally:
            live.stop()
            with open(log_dir / "pick_log.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(log, ensure_ascii=False, default=lambda o: np.asarray(o).tolist()) + "\n")
            print(f"-> journal {log_dir / 'pick_log.jsonl'}")
            if not args.fake and not at_rest:  # au repos, le bras replié tient seul
                input("TENEZ LE BRAS : le couple va être coupé. Entrée pour terminer...")


if __name__ == "__main__":
    main()
