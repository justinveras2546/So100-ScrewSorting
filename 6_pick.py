"""Étape 6 — approche et prise d'une vis : vue large -> vue rapprochée -> saisie -> dépose.

Déroulé (look-then-move, bras immobile à chaque prise de vue) :
  1. pose d'observation : automatique (la caméra vise le centre de la zone de travail, section
     robot.observation de la config), ou --here (placée à la main avec aperçu), ou --obs-q ;
  2. vue large : segmentation + stéréo -> vis choisie (la plus centrale), point de saisie sur
     l'axe à --from-head x longueur depuis la tête, axe de la vis, hauteur de table ;
  3. vue rapprochée : la caméra vise la vis à --close-dist, nouvelle mesure (corrige l'erreur
     du bras sur le grand déplacement) ;
  4. pince ouverte, pré-approche --approach au-dessus du point, pince verticale, mors fermant
     en travers de la tige ; descente à --grasp-height au-dessus de la table ; fermeture ; remontée ;
  5. retour à la pose d'observation, ouverture (dépose) sur confirmation, pose de repos.
Tout s'enchaîne sans confirmation (--confirm pour valider chaque mouvement) ; le retour vidéo
est continu. --dry-run s'arrête 5 s à la pré-approche puis revient au repos.

Exemples :
  python 6_pick.py --seg classical --dry-run     (pose d'observation automatique)
  python 6_pick.py --here --seg classical         (pose placée à la main)
  python 6_pick.py --obs-q 19 -40 -6 100 102 --seg yolo

Journal : data/picks/pick_log.jsonl (+ images des deux vues).
"""

import argparse
import time

import cv2
import numpy as np

from lib import calib, cam, files, kin, measure, robot, segment, stereo, ui
from lib.geom import make_T, rot_z

LOG_DIR = "data/picks"


def confirm(args, msg: str) -> bool:
    """Sans --confirm, tout s'enchaîne ; avec, chaque mouvement attend un « o »."""
    if not args.confirm or args.fake:
        print(msg.rstrip(" ?") + " : oui")
        return True
    return ui.confirm(msg)


def capture(bot, pv, settle: float):
    """Paire prise bras immobile (image postérieure à la stabilisation) + angles réels."""
    time.sleep(settle)
    img_l, img_r = ui.pair_after(pv, time.time())
    return img_l, img_r, robot.read_q(bot)


def locate(scene, cal, q, k_, X, offset, args, near_base=None):
    """Vis visée dans la scène : la plus centrale, ou la plus proche de `near_base` (repère base).

    Renvoie un dict : point de saisie, centre, axe, hauteur de table (repère base) + mesures.
    """
    h, w = scene["rect_l"].shape[:2]
    to_cam = lambda p: stereo.rect_to_cam(cal, p)  # noqa: E731
    cands = []
    for k, part in enumerate(scene["parts"], start=1):
        m = part["measure"]
        if m is None:
            print(f"  candidat #{k} : ignoré ({part['error']})")
            continue
        g_rect = measure.grasp_point(m, args.from_head)
        g_base = kin.cam_to_base(k_, to_cam(g_rect), q, X, offset)
        n_b = kin.dir_cam_to_base(k_, to_cam(m["plane"][0]), q, X)
        z_tab = float((g_base - np.sign(n_b[2]) * n_b * m["shank"] / 2)[2])
        info = (f"  candidat #{k} : {part['kind']}, L {m['length'] * 1000:.1f} mm, tige {m['shank'] * 1000:.1f}, "
                f"tête {m['head'] * 1000:.1f}, disparité sur la pièce {m['coverage'] * 100:.0f} %, "
                f"table z {z_tab * 1000:.0f} mm")
        # garde-fous : vraie vis, vue par les deux caméras, posée sur la table connue
        why = ("pas une vis" if part["kind"] != "vis" else
               "hors de la zone vue par les deux caméras" if m["coverage"] < 0.3 else
               f"table incohérente (réf. {args.table_ref * 1000:.0f} mm)"
               if abs(z_tab - args.table_ref) > args.table_tol and not args.fake else "")
        if not why and near_base is not None and np.linalg.norm(g_base[:2] - near_base[:2]) > args.match_radius:
            why = "trop loin de la vis de la vue large"
        print(info + (f" -> écarté : {why}" if why else ""))
        if why:
            continue
        score = (np.linalg.norm(measure.centroid(part["mask"]) - [w / 2, h / 2]) if near_base is None
                 else np.linalg.norm(g_base[:2] - near_base[:2]))
        cands.append((score, k, part, g_base))
    if not cands:
        return None
    _, k, part, g_base = min(cands, key=lambda c: c[0])
    print(f"  -> vis choisie : candidat #{k}")
    m = part["measure"]
    axis = kin.dir_cam_to_base(k_, to_cam(m["axis"]), q, X)
    n_base = kin.dir_cam_to_base(k_, to_cam(m["plane"][0]), q, X)  # normale de la table (vers le haut)
    if n_base[2] < 0:
        n_base = -n_base
    # le point de saisie est sur l'axe de la vis, à un rayon au-dessus de la table
    table_z = float((g_base - n_base * m["shank"] / 2)[2])
    return {"grasp": g_base, "center": kin.cam_to_base(k_, to_cam(m["center"]), q, X, offset),
            "axis": axis, "table_z": table_z, "length_mm": m["length"] * 1000, "shank_mm": m["shank"] * 1000,
            "head_mm": m["head"] * 1000, "depth_mm": m["depth_plane"] * 1000, "mask": part["mask"],
            "axis_px": m["axis_px"]}


def go_rest(bot, rcfg, args) -> bool:
    """Retour à la pose de repos (bras replié) ; renvoie True si le bras y est."""
    rest = rcfg.get("rest_pose")
    if rest is None or not confirm(args, f"Retour à la pose de repos {np.round(rest, 1)} ?"):
        return False
    robot.gripper(bot, bot["grip_closed"])  # mors fermés pour se replier sans accrocher
    robot.move_q(bot, rest, speed_deg_s=args.speed, check=False)
    return True


def loggable(target: dict) -> dict:
    return {k: v for k, v in target.items() if k not in ("mask", "axis_px")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    obs = ap.add_mutually_exclusive_group()
    obs.add_argument("--here", action="store_true", help="pose d'observation placée à la main (aperçu)")
    obs.add_argument("--obs-q", type=float, nargs=5, help="angles de la pose d'observation (deg)")
    # par défaut : pose calculée pour que la caméra regarde le centre de la zone de travail
    ap.add_argument("--seg", choices=list(segment.SEGMENTERS), default=None, help="défaut : vision.segment")
    ap.add_argument("--weights", default=None, help="défaut : vision.weights")
    ap.add_argument("--zmin", type=float, default=0.10, help="profondeur min attendue (m)")
    ap.add_argument("--zmax", type=float, default=0.45)
    ap.add_argument("--close-dist", type=float, default=0.18, help="distance caméra-vis de la vue rapprochée (m)")
    ap.add_argument("--no-close-view", action="store_true", help="saute la vue rapprochée")
    ap.add_argument("--approach", type=float, default=0.05, help="hauteur de pré-approche au-dessus du point (m)")
    ap.add_argument("--grasp-height", type=float, default=0.003,
                    help="hauteur du TCP au-dessus de la table à la saisie (m) ; trop bas, le bout du mors mobile "
                         "touche la table en se fermant et soulève le bras (voir robot.gripper.pick_open)")
    ap.add_argument("--pick-open", type=float, default=None,
                    help="ouverture de pince avant la descente (0-100, défaut : robot.gripper.pick_open)")
    ap.add_argument("--from-head", type=float, default=0.35, help="point de saisie, en fraction de longueur depuis la tête")
    ap.add_argument("--match-radius", type=float, default=0.04, help="rayon de recherche de la vis en vue rapprochée (m)")
    ap.add_argument("--table-tol", type=float, default=0.015,
                    help="écart max (m) entre la table vue et robot.table_z avant d'annuler")
    ap.add_argument("--speed", type=float, default=15.0)
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true", help="s'arrête à la pré-approche (ni descente ni fermeture)")
    ap.add_argument("--confirm", action="store_true", help="demande une confirmation avant chaque mouvement")
    ap.add_argument("--no-live", action="store_true", help="pas de fenêtre de retour vidéo")
    ap.add_argument("--fake", action="store_true", help="bras simulé")
    ap.add_argument("--images", default=None, help="dossier de paires (left/, right/) à la place des caméras")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = files.load_config(args.config)
    rcfg, vis = cfg["robot"], dict(cfg["vision"])
    if args.weights:
        vis["weights"] = args.weights
    args.table_ref = float(rcfg.get("table_z", 0.046))
    cal = calib.load(cfg)
    if cal["T_gripper_camL"] is None:
        raise SystemExit("Pas de calibration main-oeil : lancer 4_hand_eye.py solve --save")
    X = cal["T_gripper_camL"]
    offset = np.asarray(rcfg.get("vision_offset_mm", (0, 0, 0)), float) / 1000
    depth = stereo.make_depth(cal, args.zmin, args.zmax, method=vis.get("matcher", "sgbm"))
    seg = segment.get(vis, args.seg)
    seg_name = args.seg or vis.get("segment", "yolo")
    log = {"t": files.stamp(), "seg": seg_name, "offset_mm": (offset * 1000).tolist()}
    log_dir = files.resolve(LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = log["t"]

    at_rest = False
    with robot.session(rcfg, args.fake) as bot, cam.source(cfg["camera"], args.images) as grab:
        k_ = bot["kin"]
        bot["q_cmd"] = robot.read_q(bot)  # le retour vidéo reprojette la cible avec les angles commandés
        pv = ui.start_preview(grab, cal, bot, X, display=not args.no_live)
        try:
            # 1. pose d'observation
            if args.here:
                input("TENEZ LE BRAS : le couple va être coupé. Entrée...")
                robot.release(bot)
                pv["status"] = "placer le bras : [espace] valider, [q] annuler"
                print("Place la caméra au-dessus des vis (20-30 cm), puis [ESPACE] dans la fenêtre. [q] annule.")
                if ui.wait_key(pv, " q") == "q":
                    return
                q_obs = robot.hold(bot)
            else:
                robot.hold(bot)
                if args.obs_q is not None:
                    q_obs = np.array(args.obs_q)
                else:
                    ocfg = rcfg.get("observation", {})
                    aim = np.array([*ocfg.get("target_xy", (0.056, -0.168)), args.table_ref])
                    # posture de référence fixe (et non la position courante) : même pose à chaque essai
                    hint = np.array(ocfg.get("q_hint", (20.0, -40.0, 0.0, 95.0, 95.0)), float)
                    q_obs = kin.look_at(k_, X, aim, float(ocfg.get("distance", 0.26)), hint, z_min=bot["z_min"] + 0.05)
                    print(f"Pose d'observation automatique : la caméra vise {np.round(aim * 1000)} mm (base) "
                          f"à {ocfg.get('distance', 0.26) * 100:.0f} cm")
                if not confirm(args, f"Aller à la pose d'observation {np.round(q_obs, 1)} ?"):
                    return
                pv["status"] = "vers la pose d'observation"
                robot.move_q(bot, q_obs, speed_deg_s=args.speed, check=False)

            # 2. vue large
            pv["status"] = "analyse vue large"
            img_l, img_r, q = capture(bot, pv, args.settle)
            scene = measure.analyse_pair(depth, seg, img_l, img_r, vis["gripper_box"])
            target = locate(scene, cal, q, k_, X, offset, args)
            cv2.imwrite(str(log_dir / f"{stamp}_vue_large_G.png"), img_l)
            cv2.imwrite(str(log_dir / f"{stamp}_vue_large_D.png"), img_r)
            if target is None:
                raise SystemExit("Aucune vis mesurable dans la vue large")
            pv["panel"] = ui.analysis_panel(scene, target, "vue large")
            pv["target"], pv["status"] = target["grasp"], "vers la vue rapprochee"
            print(f"Vue large : vis L {target['length_mm']:.1f} mm, tige {target['shank_mm']:.1f}, "
                  f"tête {target['head_mm']:.1f} | saisie {np.round(target['grasp'] * 1000, 1)} mm (base), "
                  f"table z {target['table_z'] * 1000:.1f} mm")
            log.update(q_obs=q.round(3).tolist(), wide=loggable(target))

            # 3. vue rapprochée
            if not args.no_close_view:
                q_cv = kin.look_at(k_, X, target["center"], args.close_dist, q, z_min=bot["z_min"])
                if confirm(args, f"Vue rapprochée à {args.close_dist * 100:.0f} cm (q = {np.round(q_cv, 1)}) ?"):
                    robot.move_q(bot, q_cv, speed_deg_s=args.speed)
                    pv["status"] = "analyse vue rapprochee"
                    img_l, img_r, q = capture(bot, pv, args.settle)
                    scene = measure.analyse_pair(depth, seg, img_l, img_r, vis["gripper_box"])
                    cv2.imwrite(str(log_dir / f"{stamp}_vue_rapprochee_G.png"), img_l)
                    cv2.imwrite(str(log_dir / f"{stamp}_vue_rapprochee_D.png"), img_r)
                    close = locate(scene, cal, q, k_, X, offset, args, near_base=target["grasp"])
                    if close is None:
                        print("Vis non retrouvée en vue rapprochée : on garde la mesure de la vue large")
                    else:
                        moved = np.linalg.norm(close["grasp"] - target["grasp"]) * 1000
                        print(f"Vue rapprochée : saisie {np.round(close['grasp'] * 1000, 1)} mm (écart avec la vue "
                              f"large {moved:.1f} mm), L {close['length_mm']:.1f} mm")
                        pv["panel"] = ui.analysis_panel(scene, close, "vue rapprochee")
                        target = close
                        pv["target"] = close["grasp"]
                        log["close"] = loggable(close)
                        log["q_close"] = q.round(3).tolist()

            # garde-fou : la table vue par la caméra doit être là où on l'a mesurée au toucher
            if abs(target["table_z"] - args.table_ref) > args.table_tol and not args.fake:
                raise SystemExit(f"Table vue à z = {target['table_z'] * 1000:.0f} mm au lieu de {args.table_ref * 1000:.0f} mm "
                                 f"(config) : calibration, caméras ou angles incohérents, saisie annulée")

            # 4. saisie : pince verticale, mors fermant en travers de la tige (axe x du TCP
            #    perpendiculaire à la vis) ; lacet +-180° selon ce que l'IK atteint
            g = target["grasp"]
            # sécurité relative à la table mesurée à l'instant (le garde-fou table_tol a vérifié
            # qu'elle est cohérente avec la config) : le TCP ne descend jamais à moins de 1 mm
            bot["z_min"] = min(bot["z_min"], target["table_z"] + 0.001)
            z_grasp = max(target["table_z"] + args.grasp_height, bot["z_min"])
            yaw0 = float(np.degrees(np.arctan2(target["axis"][1], target["axis"][0]))) + 90.0
            T_pre = T_grasp = None
            for yaw in (yaw0, yaw0 + 180.0):
                Tp = make_T(rot_z(yaw), [g[0], g[1], z_grasp + args.approach])
                Tg = make_T(rot_z(yaw), [g[0], g[1], z_grasp])
                if robot.reachable(bot, Tp) and robot.reachable(bot, Tg):
                    T_pre, T_grasp = Tp, Tg
                    break
            if T_pre is None:
                raise SystemExit("Point de saisie hors d'atteinte (pince verticale) : rapprocher la vis du robot")
            log["grasp_target_mm"] = (T_grasp[:3, 3] * 1000).round(1).tolist()
            # ouverture réduite : un grand arc du mors mobile touche la table et soulève le bras
            robot.gripper(bot, args.pick_open if args.pick_open is not None
                          else float(rcfg.get("gripper", {}).get("pick_open", bot["grip_open"])))
            if not confirm(args, f"Pré-approche à {args.approach * 100:.0f} cm au-dessus de la vis ?"):
                return
            pv["status"] = "pre-approche"
            robot.move_pose(bot, T_pre, speed_deg_s=args.speed)
            if args.dry_run:
                pv["status"] = "dry-run : verifier les mors"
                print("--dry-run : arrêt 5 s à la pré-approche. Vérifie que les mors sont en travers de la tige.")
                time.sleep(5)
                pv["status"] = "retour au repos"
                at_rest = go_rest(bot, rcfg, args)
                return
            if not confirm(args, f"Descendre à {z_grasp * 1000:.0f} mm (table {target['table_z'] * 1000:.0f} mm) et saisir ?"):
                return
            pv["status"] = "descente"
            robot.move_pose(bot, T_grasp, speed_deg_s=args.speed / 2)
            pv["status"] = "fermeture"
            robot.gripper(bot, bot["grip_closed"])
            grip = robot.read_gripper(bot)
            held = grip > bot["grip_closed"] + 2.0  # mors bloqués par la pièce
            print(f"Pince : position {grip:.1f} (consigne {bot['grip_closed']}) -> "
                  f"{'pièce probablement tenue' if held else 'pince fermée à vide ?'}")
            log["gripper_after_close"] = grip
            pv["status"], pv["target"] = "remontee", None
            robot.move_pose(bot, T_pre, speed_deg_s=args.speed / 2)

            # 5. dépose puis repos
            pv["status"] = "depose"
            robot.move_q(bot, q_obs, speed_deg_s=args.speed, check=False)
            if confirm(args, "Ouvrir la pince (dépose) ?"):
                robot.gripper(bot, bot["grip_open"])
            pv["status"] = "retour au repos"
            at_rest = go_rest(bot, rcfg, args)
            pv["status"] = "termine"
            log["result"] = (input("Résultat (ok / rate / double / autre, Entrée = non noté) : ").strip()
                             if not args.fake else "simulé")
        finally:
            ui.stop_preview(pv)
            files.append_jsonl(log_dir / "pick_log.jsonl", log)
            print(f"-> journal {log_dir / 'pick_log.jsonl'}")
            if not args.fake and not at_rest:  # au repos, le bras replié tient seul
                input("TENEZ LE BRAS : le couple va être coupé. Entrée pour terminer...")


if __name__ == "__main__":
    main()
