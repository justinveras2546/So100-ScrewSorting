"""Étape 4 — calibration main-oeil (eye-in-hand) : pilotage du bras + cv2.calibrateHandEye.

Mire FIXE sur la table pendant toute la session. Caméra de référence : la GAUCHE.

Sous-commandes
--------------
teach    Couple coupé, tu places le bras à la main. [ESPACE] : le bras se bloque sur place
         (couple réactivé sans à-coup), attend qu'il soit immobile, prend une paire stéréo
         et lit les angles. [r] : recoupe le couple (TENIR LE BRAS). [q] : fin.
         -> data/hand_eye/<date>/ (left/, right/, poses.json)
collect  Rejoue automatiquement les poses d'une session teach (bras immobile à chaque
         prise). --repeat N repasse N fois : mesure la répétabilité du bras.
solve    Hors ligne : PnP de la mire + FK du bras -> cv2.calibrateHandEye (méthodes de
         lib/calib.py HAND_EYE, ou hand_eye.method de la config) ; compare la cohérence et
         enregistre T_gripper_camL dans calib/hand_eye.npz. --kinematic : ajuste en plus les
         offsets épaule/coude/poignet (ajustement de faisceaux) et, avec --save, les écrit
         dans config.yaml.
touch    Validation physique : détecte un coin de la mire, envoie la pince juste au-dessus.
         Tu mesures l'écart à la règle (-> data/touch/touch_log.jsonl).

Conseils (guidelines 4.3) : 15 à 20 poses, rotations >= 30° sur plusieurs axes
(pas seulement wrist_roll), mire entière dans l'image gauche, distances variées.

Exemples
--------
  python 4_hand_eye.py teach
  python 4_hand_eye.py collect --poses data/hand_eye/20261117_150000/poses.json --repeat 2
  python 4_hand_eye.py solve data/hand_eye/20261117_150000 --save
  python 4_hand_eye.py solve data/hand_eye/20261117_150000 --kinematic
  python 4_hand_eye.py touch --corner 0
  (--fake : bras simulé, --images data/stereo : paires d'un dossier à la place des caméras)
"""

import argparse
import datetime as dt
import json
import re
import time

import cv2
import numpy as np

from lib import board, calib, cam, files, kin, robot, ui
from lib.geom import make_T, rot_angle_deg, rot_z, transform_points, yaw_deg
from lib.kin import ARM_JOINTS

SESSIONS = "data/hand_eye"


# ----------------------------------------------------------------------
# Outils communs
# ----------------------------------------------------------------------
def load_calib_or_none(cfg: dict):
    return calib.load(cfg) if files.resolve(cfg["calib"]["stereo"]).exists() else None


def record(folder, meta: dict, img_l, img_r, q, gripper, pose_id: int, board_seen: bool) -> int:
    """Enregistre une paire + les angles ; poses.json est réécrit à chaque prise."""
    k = len(meta["poses"]) + 1
    cv2.imwrite(str(folder / "left" / f"left_{k:04d}.png"), img_l)
    cv2.imwrite(str(folder / "right" / f"right_{k:04d}.png"), img_r)
    meta["poses"].append({"index": k, "pose_id": pose_id, "q_arm": np.asarray(q).tolist(), "gripper": gripper,
                          "board_seen": board_seen, "t": dt.datetime.now().isoformat(timespec="seconds")})
    (folder / "poses.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return k


def new_meta(source: str) -> dict:
    return {"source": source, "date": dt.datetime.now().isoformat(timespec="seconds"), "poses": []}


def capture_static(bot, grab, settle_s: float):
    """Attend que le bras soit immobile, puis prend la paire et lit les angles RÉELS."""
    time.sleep(settle_s)
    q_before = robot.read_q(bot)
    img_l, img_r = grab(3)
    q = robot.read_q(bot)
    moved = float(np.max(np.abs(q - q_before)))
    if moved > 0.5:
        print(f"  ATTENTION : le bras a bougé de {moved:.2f}° pendant la prise")
    return img_l, img_r, q


# ----------------------------------------------------------------------
# teach : bras guidé à la main
# ----------------------------------------------------------------------
def cmd_teach(args, cfg) -> None:
    b, cal = cfg["board"], load_calib_or_none(cfg)
    folder = files.new_session(SESSIONS)
    meta = new_meta("teach")
    print(f"Session : {folder}")
    print("TENEZ LE BRAS : le couple va être coupé.")
    input("Entrée pour commencer...")
    held = False
    with robot.session(cfg["robot"], args.fake, with_kin=False) as bot, cam.source(cfg["camera"], args.images) as grab:
        robot.release(bot)
        try:
            while True:
                img_l, _ = grab(0)
                view = board.view(img_l, b)
                state = "BLOQUE ([r] relacher)" if held else "LIBRE ([espace] bloquer+capturer)"
                cv2.imshow("hand-eye teach (gauche)", ui.board_overlay(img_l, view, cal, [
                    f"{len(meta['poses'])} poses   bras {state}   [q] fin"]))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("r") and held:
                    robot.release(bot)
                    held = False
                    print("Couple coupé.")
                if key == ord(" "):
                    if not held:
                        robot.hold(bot)
                        held = True
                    img_l, img_r, q = capture_static(bot, grab, args.settle)
                    view = board.view(img_l, b)
                    k = record(folder, meta, img_l, img_r, q, robot.read_gripper(bot), len(meta["poses"]),
                               view is not None)
                    print(f"pose {k} : q = {np.round(q, 1)}" + ("" if view else "  (mire NON vue : inutilisable)"))
        finally:
            cv2.destroyAllWindows()
            if not held:
                print("Fin : le bras est bloqué sur sa position actuelle.")
                robot.hold(bot)
    print(f"{len(meta['poses'])} poses -> {folder / 'poses.json'}")


# ----------------------------------------------------------------------
# collect : rejeu automatique
# ----------------------------------------------------------------------
def cmd_collect(args, cfg) -> None:
    b = cfg["board"]
    src = json.loads(files.resolve(args.poses).read_text(encoding="utf-8"))
    poses = [p for p in src["poses"] if p.get("board_seen", True)]
    print(f"{len(poses)} poses à rejouer x {args.repeat}, vitesse max {args.speed}°/s")
    folder = files.new_session(SESSIONS)
    meta = new_meta(f"collect:{args.poses}")
    if not args.fake and not ui.confirm("Le bras va bouger seul. Zone dégagée, main sur l'alimentation ?"):
        return
    with robot.session(cfg["robot"], args.fake, with_kin=False) as bot, cam.source(cfg["camera"], args.images) as grab:
        robot.hold(bot)
        try:
            for r in range(args.repeat):
                for p in poses:
                    target = np.array(p["q_arm"], float)
                    robot.move_q(bot, target, speed_deg_s=args.speed, check=False)
                    img_l, img_r, q = capture_static(bot, grab, args.settle)
                    view = board.view(img_l, b)
                    err = float(np.max(np.abs(q - target)))
                    k = record(folder, meta, img_l, img_r, q, robot.read_gripper(bot), p["pose_id"], view is not None)
                    print(f"[{r + 1}/{args.repeat}] pose {p['pose_id']:2d} -> image {k:3d}  "
                          f"écart consigne {err:.2f}°" + ("" if view else "  MIRE NON VUE"))
        except KeyboardInterrupt:
            print("Interrompu : le bras reste sur place.")
    print(f"-> {folder}")


# ----------------------------------------------------------------------
# solve : calcul hors ligne
# ----------------------------------------------------------------------
def load_session(folder, b: dict, cal: dict, k_: dict, max_reproj: float) -> list[dict]:
    meta = json.loads((folder / "poses.json").read_text(encoding="utf-8"))
    out = []
    for p in meta["poses"]:
        k = p["index"]
        name = f"{folder.name}/{k:04d}"
        view = board.view(cv2.imread(str(folder / "left" / f"left_{k:04d}.png")), b, name)
        if view is None:
            print(f"  {name} : mire non détectée, ignorée")
            continue
        T_cb, err = calib.board_pose(view, cal["K1"], cal["D1"], cal["model"])
        if err > max_reproj:
            print(f"  {name} : reprojection PnP {err:.2f} px > {max_reproj}, ignorée")
            continue
        q = np.array(p["q_arm"], dtype=float)
        out.append({"name": name, "pose_id": (folder.name, p["pose_id"]), "T_bg": kin.fk(k_, q), "T_cb": T_cb,
                    "q": q, "view": view, "pnp_err": err})
    return out


def cmd_solve(args, cfg) -> None:
    b = cfg["board"]
    cal = calib.load(cfg, hand_eye=False)  # il faut la calibration stéréo/intrinsèque d'abord
    k_ = kin.load(cfg["robot"]["kinematics"])  # seule la FK sert ici
    data = []
    for s in args.sessions:
        data += load_session(files.resolve(s), b, cal, k_, args.max_reproj)
    if len(data) < 3:
        raise SystemExit(f"{len(data)} vues utilisables : il en faut au moins 3 (15-20 conseillées)")
    T_bg = [d["T_bg"] for d in data]
    T_cb = calib.fix_chessboard_flips(T_bg, [d["T_cb"] for d in data], b)

    div = calib.motion_diversity(T_bg)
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

    method = args.method or cfg.get("hand_eye", {}).get("method", "all")
    methods = list(calib.HAND_EYE) if method == "all" else [method]
    results = {}
    print(f"\n{'méthode':<11s} {'t_gripper_cam (mm)':>28s} {'disp. pos':>10s} {'max':>7s} {'disp. rot':>9s} {'reproj':>7s}")
    for m in methods:
        try:
            T_gc = calib.calibrate_hand_eye(T_bg, T_cb, m)
        except cv2.error as e:  # ex. Andreff sur des données mal conditionnées
            print(f"{m:<11s} échec : {str(e).split('error:')[-1].strip()[:80]}")
            continue
        c = calib.hand_eye_consistency(T_bg, T_cb, T_gc)
        # reprojection de la mire moyenne (repère base) dans chaque image, via toute la chaîne
        errs = []
        for d, bg in zip(data, T_bg):
            T_cam_board = np.linalg.inv(bg @ T_gc) @ c["T_base_board"]
            rvec = cv2.Rodrigues(T_cam_board[:3, :3])[0]
            proj = calib.project_points(d["view"]["obj_pts"], rvec, T_cam_board[:3, 3], cal["K1"], cal["D1"], cal["model"])
            errs.append(np.sqrt(np.mean(np.sum((proj - d["view"]["img_pts"]) ** 2, axis=1))))
        c["reproj_px"] = float(np.sqrt(np.mean(np.square(errs))))
        results[m] = (T_gc, c)
        print(f"{m:<11s} {str(np.round(T_gc[:3, 3] * 1000, 1)):>28s} {c['pos_rms_mm']:8.2f}mm "
              f"{c['pos_max_mm']:5.1f}mm {c['rot_rms_deg']:7.2f}° {c['reproj_px']:6.1f}px")

    if not results:
        raise SystemExit("Aucune méthode n'a abouti : poses trop peu variées ou données incohérentes")
    best = min(results, key=lambda m: results[m][1]["pos_rms_mm"])
    T_gc, c = results[best]
    print(f"\nMeilleure cohérence : {best}")
    print(f"T_gripper_camL =\n{np.round(T_gc, 4)}")
    worst = np.argsort(-c["per_view_mm"])[:3]
    print("Vues les moins cohérentes : " + ", ".join(f"{data[i]['name']} ({c['per_view_mm'][i]:.1f} mm)" for i in worst))
    if args.kinematic:
        T_gc, best = kinematic_refinement(args, data, T_cb, k_, cal, T_gc, c["T_base_board"], best)
    if args.save:
        path = files.resolve(cfg["calib"]["hand_eye"])
        calib.save_hand_eye(path, T_gc, best)
        print(f"-> enregistré dans {path}")
    else:
        print("(ajouter --save pour l'enregistrer)")


KIN_JOINTS = (1, 2, 3)  # shoulder_lift, elbow_flex, wrist_flex (pan et roll : non identifiables)


def kinematic_refinement(args, data, T_cb, k_, cal, X0, T_bb0, method):
    """Ajustement de faisceaux : X seul, puis X + offsets (épaule, coude, poignet).

    Compare la dispersion de la mire et l'erreur en validation croisée (chaque vue prédite par
    un ajustement fait sans elle). Avec --save, écrit aussi les nouveaux offsets dans config.yaml.
    """
    q_list = [d["q"] for d in data]
    views = [d["view"] for d in data]
    K, D, model = cal["K1"], cal["D1"], cal["model"]
    fk = lambda q: kin.fk(k_, q)  # noqa: E731

    def board_spread(X, dq, T_bb, idx):
        """Écart (mm) entre la mire vue par chaque vue idx (FK · X · PnP) et la mire ajustée."""
        return np.array([np.linalg.norm((fk(q_list[i] + dq) @ X @ T_cb[i])[:3, 3] - T_bb[:3, 3]) * 1000 for i in idx])

    print("\nCalibration cinématique (ajustement de faisceaux sur les coins de la mire)")
    print(f"{'modèle':<26s} {'reproj':>7s} {'disp. mire':>11s} {'valid. croisée':>15s}  d_offsets (°)")
    out = {}
    for name, joints in (("main-oeil seul", ()), ("main-oeil + offsets", KIN_JOINTS)):
        r = calib.refine_hand_eye_kinematics(fk, q_list, views, K, D, model, X0, T_bb0, joints, args.prior_deg)
        all_idx = range(len(views))
        disp = board_spread(r["X"], r["dq"], r["T_base_board"], all_idx)
        loo = []
        for i in all_idx:  # validation croisée « une vue laissée de côté »
            keep = [j for j in all_idx if j != i]
            ri = calib.refine_hand_eye_kinematics(fk, [q_list[j] for j in keep], [views[j] for j in keep],
                                                  K, D, model, r["X"], r["T_base_board"], joints, args.prior_deg)
            loo.append(board_spread(ri["X"], ri["dq"], ri["T_base_board"], [i])[0])
        out[name] = r
        dq_txt = ", ".join(f"{r['dq'][j]:+.2f}" for j in joints) if joints else "-"
        print(f"{name:<26s} {r['rms_px']:6.2f}px {np.sqrt(np.mean(disp ** 2)):8.1f} mm "
              f"{np.sqrt(np.mean(np.square(loo))):11.1f} mm   {dq_txt}")

    r = out["main-oeil + offsets"]
    print(f"\nT_gripper_camL (main-oeil + offsets) : t = {np.round(r['X'][:3, 3] * 1000, 1)} mm")
    new_off = k_["offsets"] - r["dq"]  # FK(q + dq) = FK avec offset - dq
    print("offsets_deg proposés : " + ", ".join(f"{n}: {o:.2f}" for n, o in zip(ARM_JOINTS, new_off)))
    if args.save:
        write_offsets(files.resolve(args.config or "config.yaml"), new_off)
    return r["X"], method + "+cinematique"


def write_offsets(path, offsets) -> None:
    """Remplace la ligne offsets_deg de la config (les commentaires sont conservés)."""
    text = path.read_text(encoding="utf-8")
    vals = ", ".join(f"{n}: {o:.2f}" for n, o in zip(ARM_JOINTS, offsets))
    new, n = re.subn(r"^(\s*)offsets_deg: \{[^}]*\}",
                     lambda m: f"{m.group(1)}# offsets ajustés par calibration cinématique le "
                               f"{dt.date.today().isoformat()}\n{m.group(1)}offsets_deg: {{{vals}}}",
                     text, count=1, flags=re.M)
    if n != 1:
        raise SystemExit(f"Ligne offsets_deg introuvable dans {path}")
    path.write_text(new, encoding="utf-8")
    print(f"-> offsets écrits dans {path}")


# ----------------------------------------------------------------------
# touch : validation physique
# ----------------------------------------------------------------------
def pick_corner(view, wanted, img_shape):
    """Coin visé : `wanted` s'il est vu ; sans `wanted`, le coin vu le plus proche du centre de l'image."""
    if view is None:
        return None
    ids = view["ids"].tolist()
    if wanted is not None:
        return wanted if wanted in ids else None
    centre = np.array([img_shape[1] / 2, img_shape[0] / 2])
    return int(ids[int(np.argmin(np.linalg.norm(view["img_pts"] - centre, axis=1)))])


def cmd_touch(args, cfg) -> None:
    b, rcfg = cfg["board"], cfg["robot"]
    cal = calib.load(cfg)
    if cal["T_gripper_camL"] is None:
        raise SystemExit("Pas de main-oeil : lancer 'solve --save' d'abord")
    obs = rcfg.get("scan_poses", [])[args.obs] if args.obs_q is None else args.obs_q
    with robot.session(rcfg, args.fake) as bot, cam.source(cfg["camera"], args.images) as grab:
        k_ = bot["kin"]
        try:
            if args.here:  # pose d'observation = celle où l'on place le bras à la main
                input("TENEZ LE BRAS : le couple va être coupé. Entrée...")
                robot.release(bot)
                print("Place le bras pour voir la mire (aperçu), puis [ESPACE] dans la fenêtre : le bras se bloque. [q] annule.")
                while True:
                    img_l, _ = grab(0)
                    view = board.view(img_l, b)
                    corner = pick_corner(view, args.corner, img_l.shape)
                    vis = img_l.copy()
                    if corner is not None:  # coin visé entouré en rouge
                        x, y = view["img_pts"][view["ids"].tolist().index(corner)]
                        cv2.circle(vis, (int(x), int(y)), 22, (0, 0, 255), 4)
                    msg = (f"coin {corner} VISE" if corner is not None else
                           f"coin {args.corner} NON VU" if args.corner is not None else "MIRE NON VUE")
                    cv2.imshow("touch (gauche)", ui.board_overlay(vis, view, cal, [msg + "   [espace] bloquer + mesurer   [q] annuler"]))
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        cv2.destroyAllWindows()
                        return
                    if key == ord(" "):
                        if corner is not None:
                            break
                        seen = [] if view is None else sorted(view["ids"].tolist())
                        print(f"ESPACE refusé : coin {args.corner} non visible (coins vus : {seen})")
                cv2.destroyAllWindows()
                obs = robot.hold(bot)
            else:
                robot.hold(bot)
                if not args.fake and not ui.confirm(f"Aller à la pose d'observation {np.round(obs, 1)} ?"):
                    return
                robot.move_q(bot, obs, check=False)
            img_l, _, q = capture_static(bot, grab, args.settle)
            view = board.view(img_l, b)
            corner = pick_corner(view, args.corner, img_l.shape)
            if corner is None:
                seen = [] if view is None else sorted(view["ids"].tolist())
                raise SystemExit(f"Coin {args.corner} non détecté dans l'image gauche (coins vus : {seen})")
            T_cb, err = calib.board_pose(view, cal["K1"], cal["D1"], cal["model"])
            if not np.isfinite(err):
                raise SystemExit("Pose de la mire indéterminée (trop peu de coins visibles) : mieux cadrer la mire")
            T_base_cam = kin.fk(k_, q) @ cal["T_gripper_camL"]
            p_raw = transform_points(T_base_cam @ T_cb, board.object_points(b)[corner])[0]
            offset = np.zeros(3) if args.no_offset else np.asarray(rcfg.get("vision_offset_mm", (0, 0, 0)), float) / 1000
            p = p_raw + offset
            print(f"Coin {corner} estimé dans le repère base : {np.round(p_raw * 1000, 1)} mm (PnP {err:.2f} px)"
                  + (f", corrigé de {np.round(offset * 1000, 1)} mm" if offset.any() else ""))
            # Pour toucher un point, le lacet de la pince est libre : on garde l'actuel, sinon un
            # lacet tourné de 180 ou 90 deg (butées de wrist_roll), le premier que l'IK atteint.
            yaw0 = yaw_deg(kin.fk(k_, q))
            yaw = next((y for y in (yaw0, yaw0 + 180, yaw0 + 90, yaw0 - 90)
                        if all(robot.reachable(bot, make_T(rot_z(y), p + np.array([0, 0, h])))
                               for h in (args.hover, args.touch_height))), None)
            if yaw is None:
                raise SystemExit("Coin hors d'atteinte pince verticale : rapprocher la mire du robot (< 24 cm de l'axe)")
            stamp = files.stamp()
            rec = {"t": stamp, "corner": corner, "q_obs": q.round(3).tolist(),
                   "corner_base_mm": (p_raw * 1000).round(1).tolist(), "offset_mm": (offset * 1000).round(1).tolist(),
                   "pnp_px": round(err, 3), "n_corners": int(len(view["ids"])),
                   "board_dist_mm": round(float(T_cb[2, 3]) * 1000, 1), "yaw_deg": round(float(yaw), 1), "moves": []}
            for h, label in ((args.hover, "au-dessus"), (args.touch_height, "au contact")):
                T = make_T(rot_z(yaw), p + np.array([0, 0, h]))
                if not args.fake and not ui.confirm(f"Descendre {label} (z + {h * 1000:.0f} mm) ?"):
                    break
                robot.move_pose(bot, T, speed_deg_s=args.speed)
                time.sleep(args.settle)
                q_r = robot.read_q(bot)  # angles réellement atteints (le servo peut rester en deçà)
                rec["moves"].append({"h_mm": round(h * 1000, 1), "target_mm": (T[:3, 3] * 1000).round(1).tolist(),
                                     "q": q_r.round(3).tolist(),
                                     "fk_tcp_mm": (kin.fk(k_, q_r)[:3, 3] * 1000).round(1).tolist()})
            print("Mesure à la règle, puis réponds (Entrée = non mesuré) :")
            rec["measured"] = {
                "height_above_board_mm": ui.ask_float("  hauteur du bout des doigts au-dessus de la mire (mm) : "),
                "horizontal_mm": ui.ask_float("  écart horizontal au coin (mm) : "),
                "direction": input("  direction de l'écart (avant / arriere / gauche / droite, vu du robot) : ").strip(),
                "right_corner": input("  bon coin ? [o/n] : ").strip().lower() in ("o", "oui", "y"),
                "note": input("  remarque (pose d'observation...) : ").strip()}
            log_dir = files.resolve("data/touch")
            log_dir.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(log_dir / f"touch_{stamp}.png"), img_l)
            files.append_jsonl(log_dir / "touch_log.jsonl", rec)
            print(f"-> essai enregistré dans {log_dir / 'touch_log.jsonl'} (+ image touch_{stamp}.png)")
            robot.move_pose(bot, make_T(rot_z(yaw), p + np.array([0, 0, args.hover])), speed_deg_s=args.speed)
            robot.move_q(bot, obs, check=False)
        finally:
            # LeRobot coupe le couple à la déconnexion : le bras retombe
            input("TENEZ LE BRAS : le couple va être coupé. Entrée pour terminer...")


# ----------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="bras simulé")
    ap.add_argument("--images", default=None, help="dossier de paires (left/, right/) à la place des caméras")
    ap.add_argument("--config", default=None)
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
    s.add_argument("--method", default=None, choices=["all", *calib.HAND_EYE], help="défaut : hand_eye.method de la config")
    s.add_argument("--max-reproj", type=float, default=2.0, help="rejette les vues dont le PnP dépasse (px)")
    s.add_argument("--save", action="store_true")
    s.add_argument("--kinematic", action="store_true",
                   help="ajuste aussi les offsets épaule/coude/poignet (calibration cinématique)")
    s.add_argument("--prior-deg", type=float, default=5.0, help="a priori sur les corrections d'offset (°)")

    v = sub.add_parser("touch", help="validation : pince sur un coin de la mire")
    v.add_argument("--corner", type=int, default=None, help="id du coin visé (défaut : le plus central vu)")
    v.add_argument("--obs", type=int, default=0, help="indice de robot.scan_poses")
    v.add_argument("--obs-q", type=float, nargs=5, default=None, help="ou 5 angles d'observation (°)")
    v.add_argument("--here", action="store_true", help="pose d'observation = bras placé à la main au départ")
    v.add_argument("--no-offset", action="store_true", help="ignore robot.vision_offset_mm")
    v.add_argument("--hover", type=float, default=0.03, help="hauteur d'approche (m)")
    v.add_argument("--touch-height", type=float, default=0.003, help="hauteur finale au-dessus du coin (m)")
    v.add_argument("--speed", type=float, default=15.0)
    v.add_argument("--settle", type=float, default=1.0)

    args = ap.parse_args()
    cfg = files.load_config(args.config)
    {"teach": cmd_teach, "collect": cmd_collect, "solve": cmd_solve, "touch": cmd_touch}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
