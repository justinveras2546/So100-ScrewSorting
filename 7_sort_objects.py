"""Étape 7 — objets appris par photos (« teach and sort ») : apprendre, reconnaître, ranger.

Reconnaissance DINOv2 (lib/objects.py) : installer les dépendances `recognition` et lancer
une fois tools/download_object_encoder.py. Les objets sont séparés de la table par différence
avec une photo de la scène VIDE prise de la même pose (--background).

Sous-commandes :
  teach   ajoute une photo de référence d'un objet (nom, bac, hauteur de saisie, ouverture)
  bin     enregistre une pose de dépose (angles driver mesurés) pour un bac
  scan    reconnaît et situe les objets d'une paire enregistrée          (aucun moteur)
  live    sans --execute : caméras seulement, aucun moteur
          avec --execute --target NOM : UNE prise supervisée

Prise (live --execute) : le bras reste à sa pose actuelle (pas de pose d'observation
automatique : la scène vide doit avoir été prise d'ici). Il faut taper CONNECT puis PICK ;
la cible doit être reconnue une seule fois, la scène est reprise après relecture du plan et
la prise est annulée si la cible a bougé de plus de 3 mm ou le bras de plus de 0,5°. Tout le
trajet (points et interpolation) est vérifié avant le premier mouvement : butées, workspace
(robot.check_q), rotation du poignet (robot.wrist_roll). Pince verticale, mors en travers de
l'axe principal de l'objet, descente verticale à la hauteur apprise, remontée, retour à la pose
d'observation, dépose, retour. Bac : pose apprise avec `bin`, sinon le marqueur ArUco du bac
de même nom dans bins.boxes (config.yaml), vu dans la paire d'observation, et la dépose de
6_pick.py (pince éventuellement inclinée, poignet sans rotation).

Exemples :
  python 7_sort_objects.py teach --name gourde --bin A --image ref.png --background vide.png --grasp-height-mm 8
  python 7_sort_objects.py scan --left g.png --right d.png --background vide_g.png
  python 7_sort_objects.py live --background vide_g.png --target gourde --execute
"""

import argparse
import importlib
import json
from types import SimpleNamespace

import cv2
import numpy as np

from lib import calib, cam, files, kin, markers, objects, robot, stereo
from lib.geom import make_T, rot_z

STEP_DEG = .1          # pas max d'interpolation pour la vérification du trajet (deg)
SPEED = 10.0           # vitesse articulaire de la prise (deg/s)
MAX_TRACKING = 3.0     # écart max (deg) consigne / position lue après chaque mouvement
                       #   (6_pick.py prévient au-delà de 3° : le bras s'arrête avant la consigne sous son poids)


# ======================================================================
# Planification et exécution d'une prise
# ======================================================================
def validate_path(bot: dict, waypoints) -> None:
    """Vérifie chaque point ET l'interpolation entre points AVANT tout mouvement :
    butées articulaires et workspace du TCP (pas de détection de collision du bras entier)."""
    lo, hi = kin.bounds_deg(bot["kin"])
    qs = [np.asarray(q, float) for q in waypoints]
    if any(q.shape != (5,) or not np.isfinite(q).all() for q in qs):
        raise ValueError("Cinq angles driver finis attendus par point")
    for q in qs:
        if np.any(q < lo) or np.any(q > hi):
            raise ValueError("Butée articulaire dépassée")
        robot.check_q(bot, q)
    for a, b in zip(qs, qs[1:]):
        # au moins aussi fin que l'exécution (10°/s à 30 Hz), points intermédiaires compris
        n = max(2, int(np.ceil(np.max(abs(b - a)) / STEP_DEG)) + 1)
        for t in np.linspace(0, 1, n):
            robot.check_q(bot, a + (b - a) * t)


def roll_dev(q, roll_ref: float) -> float:
    """Rotation du poignet (deg) par rapport à sa position de référence (câble de la caméra)."""
    return abs((q[4] - roll_ref + 180.0) % 360.0 - 180.0)


def plan_pick(bot: dict, result: dict, lib: dict, q_obs, table_z: float, drop: list, approach: float = .05,
              roll_ref: float = 100.0, roll_max: float = 90.0) -> dict:
    """Trajet articulaire complet d'une prise ; `drop` = angles jusqu'au point de dépose
    ([pose du bac] ou [pré-approche, dépose]). ValueError si aucun trajet n'est valide."""
    if not result.get("name") or not result.get("localization"):
        raise ValueError("Reconnaissance et position doivent toutes deux avoir réussi")
    loc = result["localization"]
    if loc["base_xyz_m"] is None:
        raise ValueError("Transformation caméra -> base nécessaire pour saisir")
    obj = lib["data"]["objects"][result["name"]]
    height = obj.get("grasp_height_mm")
    if height is None:
        raise ValueError("Apprendre une hauteur de saisie (teach --grasp-height-mm) avant une prise réelle")
    if not drop:
        raise ValueError("Pose de dépose du bac inconnue")
    xyz = np.array(loc["base_xyz_m"], float)
    # la surface visible doit correspondre à un objet posé sur la table (pas de rayon de vis supposé)
    if not table_z - .003 <= xyz[2] <= table_z + .15:
        raise ValueError("Hauteur de l'objet incohérente avec la table calibrée")
    z = table_z + height / 1000
    if z < bot["z_min"] or z > xyz[2] + .005:
        raise ValueError("Hauteur de saisie apprise hors de l'objet ou sous la table")
    axis = np.array(loc["axis_base"])
    yaw = np.degrees(np.arctan2(axis[1], axis[0])) + 90  # mors en travers de l'axe principal
    k_, q0 = bot["kin"], np.asarray(q_obs, float)
    drop = [np.asarray(q, float) for q in drop]
    plans, failures = [], []
    for angle in (yaw, yaw + 180):
        try:
            pre = make_T(rot_z(angle), [xyz[0], xyz[1], z + approach])
            grasp = make_T(rot_z(angle), [xyz[0], xyz[1], z])
            qp = kin.ik(k_, pre, q_init=q0)
            # descente échantillonnée en cartésien : à peu près verticale
            descent, last = [], qp
            for zz in np.linspace(z + approach, z, 16)[1:]:
                last = kin.ik(k_, make_T(rot_z(angle), [xyz[0], xyz[1], zz]), q_init=last)
                descent.append(last)
            # kin.ik ne fait que prévenir pour le lacet : erreur complète imposée ici
            for q, target in ((qp, pre), (descent[-1], grasp)):
                e_pos, e_axis, e_yaw = kin._pose_errors(k_, q, target[:3, 3], kin._yaw_dir(k_, target))
                if e_pos > .002 or e_axis > 2 or e_yaw > 5:
                    raise ValueError("Résidu de l'IK (position / orientation) hors tolérance")
            dev = max(roll_dev(q, roll_ref) for q in [qp, *descent])
            if dev > roll_max:
                raise ValueError(f"poignet tourné de {dev:.0f}° (max robot.wrist_roll.max_dev = {roll_max:.0f}°)")
            path = [q0, qp, *descent, *descent[-2::-1], qp, q0, *drop, *drop[-2::-1], q0]
            validate_path(bot, path)
            plans.append((dev, {"object": result["name"], "bin": obj["bin"], "q_observation": q0.tolist(),
                                "q_pre": qp.tolist(), "descent": [q.tolist() for q in descent],
                                "drop": [q.tolist() for q in drop], "grasp_xyz_m": grasp[:3, 3].tolist(),
                                "open_value": obj["open_value"], "path": [q.tolist() for q in path]}))
        except (ValueError, RuntimeError) as e:  # IKError et SafetyError sont des RuntimeError
            failures.append(str(e))
    if not plans:
        raise ValueError("Aucun trajet de prise valide : " + "; ".join(failures))
    return min(plans, key=lambda p: p[0])[1]  # des deux lacets, celui qui tourne le moins le poignet


def execute_pick(bot: dict, plan: dict, max_tracking: float = MAX_TRACKING) -> None:
    """Exécute un plan relu : seulement après nouvelle prise de vue et confirmation de l'opérateur."""
    if np.max(abs(robot.read_q(bot) - plan["q_observation"])) > .5:
        raise ValueError("Le bras a bougé depuis l'observation : reprendre la scène")
    validate_path(bot, plan["path"])

    def move(q):
        # correct=False : la correction statique enverrait des consignes non vérifiées par validate_path
        robot.move_q(bot, q, speed_deg_s=SPEED, check=True, correct=False)
        err = np.max(abs(robot.read_q(bot) - np.asarray(q, float)))
        if err > max_tracking:
            raise RuntimeError(f"Écart de suivi {err:.1f}° > {max_tracking}° : arrêt avant le mouvement suivant")

    robot.gripper(bot, plan["open_value"])
    move(plan["q_pre"])
    for q in plan["descent"]:
        move(q)
    robot.gripper(bot, bot["grip_closed"])
    for q in plan["descent"][-2::-1]:
        move(q)
    move(plan["q_pre"])
    move(plan["q_observation"])
    for q in plan["drop"]:
        move(q)
    robot.gripper(bot, bot["grip_open"])
    for q in plan["drop"][-2::-1]:
        move(q)
    move(plan["q_observation"])


def drop_sequence(lib: dict, bin_name: str, bot: dict, cfg: dict, img_l, img_r, q, cal: dict, offset) -> list:
    """Angles jusqu'au point de dépose du bac : pose apprise (`bin`), sinon marqueur ArUco du bac
    bins.boxes.<bac> vu dans la paire d'observation et dépose de 6_pick.py."""
    if bin_name in lib["data"]["bins"]:
        return [lib["data"]["bins"][bin_name]]
    rcfg, bcfg = cfg["robot"], cfg.get("bins") or {}
    if bin_name not in (bcfg.get("boxes") or {}):
        raise ValueError(f"Bac « {bin_name} » : ni pose apprise (bin --name {bin_name}), ni marqueur dans bins.boxes")
    found = markers.find_bin(img_l, q, cal, bot["kin"], cal["T_gripper_camL"], offset, bcfg, bin_name, img_r=img_r)
    if found is None:
        raise ValueError(f"Marqueur du bac « {bin_name} » non vu depuis la pose d'observation")
    pick6 = importlib.import_module("6_pick")  # dépose de l'étape 6 (pince inclinée, poignet fixe)
    wcfg = rcfg.get("wrist_roll") or {}
    args = SimpleNamespace(table_ref=float(rcfg.get("table_z", 0.046)), roll_ref=float(wcfg.get("ref", 100.0)),
                           drop_tilt=float(bcfg.get("max_tilt_deg", 45.0)))
    z_floor = found["drop"][2] + float(bcfg.get("drop_margin_min", 0.02))
    poses = pick6.drop_poses(bot, found, args, float(bcfg.get("approach", 0.05)), z_floor, q)
    if poses is None:
        raise ValueError(f"Bac « {bin_name} » hors d'atteinte")
    return list(poses)


# ======================================================================
# Commandes
# ======================================================================
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", default="data/object_library.json")
    ap.add_argument("--model", default="facebook/dinov2-small", help="modèle DINOv2 du cache local")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="command", required=True)
    teach = sub.add_parser("teach", help="ajoute une référence ; recommencer pour d'autres vues")
    teach.add_argument("--name", required=True)
    teach.add_argument("--bin", required=True)
    teach.add_argument("--image", required=True)
    masks = teach.add_mutually_exclusive_group(required=True)
    masks.add_argument("--mask", help="PNG binaire : objet blanc, fond noir")
    masks.add_argument("--background", help="scène vide prise de la même pose")
    teach.add_argument("--grasp-height-mm", type=float)
    teach.add_argument("--open-value", type=float, default=30)
    box = sub.add_parser("bin", help="pose de dépose sûre déjà mesurée, en angles driver (deg)")
    box.add_argument("--name", required=True)
    box.add_argument("--joints", type=float, nargs=5, required=True)
    for command in ("scan", "live"):
        p = sub.add_parser(command, help="paire enregistrée, aucun moteur" if command == "scan" else
                           "caméras ; --execute --target NOM : une prise supervisée")
        p.add_argument("--background", required=True)
        p.add_argument("--out", default="outputs/objects")
        p.add_argument("--threshold", type=float, default=objects.THRESHOLD)
        p.add_argument("--margin", type=float, default=objects.MARGIN)
        p.add_argument("--difference", type=float, default=30)
        p.add_argument("--min-area", type=int, default=400)
        if command == "scan":
            p.add_argument("--calibration", default=None, help="stéréo .npz (défaut : calib.stereo de la config)")
            p.add_argument("--left", required=True)
            p.add_argument("--right", required=True)
            p.add_argument("--transform", help="JSON 4x4 T_base_camL de CETTE pose de prise de vue")
            p.add_argument("--offset-mm", type=float, nargs=3, default=[0, 0, 0])
        else:
            p.add_argument("--execute", action="store_true")
            p.add_argument("--target", help="obligatoire avec --execute")
            p.add_argument("--approach", type=float, default=.05, help="pré-approche au-dessus de la saisie (m)")
            p.add_argument("--fake", action="store_true", help="bras simulé")
            p.add_argument("--images", default=None, help="dossier de paires (left/, right/) à la place des caméras")
    args = ap.parse_args()
    lib = objects.load_library(files.resolve(args.library), objects.load_encoder(args.model))

    if args.command == "teach":
        im = objects.image(files.resolve(args.image))
        if args.mask:
            mask = cv2.cvtColor(objects.image(files.resolve(args.mask)), cv2.COLOR_BGR2GRAY) > 127
        else:
            found = objects.foreground(im, objects.image(files.resolve(args.background)))
            if len(found) != 1:
                raise SystemExit(f"Il faut exactement un objet ({len(found)} trouvé(s)) : donner un masque (--mask)")
            mask = found[0]
        objects.teach(lib, args.name, args.bin, im, mask, args.grasp_height_mm, args.open_value)
        print(f"{args.name} : {len(lib['data']['objects'][args.name]['references'])} référence(s)")
        return
    if args.command == "bin":
        if not np.isfinite(args.joints).all() or not args.name.strip():
            raise SystemExit("Donner un nom de bac et cinq angles finis")
        lib["data"]["bins"][args.name] = args.joints
        objects.save_library(lib)
        print("Pose du bac enregistrée ; atteignabilité et workspace sont vérifiés à la planification")
        return

    cfg = files.load_config(args.config)
    if args.command == "scan" and args.calibration:
        cal = files.load_npz(args.calibration)
    else:
        cal = calib.load(cfg, hand_eye=args.command == "live")
    depth = stereo.make_depth(cal, .10, .60, method=(cfg.get("vision") or {}).get("matcher", "sgbm"))
    bg = objects.image(files.resolve(args.background))
    out = files.resolve(args.out)

    def analyse(left, right, T=None, offset=None):
        rows, overlay = objects.analyse_objects(depth, lib, left, right, bg, T, offset, args.threshold,
                                                args.margin, args.min_area, args.difference)
        out.mkdir(parents=True, exist_ok=True)
        (out / "objects.json").write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")
        if not cv2.imwrite(str(out / "objects.png"), overlay):
            raise OSError("Image annotée non enregistrée")
        print(json.dumps(rows, indent=2))
        return rows

    if args.command == "scan":
        T = json.loads(files.resolve(args.transform).read_text()) if args.transform else None
        analyse(objects.image(files.resolve(args.left)), objects.image(files.resolve(args.right)), T,
                np.array(args.offset_mm) / 1000)
        return

    # live
    if not args.execute:
        with cam.source(cfg["camera"], args.images) as grab:
            analyse(*grab(5))
        return
    if not args.target:
        raise SystemExit("--execute demande --target NOM")
    if cal["T_gripper_camL"] is None:
        raise SystemExit("Pas de calibration main-oeil : lancer 4_hand_eye.py solve --save")
    rcfg = cfg["robot"]
    X = cal["T_gripper_camL"]
    offset = np.asarray(rcfg.get("vision_offset_mm", (0, 0, 0)), float) / 1000
    table_z = float(rcfg.get("table_z", 0.046))
    wcfg = rcfg.get("wrist_roll") or {}
    # pas de mouvement automatique vers une pose d'observation : la caméra doit voir comme la scène vide
    if input("Le bras va être connecté. Tenez-le, dégagez la zone et tapez CONNECT : ").strip() != "CONNECT":
        return
    with robot.session(rcfg, args.fake) as bot, cam.source(cfg["camera"], args.images) as grab:
        try:
            q = robot.hold(bot)
            left, right = grab(5)
            T = kin.fk(bot["kin"], q) @ X
            rows = analyse(left, right, T, offset)
            targets = [r for r in rows if r["name"] == args.target and r["localization"]]
            if len(targets) != 1:
                raise SystemExit(f"Il faut exactement une cible « {args.target} » reconnue et située ({len(targets)})")
            drop = drop_sequence(lib, targets[0]["bin"], bot, cfg, left, right, q, cal, offset)
            plan = plan_pick(bot, targets[0], lib, q, table_z, drop, args.approach,
                             float(wcfg.get("ref", 100.0)), float(wcfg.get("max_dev", 90.0)))
            (out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
            print(json.dumps(plan, indent=2))
            if input("Relire objects.png et plan.json, ne rien bouger. Tapez PICK pour exécuter : ").strip() != "PICK":
                return
            # nouvelle prise de vue après la relecture : jamais une scène périmée
            left2, right2 = grab(5)
            fresh = analyse(left2, right2, T, offset)
            matches = [r for r in fresh if r["name"] == args.target and r["localization"]]
            if len(matches) != 1 or np.linalg.norm(np.array(matches[0]["localization"]["base_xyz_m"])
                                                   - targets[0]["localization"]["base_xyz_m"]) > .003:
                raise SystemExit("La scène a changé après la relecture : relancer")
            execute_pick(bot, plan)
        finally:
            if not args.fake:
                input("TENEZ LE BRAS : le couple va être coupé. Entrée quand il est soutenu...")


if __name__ == "__main__":
    main()
