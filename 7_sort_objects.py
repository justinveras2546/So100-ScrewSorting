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
de même nom dans bins.boxes (config.yaml), vu dans la paire d'observation, et la même dépose
que 6_pick.py (lib/pick.py : pince éventuellement inclinée, poignet sans rotation).

Réglages par défaut (bibliothèque, modèle, seuils, vitesse...) : section `objects` de
config.yaml ; les options --xxx les remplacent pour un lancement.

Exemples :
  python 7_sort_objects.py teach --name gourde --bin A --image ref.png --background vide.png --grasp-height-mm 8
  python 7_sort_objects.py scan --left g.png --right d.png --background vide_g.png
  python 7_sort_objects.py live --background vide_g.png --target gourde --execute
"""

import argparse
import json

import cv2
import numpy as np

from lib import calib, cam, files, kin, objects, pick, robot, stereo


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--library", default=None, help="bibliothèque JSON (défaut : objects.library)")
    ap.add_argument("--model", default=None, help="modèle DINOv2 du cache local (défaut : objects.model)")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="command", required=True)
    teach = sub.add_parser("teach", help="ajoute une référence ; recommencer pour d'autres vues")
    teach.add_argument("--name", required=True, help="nom de l'objet (lettres, chiffres, _ ou -)")
    teach.add_argument("--bin", required=True, help="bac de l'objet (pose apprise avec bin, ou bins.boxes)")
    teach.add_argument("--image", required=True, help="photo de l'objet seul")
    masks = teach.add_mutually_exclusive_group(required=True)
    masks.add_argument("--mask", help="PNG binaire : objet blanc, fond noir")
    masks.add_argument("--background", help="scène vide prise de la même pose")
    teach.add_argument("--grasp-height-mm", type=float,
                       help="hauteur du TCP au-dessus de la table à la saisie (mm), obligatoire pour une prise")
    teach.add_argument("--open-value", type=float, default=None,
                       help="ouverture de pince avant la descente (0-100, défaut : objects.open_value)")
    box = sub.add_parser("bin", help="pose de dépose sûre déjà mesurée, en angles driver (deg)")
    box.add_argument("--name", required=True, help="nom du bac")
    box.add_argument("--joints", type=float, nargs=5, required=True, help="angles driver de la pose de dépose (deg)")
    for command in ("scan", "live"):
        p = sub.add_parser(command, help="paire enregistrée, aucun moteur" if command == "scan" else
                           "caméras ; --execute --target NOM : une prise supervisée")
        p.add_argument("--background", required=True, help="image gauche de la scène vide, même pose")
        p.add_argument("--out", default="outputs/objects", help="dossier de objects.json, objects.png (et plan.json)")
        p.add_argument("--threshold", type=float, default=None, help="score min (défaut : objects.threshold)")
        p.add_argument("--margin", type=float, default=None,
                       help="écart min avec le deuxième objet (défaut : objects.margin)")
        p.add_argument("--difference", type=float, default=None,
                       help="seuil de différence avec la scène vide (défaut : objects.difference)")
        p.add_argument("--min-area", type=int, default=None,
                       help="aire min d'un objet en px (défaut : objects.min_area)")
        if command == "scan":
            p.add_argument("--calibration", default=None, help="stéréo .npz (défaut : calib.stereo de la config)")
            p.add_argument("--left", required=True, help="image gauche")
            p.add_argument("--right", required=True, help="image droite")
            p.add_argument("--transform", help="JSON 4x4 T_base_camL de CETTE pose de prise de vue")
            p.add_argument("--offset-mm", type=float, nargs=3, default=[0, 0, 0],
                           help="correction ajoutée aux positions dans le repère base (mm)")
        else:
            p.add_argument("--execute", action="store_true", help="une prise réelle (confirmations CONNECT et PICK)")
            p.add_argument("--target", help="objet à saisir, obligatoire avec --execute")
            p.add_argument("--approach", type=float, default=None,
                           help="pré-approche au-dessus de la saisie (m, défaut : objects.approach)")
            p.add_argument("--fake", action="store_true", help="bras simulé")
            p.add_argument("--images", default=None, help="dossier de paires (left/, right/) à la place des caméras")
    args = ap.parse_args()

    cfg = files.load_config(args.config)
    ocfg = cfg.get("objects") or {}

    def opt(value, key, default):
        """Option de la ligne de commande, sinon objects.<key> de la config, sinon default."""
        return value if value is not None else ocfg.get(key, default)

    lib = objects.load_library(files.resolve(opt(args.library, "library", "data/object_library.json")),
                               objects.load_encoder(opt(args.model, "model", "facebook/dinov2-small")))

    if args.command == "teach":
        im = objects.image(files.resolve(args.image))
        if args.mask:
            mask = cv2.cvtColor(objects.image(files.resolve(args.mask)), cv2.COLOR_BGR2GRAY) > 127
        else:
            found = objects.foreground(im, objects.image(files.resolve(args.background)))
            if len(found) != 1:
                raise SystemExit(f"Il faut exactement un objet ({len(found)} trouvé(s)) : donner un masque (--mask)")
            mask = found[0]
        objects.teach(lib, args.name, args.bin, im, mask, args.grasp_height_mm, opt(args.open_value, "open_value", 30))
        print(f"{args.name} : {len(lib['data']['objects'][args.name]['references'])} référence(s)")
        return
    if args.command == "bin":
        if not np.isfinite(args.joints).all() or not args.name.strip():
            raise SystemExit("Donner un nom de bac et cinq angles finis")
        lib["data"]["bins"][args.name] = args.joints
        objects.save_library(lib)
        print("Pose du bac enregistrée ; atteignabilité et workspace sont vérifiés à la planification")
        return

    threshold = opt(args.threshold, "threshold", objects.THRESHOLD)
    margin = opt(args.margin, "margin", objects.MARGIN)
    difference = opt(args.difference, "difference", 30.0)
    min_area = opt(args.min_area, "min_area", 400)
    if args.command == "scan" and args.calibration:
        cal = files.load_npz(args.calibration)
    else:
        cal = calib.load(cfg, hand_eye=args.command == "live")
    depth = stereo.make_depth(cal, float(ocfg.get("z_min", 0.10)), float(ocfg.get("z_max", 0.60)),
                              method=(cfg.get("vision") or {}).get("matcher", "sgbm"))
    bg = objects.image(files.resolve(args.background))
    out = files.resolve(args.out)

    def analyse(left, right, T=None, offset=None):
        rows, overlay = objects.analyse_objects(depth, lib, left, right, bg, T, offset, threshold, margin,
                                                min_area, difference)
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
    lim = pick.limits(rcfg, cfg.get("bins") or {})
    approach = opt(args.approach, "approach", 0.05)
    speed = float(ocfg.get("speed_deg_s", 10.0))
    max_tracking = float(ocfg.get("max_tracking_deg", pick.MAX_TRACKING))
    step = float(ocfg.get("path_step_deg", pick.STEP_DEG))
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
            target = targets[0]
            drop = pick.drop_angles(target["bin"], lib["data"]["bins"], bot, cfg, left, right, q, cal, offset)
            xyz, axis, z = objects.grasp_target(lib, target, lim["table_z"], bot["z_min"])
            open_value = lib["data"]["objects"][target["name"]]["open_value"]
            plan = {"object": target["name"], "bin": target["bin"],
                    **pick.plan_pick(bot, xyz, axis, z, q, drop, open_value, approach, lim["roll_ref"],
                                     lim["roll_max"], step_deg=step)}
            (out / "plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
            print(json.dumps(plan, indent=2))
            if input("Relire objects.png et plan.json, ne rien bouger. Tapez PICK pour exécuter : ").strip() != "PICK":
                return
            # nouvelle prise de vue après la relecture : jamais une scène périmée
            left2, right2 = grab(5)
            fresh = analyse(left2, right2, T, offset)
            matches = [r for r in fresh if r["name"] == args.target and r["localization"]]
            if len(matches) != 1 or np.linalg.norm(np.array(matches[0]["localization"]["base_xyz_m"])
                                                   - target["localization"]["base_xyz_m"]) > .003:
                raise SystemExit("La scène a changé après la relecture : relancer")
            pick.execute_pick(bot, plan, speed, max_tracking, step)
        finally:
            if not args.fake:
                input("TENEZ LE BRAS : le couple va être coupé. Entrée quand il est soutenu...")


if __name__ == "__main__":
    main()
