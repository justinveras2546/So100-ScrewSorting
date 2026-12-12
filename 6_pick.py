"""Étape 6 — approche et prise d'une vis : vue large -> vue rapprochée -> saisie -> dépose.

Déroulé (look-then-move, bras immobile à chaque prise de vue) :
  1. pose d'observation : automatique (la caméra vise le centre de la zone de travail, section
     robot.observation de la config), ou --here (placée à la main avec aperçu), ou --obs-q ;
  2. vue large : segmentation + stéréo -> vis choisie (la plus centrale), point de saisie sur
     l'axe à --from-head x longueur depuis la tête, axe de la vis, hauteur de table. Aucune vis
     à gauche mais une vue par la caméra droite (cachée par la pince) : la caméra gauche la vise ;
  3. vue rapprochée : la caméra vise la vis à --close-dist, nouvelle mesure (corrige l'erreur
     du bras sur le grand déplacement) ;
  4. pince ouverte, pré-approche --approach au-dessus du point, pince verticale, mors fermant
     en travers de la tige ; descente à --grasp-height au-dessus de la table ; fermeture ; remontée ;
  5. dépose dans le bac de la vis (--bins / --lengths) : son marqueur ArUco, repéré dès la vue large (stéréo),
     donne le point de dépose dans le repère base et la dépose est prévue à ce moment ; après
     la saisie le bras va directement au bac (pré-approche, descente au-dessus du marqueur +
     bins.drop_margin, pince éventuellement inclinée, poignet sans rotation, ouverture,
     remontée). Bac absent de la vue large : cherché en visant bins.view_xy, sinon ouverture à
     la pose d'observation. Puis pose de repos.
Tout s'enchaîne sans confirmation (--confirm pour valider chaque mouvement) ; le retour vidéo
est continu. --dry-run s'arrête 5 s à la pré-approche de la vis, puis 5 s à la pré-approche
du bac, puis revient au repos.

Exemples :
  python 6_pick.py --all --length 44 --tol 3     range toutes les vis de 44 +-3 mm, une à une
  python 6_pick.py --all --bins 1 2 --lengths 40 15   plusieurs bacs (tri continu : 7_sort.py)
  python 6_pick.py --seg classical --dry-run     (pose d'observation automatique)
  python 6_pick.py --here --seg classical         (pose placée à la main)
  python 6_pick.py --obs-q 19 -40 -6 100 102 --seg yolo

Journal : data/picks/pick_log.jsonl (+ images des deux vues).
--viz ouvre le visualiseur Rerun (bras en 3D, masques, ArUco, stéréo) ; --viz essai.rrd l'enregistre aussi.
"""

import argparse
import time

import cv2
import numpy as np

from lib import calib, cam, files, kin, markers, measure, robot, segment, stereo, ui, viz
from lib.geom import make_T, rot_z

LOG_DIR = "data/picks"


def confirm(args, msg: str) -> bool:
    """Sans --confirm, tout s'enchaîne ; avec, chaque mouvement attend un « o »."""
    if not args.confirm or args.fake:
        print(msg.rstrip(" ?") + " : oui")
        return True
    return ui.confirm(msg)


def bin_for(length_mm: float, args, allowed=None):
    """Bac (id ArUco) d'une vis d'après sa longueur : la classe de --lengths la plus proche, à
    --tol près ; None si aucune (vis laissée sur la table). Classe de longueur None : toute vis.
    allowed : seuls ces bacs sont acceptés (ceux qu'on voit), None = tous."""
    fits = [(0.0 if L is None else abs(length_mm - L), b) for b, L in args.sort
            if (L is None or abs(length_mm - L) <= args.length_tol) and (allowed is None or b in allowed)]
    return min(fits, key=lambda f: f[0])[1] if fits else None


def sort_text(args) -> str:
    """Classes de tri lisibles : « 40 mm -> bac 1, 15 mm -> bac 2 (± 3 mm) »."""
    return (", ".join(f"{'toute vis' if L is None else f'{L:.0f} mm'} -> bac {b}" for b, L in args.sort)
            + f" (± {args.length_tol:.0f} mm)")


def capture(bot, pv, settle: float):
    """Paire prise bras immobile (image postérieure à la stabilisation) + angles réels."""
    q = robot.wait_still(bot)  # les servos peuvent encore rouler après la dernière consigne
    err = q - bot.get("q_goal", q)
    if np.max(np.abs(err)) > 3.0:
        print(f"  attention : bras arrêté à {np.round(err, 1)} deg de la pose visée "
              f"(poids, butée, couple ?) ; la mesure utilise les angles réels")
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
        g_rect = measure.grasp_point(m, args.from_head, args.past_head)
        g_base = kin.cam_to_base(k_, to_cam(g_rect), q, X, offset)
        n_b = kin.dir_cam_to_base(k_, to_cam(m["plane"][0]), q, X)
        z_tab = float((g_base - np.sign(n_b[2]) * n_b * m["shank"] / 2)[2])
        bin_any = bin_for(m["length"] * 1000, args)
        # vue large : seulement les vis dont le bac est repéré (sinon où la poser ?)
        bin_id = bin_for(m["length"] * 1000, args, args.allowed if near_base is None else None)
        info = (f"  candidat #{k} : {part['kind']}, L {m['length'] * 1000:.1f} mm, tige {m['shank'] * 1000:.1f}, "
                f"tête {m['head'] * 1000:.1f}, disparité sur la pièce {m['coverage'] * 100:.0f} %, "
                f"table z {z_tab * 1000:.0f} mm")
        # garde-fous : vraie vis, vue par les deux caméras, posée sur la table connue
        why = ("pas une vis" if part["kind"] != "vis" else
               "hors de la zone vue par les deux caméras" if m["coverage"] < 0.3 else
               f"table incohérente (réf. {args.table_ref * 1000:.0f} mm)"
               if abs(z_tab - args.table_ref) > args.table_tol and not args.fake else "")
        if not why and near_base is None and bin_id is None:
            if bin_any is None:
                why = f"longueur hors des classes triées ({sort_text(args)})"
            else:
                why = f"bac {bin_any} non repéré"
                args.missing.add(bin_any)
        if not why and near_base is None and any(np.linalg.norm(g_base[:2] - s[:2]) < 0.015 for s in args.skip):
            why = "hors d'atteinte à une prise précédente"
        if not why and near_base is None and any(np.linalg.norm(g_base[:2] - s[:2]) < 0.015 for s in args.skip_crowded):
            why = "trop entourée (réessayée après la prochaine vis rangée)"
        if not why and near_base is not None and np.linalg.norm(g_base[:2] - near_base[:2]) > args.match_radius:
            why = "trop loin de la vis de la vue large"
        print(info + (f" -> écarté : {why}" if why else f" -> bac {bin_id}" if bin_id is not None else ""))
        if why:
            continue
        score = (np.linalg.norm(measure.centroid(part["mask"]) - [w / 2, h / 2]) if near_base is None
                 else np.linalg.norm(g_base[:2] - near_base[:2]))
        cands.append((score, k, part, g_base, bin_id))
    if not cands:
        return None
    _, k, part, g_base, bin_id = min(cands, key=lambda c: c[0])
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
            "head_mm": m["head"] * 1000, "depth_mm": m["depth_plane"] * 1000, "kind": part["kind"],
            "mask": part["mask"], "axis_px": m["axis_px"], "bin": bin_id, "coverage": float(m["coverage"])}


CROWDED = "vis trop entourée : les mors toucheraient une voisine"


def obstacles_xy(scene: dict, cal: dict, q, k_, X, offset, step: int = 4) -> np.ndarray:
    """Contours de toutes les pièces de la scène (vis, écrous, inconnues, même coupées par le
    bord ou sans disparité), ramenés sur le plan de table par intersection rayon-plan : points
    (N, 2) dans le repère base. La vis visée y est aussi ; jaw_gap l'écarte."""
    if scene["plane"] is None:
        return np.zeros((0, 2))
    pts = []
    for part in scene["parts"]:
        cnts, _ = cv2.findContours(part["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        pts += [c.reshape(-1, 2)[::step] for c in cnts]
    if not pts:
        return np.zeros((0, 2))
    n, d = scene["plane"]
    P = measure.intersect_rays(np.vstack(pts).astype(float), stereo.K_rect(cal), n, d)
    return kin.cam_to_base(k_, stereo.rect_to_cam(cal, P), q, X, offset)[:, :2]


def jaw_gap(target: dict, yaw: float, obstacles: np.ndarray, args):
    """Ouverture max (m) des mors pour ce lacet sans toucher une pièce voisine, ou None si le
    mors fixe (au TCP) tomberait sur une voisine. Le mors mobile s'ouvre du côté +x du TCP :
    il doit rester, épaisseur et jeu compris, avant la première pièce rencontrée dans la bande
    de largeur des mors. Plus de place que l'ouverture par défaut : ouverture par défaut."""
    x = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])  # en travers de la vis
    a = np.array([-x[1], x[0]])  # le long de la vis
    tcp = target["grasp"][:2] - args.grasp_side * x
    shank = target["shank_mm"] / 1000
    # la vis visée elle-même (à un rayon + jeu de son axe, sur sa longueur) n'est pas un obstacle
    c, ax = target["center"][:2], target["axis"][:2] / max(np.linalg.norm(target["axis"][:2]), 1e-9)
    rel_c = obstacles - c
    along = rel_c @ ax
    perp = np.abs(rel_c @ np.array([-ax[1], ax[0]]))
    own = (np.abs(along) <= target["length_mm"] / 2000 + args.jaw_clear) & (perp <= target["head_mm"] / 2000 + args.jaw_clear)
    rel = obstacles[~own] - tcp
    u, w = rel @ x, rel @ a
    band = np.abs(w) <= args.jaw_width / 2 + args.jaw_clear
    # mors fixe (épaisseur côté -x) et passage de la tige : une voisine là = collision quelle que soit l'ouverture
    if np.any(band & (u > -args.jaw_thick - args.jaw_clear) & (u < shank + args.jaw_clear)):
        return None
    ahead = u[band & (u >= shank + args.jaw_clear)]
    free = float(ahead.min()) if len(ahead) else np.inf
    return min(args.gap_default, free - args.jaw_thick - args.jaw_clear)


def grasp_poses(bot, target, args, obstacles=None):
    """(T_pré-approche, T_saisie, hauteur de pré-approche, ouverture des mors en m), ou
    (None, raison) si la vis ne peut pas être prise.

    Pince verticale, mors fermant en travers de la tige (axe x du TCP perpendiculaire à la vis).
    Des deux lacets possibles (+-180°, ce qui met le mors mobile d'un côté ou de l'autre de la
    vis), ceux où les mors passent entre les voisines (obstacles, jaw_gap) avec au moins la
    largeur de la tige + jeu ; parmi eux, celui qui tourne le moins le poignet. Loin du robot,
    la pince verticale ne monte plus assez : pré-approche --approach, puis 3 cm, puis 2 cm.
    Règle aussi bot["z_min"] sur la table mesurée (le TCP ne descend jamais à moins de 1 mm)."""
    g = target["grasp"]
    bot["z_min"] = min(bot["z_min"], target["table_z"] + 0.001)
    z_grasp = max(target["table_z"] + args.grasp_height, bot["z_min"])
    yaw0 = float(np.degrees(np.arctan2(target["axis"][1], target["axis"][0]))) + 90.0
    gap_min = target["shank_mm"] / 1000 + 2 * args.jaw_clear  # la tige doit passer entre les mors
    gaps = {}
    for yaw in (yaw0, yaw0 + 180.0):
        gap = args.gap_default if obstacles is None or not len(obstacles) else jaw_gap(target, yaw, obstacles, args)
        if gap is not None and gap >= gap_min:
            gaps[yaw] = gap
    if not gaps:
        return None, CROWDED
    for approach in sorted({args.approach, min(args.approach, 0.03), min(args.approach, 0.02)}, reverse=True):
        best = None
        for yaw, gap in gaps.items():
            # TCP = bout du mors fixe : décalé en travers de la vis, à l'opposé du mors mobile
            # (-x du TCP), pour que le mors fixe descende à côté de la tige et non dessus
            x_tcp = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])
            gx, gy = g[:2] - args.grasp_side * x_tcp
            Tp = make_T(rot_z(yaw), [gx, gy, z_grasp + approach])
            Tg = make_T(rot_z(yaw), [gx, gy, z_grasp])
            d = wrist_dev(bot, Tg, args)
            if d is not None and wrist_dev(bot, Tp, args) is not None and (best is None or d < best[2]):
                best = (Tp, Tg, d, gap)
        if best is not None:
            return best[0], best[1], approach, best[3]
    return None, ("hors d'atteinte (pince verticale, ou poignet tourné au-delà de robot.wrist_roll.max_dev) : "
                  "la rapprocher du robot")


def gripper_value(gap: float, args) -> float:
    """Consigne de pince (0..100) pour un écart entre les bouts des mors (m), d'après la table
    robot.gripper.gap_mm (interpolation linéaire)."""
    return float(np.interp(gap * 1000, args.gap_table[1], args.gap_table[0]))


def wrist_dev(bot, T, args):
    """Rotation du poignet (deg) par rapport à sa position de référence pour atteindre T, ou
    None si T est inatteignable ou demande de tourner au-delà de wrist_roll.max_dev (le câble
    de la caméra se tord et se débranche)."""
    try:
        robot.check_pose(bot, T)
        q = kin.ik(bot["kin"], T, q_init=robot.read_q(bot))
    except (kin.IKError, robot.SafetyError):
        return None
    dev = abs((q[4] - args.roll_ref + 180.0) % 360.0 - 180.0)
    return dev if dev <= args.roll_max else None


def drop_poses(bot, bin_, args, approach: float, z_floor: float, q_seed):
    """(angles de pré-approche, angles de dépose) au-dessus de l'ouverture du bac, ou None si
    hors d'atteinte. On lâche une vis : la pince peut pencher (jusqu'à bins.max_tilt_deg, ce qui
    monte plus haut et plus loin que la pince verticale) et le poignet reste à sa rotation de
    référence (câble de la caméra). Pré-approche réduite (moitié, puis aucune), puis dépose
    abaissée par pas de 1 cm jusqu'à z_floor (repère base) si besoin."""
    p = bin_["drop"]
    z0 = bin_["drop_z"] if bin_["drop_height"] is None else args.table_ref + bin_["drop_height"]
    print(f"  dessus du bac à {(bin_['drop'][2] - args.table_ref) * 1000:.0f} mm de la table (marqueur), "
          f"dépose visée à {(z0 - args.table_ref) * 1000:.0f} mm")

    def solve(z, seed):
        try:
            q, tilt = kin.ik_tilted(bot["kin"], [p[0], p[1], z], args.roll_ref, seed, args.drop_tilt)
            robot.check_q(bot, q)  # workspace (hauteur min, portée)
            return q, tilt
        except (kin.IKError, robot.SafetyError):
            return None

    for z in np.arange(z0, min(z_floor, z0) - 1e-6, -0.01):
        drop = solve(z, q_seed)
        if drop is None:
            continue
        for a in (approach, approach / 2, 0.0):
            pre = drop if a == 0.0 else solve(z + a, drop[0])
            if pre is not None:
                if z < z0 - 1e-6:
                    print(f"  dépose abaissée à {(z - args.table_ref) * 1000:.0f} mm de la table (hors d'atteinte plus haut)")
                print(f"  dépose prévue à {(z - args.table_ref) * 1000:.0f} mm de la table, pince inclinée de "
                      f"{drop[1]:.0f}°, pré-approche {a * 100:.1f} cm")
                return pre[0], drop[0]
    return None


def path_clear(k_, q_a, q_b, bin_, table_z: float, n: int = 25, bin_radius: float = 0.12) -> bool:
    """Le trajet articulaire linéaire (celui de robot.move_q) de q_a à q_b passe-t-il sans
    risque ? TCP à 2 cm au moins au-dessus du bac à moins de bin_radius de son ouverture,
    à 3 cm au moins au-dessus de la table ailleurs. Sinon on passe par la pose d'observation."""
    q_a, q_b = np.asarray(q_a, float), np.asarray(q_b, float)
    for s in np.linspace(0, 1, n):
        p = kin.fk(k_, q_a + (q_b - q_a) * s)[:3, 3]
        near_bin = np.linalg.norm(p[:2] - bin_["drop"][:2]) < bin_radius
        if p[2] < (bin_["drop"][2] + 0.02 if near_bin else table_z + 0.03):
            return False
    return True


def wide_is_enough(target: dict, scene: dict, args) -> tuple[bool, str]:
    """Faut-il sauter la vue rapprochée ? --close-view never / always, ou auto : oui si la vis
    de la vue large est bien mesurée (vue en entier par les deux caméras, près du centre de
    l'image où la distorsion est faible, longueur nettement dans sa classe). Écart observé entre
    les deux vues sur les prises réussies : 1,4 à 4,4 mm, pour une pince ouverte bien plus large."""
    if args.close_view != "auto":
        return args.close_view == "never", "--close-view never"
    h, w = scene["rect_l"].shape[:2]
    u, v = measure.centroid(target["mask"])
    L_class = dict(args.sort).get(target["bin"])
    margin = args.length_tol if L_class is None else args.length_tol - abs(target["length_mm"] - L_class)
    if target["coverage"] < 0.95:
        return False, ""
    if abs(u - w / 2) > 0.25 * w or abs(v - h / 2) > 0.25 * h:
        return False, ""
    if margin < 1.0:  # longueur près d'une limite de classe : on remesure de plus près
        return False, ""
    return True, f"vis au centre, disparité {target['coverage'] * 100:.0f} %, longueur à {margin:.1f} mm de la limite"


def go_to_bin(bot, k_, q_dpre, bin_, args, q_obs) -> None:
    """Vers la pré-approche du bac : directement si le trajet passe assez haut ; sinon après une
    remontée verticale au-dessus du bac (dessus du bac + 5 cm) ; sinon par la pose d'observation."""
    q_now = robot.read_q(bot)
    if not path_clear(k_, q_now, q_dpre, bin_, args.table_ref):
        T = kin.fk(k_, q_now)
        T[2, 3] = max(T[2, 3], bin_["drop"][2] + 0.05)
        try:
            robot.check_pose(bot, T)
            q_lift = kin.ik(k_, T, q_init=q_now)
        except (kin.IKError, robot.SafetyError):
            q_lift = None
        # la montée elle-même est verticale (même x, y) : seul le trajet de là au bac est vérifié
        if q_lift is not None and path_clear(k_, q_lift, q_dpre, bin_, args.table_ref):
            print("  trajet direct trop bas (bord du bac) : remontée verticale d'abord")
            robot.move_q(bot, q_lift, speed_deg_s=args.speed, correct=False)
        else:
            print("  trajet direct trop bas (bord du bac) : passage par la pose d'observation")
            robot.move_q(bot, q_obs, speed_deg_s=args.transit_speed, check=False, correct=False)
    robot.move_q(bot, q_dpre, speed_deg_s=args.transit_speed, correct=False)


def locate_bin(bin_, bot, pv, cal, k_, X, offset, bcfg, kind, args, rv=None):
    """Bac vu dans la vue large, sinon cherché en visant bins.view_xy. Renvoie (bac, poses de
    dépose) ; poses = None si pas de bac ou hors d'atteinte (dépose à la pose d'observation)."""
    view_xy = ((bcfg.get("boxes") or {}).get(kind) or {}).get("view_xy", bcfg.get("view_xy"))
    if bin_ is None and not args.drop_at_obs and view_xy is not None:
        aim = np.array([*view_xy, args.table_ref])
        print(f"Bac {kind} absent de la vue large : la caméra vise {np.round(aim * 1000)} mm (base)")
        pv["status"] = "recherche du bac"
        q_bv = kin.look_at(k_, X, aim, float(bcfg.get("view_distance", 0.26)), robot.read_q(bot),
                           z_min=bot["z_min"] + 0.05)
        robot.move_q(bot, q_bv, speed_deg_s=args.transit_speed, check=False, correct=False)
        img_l, img_r, q = capture(bot, pv, args.settle)
        bin_ = markers.find_bin(img_l, q, cal, k_, X, offset, bcfg, kind, img_r=img_r)
        viz.bin_(rv, bin_, img_l, q, bcfg, view=None)
    if bin_ is None:
        if not args.drop_at_obs:
            print("Bac non trouvé : dépose à la pose d'observation")
        return None, None
    # plancher : jamais à moins de drop_margin_min au-dessus du bac (vis qui accroche le bord)
    z_floor = bin_["drop"][2] + float(bcfg.get("drop_margin_min", 0.02))
    poses = drop_poses(bot, bin_, args, float(bcfg.get("approach", 0.05)), z_floor, robot.read_q(bot))
    if poses is None:
        print(f"Bac hors d'atteinte (même pince inclinée de {args.drop_tilt:.0f}°) : dépose à la pose d'observation")
    return bin_, poses


def look_for_bin(st: dict, args, q_obs, kind):
    """Bac `kind` absent de la vue large : un marqueur au bord de l'image n'est pas détecté à
    chaque fois, donc nouvelles paires à la pose d'observation (--bin-retries). Rien n'est gardé
    des prises précédentes : le bac a pu bouger. Renvoie le bac (markers.find_bin) ou None."""
    if args.drop_at_obs or kind is None:
        return None
    bot, pv = st["bot"], st["pv"]
    for k in range(args.bin_retries):
        if np.max(np.abs(robot.read_q(bot) - q_obs)) > 2.0:
            robot.move_q(bot, q_obs, speed_deg_s=args.transit_speed, check=False, correct=False)
        print(f"  bac {kind} non vu : nouvelle paire ({k + 1}/{args.bin_retries})")
        pv["status"] = f"recherche du bac {kind}"
        img_l, img_r, q = capture(bot, pv, args.settle)
        b = markers.find_bin(img_l, q, st["cal"], st["k_"], st["X"], st["offset"], st["bcfg"], kind, img_r=img_r)
        if b is not None:
            return b
    return None


def go_rest(bot, rcfg, args) -> bool:
    """Retour à la pose de repos (bras replié) ; renvoie True si le bras y est."""
    rest = rcfg.get("rest_pose")
    if rest is None or not confirm(args, f"Retour à la pose de repos {np.round(rest, 1)} ?"):
        return False
    robot.gripper(bot, bot["grip_closed"])  # mors fermés pour se replier sans accrocher
    robot.move_q(bot, rest, speed_deg_s=args.transit_speed, check=False, correct=False)
    return True


def loggable(target: dict) -> dict:
    return {k: v for k, v in target.items() if k not in ("mask", "axis_px")}


def pick_once(st: dict, args, q_obs, log: dict, stamp: str) -> str:
    """Une prise depuis la pose d'observation : vue large, vue rapprochée, saisie, dépose.
    Renvoie "tenue" (vis déposée dans son bac), "hors_bac" (tenue mais lâchée à la pose
    d'observation), "bac_absent" (vis non saisie : pas de bac où la poser), "vide" (pince
    fermée à vide), "aucune" (plus de vis voulue),
    "hors_atteinte", "annule" ou "dry-run". Le bras finit au-dessus du bac (ou de la vis)."""
    bot, pv, cal, k_, X, offset = st["bot"], st["pv"], st["cal"], st["k_"], st["X"], st["offset"]
    depth, seg, vis, bcfg, rcfg, rv, log_dir = (st["depth"], st["seg"], st["vis"], st["bcfg"], st["rcfg"],
                                               st["rv"], st["log_dir"])
    # chaque prise repart de zéro (vis ajoutées ou bougées, bac déplacé) : nouvelle paire, nouvelle
    # segmentation, nouveau marqueur ; rien n'est gardé de la prise précédente
    bot["z_min"] = st["z_min0"]
    pv["target"], pv["panel"] = None, None
    viz.new_pick(rv)
    if np.max(np.abs(robot.read_q(bot) - q_obs)) > 2.0:
        pv["status"] = "vers la pose d'observation"
        robot.move_q(bot, q_obs, speed_deg_s=args.transit_speed, check=False, correct=False)

    # 2. vue large
    pv["status"] = "analyse vue large"
    img_l, img_r, q = capture(bot, pv, args.settle)
    scene = measure.analyse_pair(depth, seg, img_l, img_r, vis["gripper_box"])
    markers.ignore_in_scene(scene, img_l, cal, bcfg.get("dictionary", "DICT_4X4_50"))
    wide_imgs = (img_l, img_r)
    log["q_obs"] = q.round(3).tolist()
    # bacs cherchés d'abord, dans la même paire (bras immobile) : on ne prend que des vis dont
    # le bac est repéré, et la dépose est prévue dès que la vis est choisie
    seen = {} if args.drop_at_obs else {
        b: markers.find_bin(img_l, q, cal, k_, X, offset, bcfg, b, verbose=False, img_r=img_r) for b in args.bin_ids}
    if seen:
        print("Bacs dans la vue large : " + ", ".join(
            f"{b} {'vu (' + s['method'] + ')' if s is not None else 'non vu'}" for b, s in seen.items()))
    seen = {b: s for b, s in seen.items() if s is not None}
    args.allowed, args.missing = (None if args.drop_at_obs else set(seen)), set()
    target = locate(scene, cal, q, k_, X, offset, args)
    if target is None and args.missing:
        # des vis attendent un bac non repéré : nouvelles paires pour le chercher
        for b in sorted(args.missing):
            found = look_for_bin(st, args, q_obs, b)
            if found is not None:
                seen[b] = found
        if set(seen) != args.allowed:
            args.allowed, args.missing = set(seen), set()
            print("  nouvelle sélection avec les bacs repérés :")
            target = locate(scene, cal, q, k_, X, offset, args)
        if target is None and args.missing:
            print(f"Vis restantes pour le(s) bac(s) {sorted(args.missing)}, introuvable(s) : "
                  f"vérifier que leur marqueur est visible depuis la pose d'observation")

    if target is None:
        # vis vue seulement par la caméra droite (cachée à gauche par la pince, ou hors de son
        # champ) : la caméra gauche va la viser, puis mesure stéréo normale depuis cette vue
        aims = [kin.cam_to_base(k_, stereo.rect_to_cam(cal, p), q, X, offset)
                for p in measure.right_only(scene, seg, cal)]
        aims = [p for p in aims if all(np.linalg.norm(p[:2] - s["drop"][:2]) > 0.08 for s in seen.values())  # pas dans un bac
                and not any(np.linalg.norm(p[:2] - s[:2]) < 0.015 for s in args.skip)]
        if aims:
            print(f"Vis vue seulement par la caméra droite, vers {np.round(aims[0] * 1000)} mm (base) : "
                  f"la caméra gauche la vise")
            viz.note(rv, "Vis vue seulement à droite : la caméra gauche la vise")
            pv["status"] = "vise une vis vue a droite"
            q_aim = None
            for dist in (args.obs_dist, (args.obs_dist + args.close_dist) / 2, args.close_dist):
                try:
                    q_aim = kin.look_at(k_, X, aims[0], dist, q, z_min=bot["z_min"] + 0.05)
                    break
                except kin.IKError:
                    continue
            if q_aim is None:
                print("  visée impossible (hors de portée de la caméra) : vis ignorée")
                args.skip.append(aims[0])
                return "hors_atteinte"
            robot.move_q(bot, q_aim, speed_deg_s=args.transit_speed, check=False, correct=False)
            img_l, img_r, q = capture(bot, pv, args.settle)
            scene = measure.analyse_pair(depth, seg, img_l, img_r, vis["gripper_box"])
            markers.ignore_in_scene(scene, img_l, cal, bcfg.get("dictionary", "DICT_4X4_50"))
            target = locate(scene, cal, q, k_, X, offset, args)
            cv2.imwrite(str(log_dir / f"{stamp}_vue_visee_G.png"), img_l)
            cv2.imwrite(str(log_dir / f"{stamp}_vue_visee_D.png"), img_r)
            log["q_aim"] = q.round(3).tolist()
    if target is None or not args.watch:  # tri continu : pas d'images à chaque coup d'oeil sur une table vide
        cv2.imwrite(str(log_dir / f"{stamp}_vue_large_G.png"), wide_imgs[0])
        cv2.imwrite(str(log_dir / f"{stamp}_vue_large_D.png"), wide_imgs[1])
    if target is None:
        return "aucune"
    # bac de la vis, d'après sa longueur
    log["bin_id"] = target["bin"]
    bin_ = seen.get(target["bin"]) or look_for_bin(st, args, q_obs, target["bin"])
    viz.bin_(rv, bin_, img_l, q, bcfg)
    poses = None
    if bin_ is not None:
        bin_, poses = locate_bin(bin_, bot, pv, cal, k_, X, offset, bcfg, target["bin"], args, rv)
    if poses is not None:
        viz.pose(rv, "depose", kin.fk(k_, poses[1]), "dépose")
        viz.note(rv, f"Bac {bin_['kind']} repéré ({bin_['method']}) : dépose prévue")
    viz.scene(rv, scene, target, img_l, img_r, q, "vue_large")
    viz.note(rv, f"Vue large : vis L {target['length_mm']:.1f} mm, tige {target['shank_mm']:.1f}, "
                 f"tête {target['head_mm']:.1f} mm -> bac {target['bin']}")
    pv["panel"] = ui.analysis_panel(scene, target, "vue large")
    pv["target"], pv["status"] = target["grasp"], "vers la vue rapprochee"
    print(f"Vue large : vis L {target['length_mm']:.1f} mm, tige {target['shank_mm']:.1f}, "
          f"tête {target['head_mm']:.1f} -> bac {target['bin']} | saisie {np.round(target['grasp'] * 1000, 1)} mm (base), "
          f"table z {target['table_z'] * 1000:.1f} mm")
    log["wide"] = loggable(target)

    # 3. vue rapprochée
    # atteignable ? vérifié dès la vue large : inutile d'aller voir de près une vis hors de portée
    res = grasp_poses(bot, target, args, obstacles_xy(scene, cal, q, k_, X, offset))
    if res[0] is None:
        print(f"Vis ignorée sans aller la voir de près : {res[1]}")
        (args.skip_crowded if res[1] == CROWDED else args.skip).append(target["grasp"])
        return "hors_atteinte"
    skip_close, why_skip = wide_is_enough(target, scene, args)
    log["close_view"] = "sautée" if skip_close else "faite"
    if skip_close:
        print(f"Vue rapprochée sautée ({why_skip})")
    if not skip_close:
        q_cv = kin.look_at(k_, X, target["center"], args.close_dist, q, z_min=bot["z_min"])
        if confirm(args, f"Vue rapprochée à {args.close_dist * 100:.0f} cm (q = {np.round(q_cv, 1)}) ?"):
            robot.move_q(bot, q_cv, speed_deg_s=args.transit_speed, correct=False)
            pv["status"] = "analyse vue rapprochee"
            img_l, img_r, q = capture(bot, pv, args.settle)
            scene = measure.analyse_pair(depth, seg, img_l, img_r, vis["gripper_box"])
            markers.ignore_in_scene(scene, img_l, cal, bcfg.get("dictionary", "DICT_4X4_50"))
            cv2.imwrite(str(log_dir / f"{stamp}_vue_rapprochee_G.png"), img_l)
            cv2.imwrite(str(log_dir / f"{stamp}_vue_rapprochee_D.png"), img_r)
            close = locate(scene, cal, q, k_, X, offset, args, near_base=target["grasp"])
            viz.scene(rv, scene, close, img_l, img_r, q, "vue_rapprochee")
            if close is None:
                print("Vis non retrouvée en vue rapprochée : on garde la mesure de la vue large")
            else:
                moved = np.linalg.norm(close["grasp"] - target["grasp"]) * 1000
                print(f"Vue rapprochée : saisie {np.round(close['grasp'] * 1000, 1)} mm (écart avec la vue "
                      f"large {moved:.1f} mm), L {close['length_mm']:.1f} mm")
                viz.note(rv, f"Vue rapprochée : saisie corrigée de {moved:.1f} mm")
                pv["panel"] = ui.analysis_panel(scene, close, "vue rapprochee")
                # mesure plus proche, donc plus juste : elle peut changer la classe de la vis
                if close["bin"] is None:
                    close["bin"] = target["bin"]
                elif close["bin"] != target["bin"]:
                    print(f"  vue rapprochée : vis reclassée, bac {target['bin']} -> {close['bin']}")
                    bin_, poses = seen.get(close["bin"]) or look_for_bin(st, args, q_obs, close["bin"]), None
                    if bin_ is not None:
                        bin_, poses = locate_bin(bin_, bot, pv, cal, k_, X, offset, bcfg, close["bin"], args, rv)
                    log["bin_id"] = close["bin"]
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
    # obstacles : pièces de la dernière vue (rapprochée si faite, sinon large) ; ouverture des
    # mors adaptée pour ne pas toucher les vis voisines
    grasp = grasp_poses(bot, target, args, obstacles_xy(scene, cal, q, k_, X, offset))
    if grasp[0] is None:
        print(f"Vis ignorée : {grasp[1]}")
        (args.skip_crowded if grasp[1] == CROWDED else args.skip).append(target["grasp"])
        return "hors_atteinte"
    T_pre, T_grasp, approach, gap = grasp
    open_value = args.pick_open if args.pick_open is not None else gripper_value(gap, args)
    print(f"  ouverture des mors {gap * 1000:.0f} mm (consigne {open_value:.0f})"
          + ("" if gap >= args.gap_default - 1e-6 else " : réduite à cause des vis voisines"))
    log["jaw_gap_mm"], log["gripper_open"] = round(gap * 1000, 1), round(open_value, 1)
    z_grasp = T_grasp[2, 3]
    if approach < args.approach - 1e-6:
        print(f"  pré-approche réduite à {approach * 100:.0f} cm (vis loin du robot)")
    view_xy = ((bcfg.get("boxes") or {}).get(target["bin"]) or {}).get("view_xy", bcfg.get("view_xy"))
    if poses is None and not args.drop_at_obs and view_xy is None:
        # sans bac (introuvable ou hors d'atteinte) la vis serait lâchée sur la table : on la laisse
        print(f"Bac {target['bin']} introuvable ou hors d'atteinte : vis laissée sur la table")
        args.skip.append(target["grasp"])
        return "bac_absent"
    log["grasp_target_mm"] = (T_grasp[:3, 3] * 1000).round(1).tolist()
    viz.pose(rv, "pre_saisie", T_pre)
    viz.pose(rv, "saisie", T_grasp, "saisie")
    # ouverture limitée : place libre autour de la vis, et au plus pick_open (un grand arc du
    # mors mobile touche la table et soulève le bras)
    robot.gripper(bot, open_value, wait=0.2)
    if not confirm(args, f"Pré-approche à {approach * 100:.0f} cm au-dessus de la vis ?"):
        return "annule"
    pv["status"] = "pre-approche"
    robot.move_pose(bot, T_pre, speed_deg_s=args.speed, correct=False)  # correction réservée à la descente
    if args.dry_run:
        pv["status"] = "dry-run : verifier les mors"
        print("--dry-run : arrêt 5 s à la pré-approche. Vérifie que les mors sont en travers de la tige.")
        time.sleep(5)
        if poses is None:
            robot.move_q(bot, q_obs, speed_deg_s=args.transit_speed, check=False, correct=False)
            bin_, poses = locate_bin(bin_, bot, pv, cal, k_, X, offset, bcfg, target["bin"], args, rv)
        if poses is not None:
            viz.pose(rv, "depose", kin.fk(k_, poses[1]), "dépose")
            pv["status"], pv["target"] = "dry-run : verifier la depose", bin_["drop"]
            go_to_bin(bot, k_, poses[0], bin_, args, q_obs)
            print("--dry-run : arrêt 5 s à la pré-approche du bac. Vérifie que la pince est au-dessus de l'ouverture.")
            time.sleep(5)
            log["bin"] = dict(bin_)
        return "dry-run"
    if not confirm(args, f"Descendre à {z_grasp * 1000:.0f} mm (table {target['table_z'] * 1000:.0f} mm) et saisir ?"):
        return "annule"
    pv["status"] = "descente"
    robot.move_pose(bot, T_grasp, speed_deg_s=args.speed / 2)
    pv["status"] = "fermeture"
    robot.gripper(bot, bot["grip_closed"])
    grip = robot.read_gripper(bot)
    held = grip > bot["grip_closed"] + 2.0  # mors bloqués par la pièce
    print(f"Pince : position {grip:.1f} (consigne {bot['grip_closed']}) -> "
          f"{'pièce probablement tenue' if held else 'pince fermée à vide ?'}")
    viz.note(rv, "Pièce tenue" if held else "Pince fermée à vide ?", "INFO" if held else "WARN")
    log["gripper_after_close"] = grip
    pv["status"], pv["target"] = "remontee", None
    robot.move_pose(bot, T_pre, speed_deg_s=args.speed / 2, correct=False)

    # 5. dépose : directement au bac repéré dans la vue large (par la pose d'observation si
    #    le trajet direct passe trop bas) ; sinon pose d'observation et recherche du bac
    pv["status"] = "vers le bac"
    if poses is None:
        robot.move_q(bot, q_obs, speed_deg_s=args.transit_speed, check=False, correct=False)
        bin_, poses = locate_bin(bin_, bot, pv, cal, k_, X, offset, bcfg, target["bin"], args, rv)
    if poses is not None:
        q_dpre, q_drop = poses
        T_drop = kin.fk(k_, q_drop)
        viz.pose(rv, "depose", T_drop, "dépose")
        log["bin"] = dict(bin_)
        log["drop_target_mm"] = (T_drop[:3, 3] * 1000).round(1).tolist()
        print(f"Dépose dans le bac {bin_['kind']} : {np.round(T_drop[:3, 3] * 1000, 1)} mm (base)")
        pv["status"], pv["target"] = "pre-approche du bac", bin_["drop"]
        go_to_bin(bot, k_, q_dpre, bin_, args, q_obs)
        pv["status"] = "descente dans le bac"
        robot.move_q(bot, q_drop, speed_deg_s=args.speed / 2, correct=False)
    if confirm(args, "Ouvrir la pince (dépose) ?"):
        pv["status"] = "depose"
        robot.gripper(bot, bot["grip_open"], wait=0.2)  # rien à serrer : pas d'attente de blocage
    if poses is not None:
        robot.move_q(bot, q_dpre, speed_deg_s=args.speed / 2, correct=False)
    if held and poses is None:
        return "hors_bac"  # tenue, mais lâchée à la pose d'observation : bac introuvable ou hors d'atteinte
    return "tenue" if held else "vide"


def build_parser(doc: str = __doc__) -> argparse.ArgumentParser:
    """Options de la prise ; 7_sort.py reprend les mêmes."""
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    obs = ap.add_mutually_exclusive_group()
    obs.add_argument("--here", action="store_true", help="pose d'observation placée à la main (aperçu)")
    obs.add_argument("--obs-q", type=float, nargs=5, help="angles de la pose d'observation (deg)")
    # par défaut : pose calculée pour que la caméra regarde le centre de la zone de travail
    ap.add_argument("--seg", choices=list(segment.SEGMENTERS), default=None, help="défaut : vision.segment")
    ap.add_argument("--weights", default=None, help="défaut : vision.weights")
    ap.add_argument("--zmin", type=float, default=0.10, help="profondeur min attendue (m)")
    ap.add_argument("--zmax", type=float, default=0.45)
    ap.add_argument("--close-dist", type=float, default=0.18, help="distance caméra-vis de la vue rapprochée (m)")
    ap.add_argument("--close-view", choices=("auto", "always", "never"), default="auto",
                    help="vue rapprochée : auto = sautée si la vis est bien mesurée en vue large")
    ap.add_argument("--no-close-view", action="store_true", help="= --close-view never")
    ap.add_argument("--approach", type=float, default=0.05, help="hauteur de pré-approche au-dessus du point (m)")
    ap.add_argument("--grasp-height", type=float, default=0.003,
                    help="hauteur du TCP au-dessus de la table à la saisie (m) ; trop bas, le bout du mors mobile "
                         "touche la table en se fermant et soulève le bras (voir robot.gripper.pick_open)")
    ap.add_argument("--pick-open", type=float, default=None,
                    help="force l'ouverture de pince avant la descente (0-100) ; défaut : adaptée aux vis "
                         "voisines, au plus robot.gripper.pick_open")
    ap.add_argument("--all", action="store_true",
                    help="range une à une toutes les vis voulues (--length), en repartant chaque fois de la pose "
                         "d'observation, jusqu'à ce qu'il n'en reste plus")
    ap.add_argument("--length", type=float, default=None,
                    help="longueur des vis à ranger (mm), dans un seul bac ; défaut : toutes")
    ap.add_argument("--bins", type=int, nargs="+", default=None, metavar="ID",
                    help="bacs où ranger, par id ArUco (clés de bins.boxes), ex. --bins 1 2 3 ; "
                         "défaut : le premier bac de la config")
    ap.add_argument("--lengths", type=float, nargs="+", default=None, metavar="MM",
                    help="longueur des vis de chaque bac, dans l'ordre de --bins, ex. --lengths 40 15 20")
    ap.add_argument("--tol", dest="length_tol", type=float, default=3.0, help="tolérance sur les longueurs (mm)")
    ap.add_argument("--watch", type=float, default=0.0, metavar="S",
                    help="--all : plus de vis à trier -> nouvelle vue toutes les S secondes (tri continu, "
                         "Ctrl+C pour arrêter) ; 0 = s'arrête")
    ap.add_argument("--max-picks", type=int, default=30, help="--all : nombre max de prises")
    ap.add_argument("--max-fails", type=int, default=3, help="--all : arrêt après ce nombre d'échecs de suite")
    ap.add_argument("--from-head", type=float, default=0.35, help="point de saisie, en fraction de longueur depuis la tête")
    ap.add_argument("--past-head", type=float, default=0.005,
                    help="point de saisie au moins à cette distance (m) après la fin de la tête (vis courtes)")
    ap.add_argument("--match-radius", type=float, default=0.04, help="rayon de recherche de la vis en vue rapprochée (m)")
    ap.add_argument("--table-tol", type=float, default=0.015,
                    help="écart max (m) entre la table vue et robot.table_z avant d'annuler")
    ap.add_argument("--speed", type=float, default=30.0,
                    help="vitesse des mouvements près des pièces (deg/s ; descentes et remontées à moitié)")
    ap.add_argument("--transit-speed", type=float, default=55.0,
                    help="vitesse des grands trajets : pose d'observation, vue rapprochée, bac, repos (deg/s, "
                         "plafonnée par robot.motion.max_speed_deg_s)")
    ap.add_argument("--settle", type=float, default=0.3,
                    help="attente (s) avant une photo, une fois le bras immobile")
    ap.add_argument("--dry-run", action="store_true", help="s'arrête à la pré-approche (ni descente ni fermeture)")
    ap.add_argument("--confirm", action="store_true", help="demande une confirmation avant chaque mouvement")
    ap.add_argument("--bin-retries", type=int, default=2,
                    help="bac de la vis non vu dans la vue large : nombre de nouvelles paires pour le chercher")
    ap.add_argument("--drop-at-obs", action="store_true", help="ignore les bacs : dépose à la pose d'observation")
    ap.add_argument("--no-live", action="store_true", help="pas de fenêtre de retour vidéo")
    ap.add_argument("--viz", nargs="?", const="live", default=None, metavar="ESSAI.rrd",
                    help="visualiseur Rerun en direct (+ enregistrement si un fichier .rrd est donné)")
    ap.add_argument("--fake", action="store_true", help="bras simulé")
    ap.add_argument("--images", default=None, help="dossier de paires (left/, right/) à la place des caméras")
    ap.add_argument("--config", default=None)
    return ap


def run(args) -> None:
    """Pose d'observation, puis une prise (ou toutes avec --all), retour vidéo et Rerun."""
    cfg = files.load_config(args.config)
    rcfg, vis = cfg["robot"], dict(cfg["vision"])
    if args.weights:
        vis["weights"] = args.weights
    bcfg = cfg.get("bins") or {}
    # classes de tri : (bac, longueur en mm ou None = toute vis)
    boxes = bcfg.get("boxes") or {}
    ids = args.bins if args.bins is not None else (list(boxes)[:1] or [None])
    lengths = args.lengths if args.lengths is not None else [args.length] * len(ids)
    if len(lengths) != len(ids):
        raise SystemExit(f"--bins ({len(ids)} bacs) et --lengths ({len(lengths)} longueurs) doivent avoir la même taille")
    unknown = [b for b in ids if b is not None and b not in boxes]
    if unknown and not args.drop_at_obs:
        raise SystemExit(f"Bac(s) {unknown} absent(s) de config.yaml (bins.boxes : {list(boxes)})")
    args.sort = list(zip(ids, lengths))
    args.allowed, args.missing = None, set()  # bacs repérés à la prise en cours (pick_once)
    args.bin_ids = list(dict.fromkeys(ids))
    args.table_ref = float(rcfg.get("table_z", 0.046))
    wcfg = rcfg.get("wrist_roll") or {}
    args.roll_ref, args.roll_max = float(wcfg.get("ref", 100.0)), float(wcfg.get("max_dev", 90.0))
    args.drop_tilt = float(bcfg.get("max_tilt_deg", 45.0))
    args.obs_dist = float((rcfg.get("observation") or {}).get("distance", 0.26))
    args.grasp_side = float(rcfg.get("grasp_side_mm", 0.0)) / 1000
    gcfg = rcfg.get("gripper") or {}
    table = sorted((float(k), float(v)) for k, v in (gcfg.get("gap_mm") or {0: 0.0, 100: 100.0}).items())
    args.gap_table = ([t[0] for t in table], [t[1] for t in table])  # consigne -> écart des mors (mm)
    args.gap_default = float(np.interp(float(gcfg.get("pick_open", 30.0)), *args.gap_table)) / 1000
    args.jaw_width = float(gcfg.get("jaw_width_mm", 16.0)) / 1000
    args.jaw_thick = float(gcfg.get("jaw_thickness_mm", 6.0)) / 1000
    args.jaw_clear = float(gcfg.get("clearance_mm", 2.0)) / 1000
    if args.no_close_view:
        args.close_view = "never"
    cal = calib.load(cfg)
    if cal["T_gripper_camL"] is None:
        raise SystemExit("Pas de calibration main-oeil : lancer 4_hand_eye.py solve --save")
    X = cal["T_gripper_camL"]
    offset = np.asarray(rcfg.get("vision_offset_mm", (0, 0, 0)), float) / 1000
    depth = stereo.make_depth(cal, args.zmin, args.zmax, method=vis.get("matcher", "sgbm"))
    seg = segment.get(vis, args.seg)
    seg_name = args.seg or vis.get("segment", "yolo")
    log_dir = files.resolve(LOG_DIR)
    log_dir.mkdir(parents=True, exist_ok=True)
    args.skip = []  # points de saisie hors d'atteinte : ignorés aux prises suivantes
    args.skip_crowded = []  # vis trop entourées : réessayées dès qu'une vis a été rangée

    at_rest = False
    with robot.session(rcfg, args.fake) as bot, cam.source(cfg["camera"], args.images) as grab:
        k_ = bot["kin"]
        bot["q_cmd"] = robot.read_q(bot)  # le retour vidéo reprojette la cible avec les angles commandés
        # avec --viz, le retour vidéo est dans Rerun : pas de fenêtres OpenCV
        pv = ui.start_preview(grab, cal, bot, X, display=not (args.no_live or args.viz))
        rv = (viz.start(args.viz, cal, k_, X, args.table_ref, offset, files.resolve(rcfg["kinematics"]["urdf"]))
              if args.viz else None)
        viz.follow(rv, pv, bot)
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
                robot.move_q(bot, q_obs, speed_deg_s=args.transit_speed, check=False, correct=False)

            # 2 à 5, une vis à la fois (--all : jusqu'à ce qu'il n'en reste plus, en repartant
            # chaque fois de la pose d'observation)
            st = {"bot": bot, "pv": pv, "cal": cal, "k_": k_, "X": X, "offset": offset, "depth": depth,
                  "seg": seg, "vis": vis, "bcfg": bcfg, "rcfg": rcfg, "rv": rv, "log_dir": log_dir,
                  "z_min0": bot["z_min"]}
            print(f"Tri : {sort_text(args)}")
            n_ok = {b: 0 for b in args.bin_ids}  # vis rangées par bac
            n_fail = n = 0
            counts = lambda: ", ".join(f"bac {b} : {c}" for b, c in n_ok.items())  # noqa: E731
            while n < (args.max_picks if args.all else 1):
                n += 1
                if args.all:
                    print(f"\n=== Prise {n} ({counts()}) ===")
                    viz.note(rv, f"Prise {n} : {counts()}")
                stamp = files.stamp()
                log = {"t": stamp, "seg": seg_name, "offset_mm": (offset * 1000).tolist(), "pick": n,
                       "sort": [[b, L] for b, L in args.sort], "length_tol_mm": args.length_tol}
                out = "erreur"
                t_pick = time.time()
                try:
                    out = pick_once(st, args, q_obs, log, stamp)
                    log["outcome"] = out
                    if not args.all and out in ("tenue", "hors_bac", "vide"):  # une seule vis : résultat noté à la main
                        pv["status"], pv["target"] = "retour au repos", None
                        at_rest = go_rest(bot, rcfg, args)
                        log["result"] = (input("Résultat (ok / rate / double / autre, Entrée = non noté) : ").strip()
                                         if not args.fake else "simulé")
                finally:
                    log.setdefault("outcome", out)
                    log["duration_s"] = round(time.time() - t_pick, 1)
                    if not (out == "aucune" and args.watch):  # pas une ligne par coup d'oeil sur une table vide
                        files.append_jsonl(log_dir / "pick_log.jsonl", log)
                if out == "aucune":
                    if args.all and args.watch > 0:
                        n -= 1  # un coup d'oeil n'est pas une prise
                        n_fail = 0
                        pv["status"], pv["target"] = "attente de nouvelles vis", None
                        print(f"Plus de vis à trier : nouvelle vue dans {args.watch:.0f} s (Ctrl+C pour arrêter)")
                        try:
                            time.sleep(args.watch)
                            continue
                        except KeyboardInterrupt:
                            print("Arrêt demandé")
                            break
                    print("Plus de vis à trier dans la vue large" + (" : terminé" if args.all else ""))
                    break
                if out in ("annule", "dry-run"):
                    break
                if out == "hors_atteinte":
                    continue  # vis mise de côté sans rien tenter : pas compté comme un échec
                if out == "tenue":
                    args.skip_crowded.clear()  # une voisine en moins : les vis entourées sont peut-être libres
                    n_ok[log.get("bin_id")] = n_ok.get(log.get("bin_id"), 0) + 1
                    n_fail = 0
                else:  # pince vide, vis ou bac hors d'atteinte : on réessaie, mais pas indéfiniment
                    n_fail += 1
                    if n_fail >= args.max_fails:
                        print(f"{n_fail} échecs de suite : arrêt")
                        break
            if args.all:
                print(f"-> vis rangées : {counts()}")
                viz.note(rv, f"Terminé : {counts()}")
            if not at_rest:
                pv["status"], pv["target"] = "retour au repos", None
                at_rest = go_rest(bot, rcfg, args)
            pv["status"] = "termine"
        finally:
            ui.stop_preview(pv)
            viz.stop(rv)
            print(f"-> journal {log_dir / 'pick_log.jsonl'}")
            if not args.fake and not at_rest:  # au repos, le bras replié tient seul
                input("TENEZ LE BRAS : le couple va être coupé. Entrée pour terminer...")


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
