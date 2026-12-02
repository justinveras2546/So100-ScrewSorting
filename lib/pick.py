"""Prise et dépose, communes à 6_pick.py (vis) et 7_sort_objects.py (objets appris).

Pince verticale, mors fermant en travers de l'axe de la pièce ; des deux lacets possibles
(à 180° l'un de l'autre), celui qui tourne le moins le poignet. Rotation du poignet limitée
autour de robot.wrist_roll.ref (au-delà, le câble USB de la caméra se tord et se débranche).
Dépose au-dessus de l'ouverture d'un bac repéré par son marqueur ArUco (lib/markers.py) :
pince éventuellement inclinée (bins.max_tilt_deg), poignet à sa rotation de référence.

Deux façons d'enchaîner les mouvements :
- 6_pick.py : poses visées l'une après l'autre (robot.move_pose / move_q), garde-fous de
  robot.py à chaque pas, trajet direct vers le bac contrôlé par `path_clear` ;
- 7_sort_objects.py : trajet articulaire entier calculé d'avance (`plan_pick`), vérifié point
  par point AVANT le premier mouvement (`validate_path`), puis exécuté avec contrôle de l'écart
  de suivi après chaque mouvement (`execute_pick`).

Les réglages qui diffèrent entre les deux scripts (vitesse, correction statique, tolérance de
suivi) sont des arguments : chaque script garde les siens.
"""

import numpy as np

from lib import kin, markers, robot
from lib.geom import make_T, rot_z

STEP_DEG = 0.1      # pas max d'interpolation pour la vérification d'un trajet (deg)
MAX_TRACKING = 3.0  # écart max (deg) consigne / position lue après un mouvement de execute_pick


def limits(rcfg: dict, bcfg: dict) -> dict:
    """Réglages de prise lus dans la config : table_z (table de repli, repère base), roll_ref et
    roll_max (robot.wrist_roll), max_tilt (inclinaison max de la pince à la dépose)."""
    wcfg = rcfg.get("wrist_roll") or {}
    return {"table_z": float(rcfg.get("table_z", 0.046)),
            "roll_ref": float(wcfg.get("ref", 100.0)), "roll_max": float(wcfg.get("max_dev", 90.0)),
            "max_tilt": float(bcfg.get("max_tilt_deg", 45.0))}


# ======================================================================
# Saisie : pince verticale, poignet le moins tourné
# ======================================================================
def roll_dev(q, roll_ref: float) -> float:
    """Rotation du poignet (deg) par rapport à sa position de référence (câble de la caméra)."""
    return abs((q[4] - roll_ref + 180.0) % 360.0 - 180.0)


def wrist_dev(bot: dict, T, roll_ref: float, roll_max: float):
    """Rotation du poignet (deg) par rapport à roll_ref pour atteindre T (IK depuis la position
    actuelle), ou None si T est hors du workspace, inatteignable ou demande de tourner au-delà
    de roll_max."""
    try:
        robot.check_pose(bot, T)
        q = kin.ik(bot["kin"], T, q_init=robot.read_q(bot))
    except (kin.IKError, robot.SafetyError):
        return None
    dev = roll_dev(q, roll_ref)
    return dev if dev <= roll_max else None


def cross_yaw(axis) -> float:
    """Lacet (deg) de la pince verticale dont les mors ferment en travers de `axis` (repère base) :
    axe x du TCP perpendiculaire à la pièce."""
    return float(np.degrees(np.arctan2(axis[1], axis[0]))) + 90.0


def vertical_grasp(bot: dict, xy, z: float, axis, approach: float, roll_ref: float, roll_max: float):
    """(T_pre, T_grasp) : saisie verticale en (xy, z) et pré-approche `approach` au-dessus, mors en
    travers de `axis` ; des deux lacets, celui qui tourne le moins le poignet. None si aucun des
    deux n'est atteignable (workspace, IK, poignet au-delà de roll_max)."""
    yaw0 = cross_yaw(axis)
    best = None
    for yaw in (yaw0, yaw0 + 180.0):
        Tp = make_T(rot_z(yaw), [xy[0], xy[1], z + approach])
        Tg = make_T(rot_z(yaw), [xy[0], xy[1], z])
        d = wrist_dev(bot, Tg, roll_ref, roll_max)
        if d is not None and wrist_dev(bot, Tp, roll_ref, roll_max) is not None and (best is None or d < best[0]):
            best = (d, Tp, Tg)
    return None if best is None else best[1:]


# ======================================================================
# Dépose dans un bac
# ======================================================================
def drop_poses(bot: dict, bin_: dict, table_z: float, roll_ref: float, max_tilt: float, approach: float,
               z_floor: float, q_seed):
    """(angles de pré-approche, angles de dépose) au-dessus de l'ouverture du bac (dict de
    markers.find_bin), ou None si hors d'atteinte. On lâche la pièce : la pince peut pencher
    (jusqu'à max_tilt, ce qui monte plus haut et plus loin que la pince verticale) et le poignet
    reste à roll_ref (câble de la caméra). Pré-approche réduite (moitié, puis aucune), puis dépose
    abaissée par pas de 1 cm jusqu'à z_floor (repère base) si besoin."""
    p = bin_["drop"]
    z0 = bin_["drop_z"] if bin_["drop_height"] is None else table_z + bin_["drop_height"]
    print(f"  dessus du bac à {(bin_['drop'][2] - table_z) * 1000:.0f} mm de la table (marqueur), "
          f"dépose visée à {(z0 - table_z) * 1000:.0f} mm")

    def solve(z, seed):
        try:
            q, tilt = kin.ik_tilted(bot["kin"], [p[0], p[1], z], roll_ref, seed, max_tilt)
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
                    print(f"  dépose abaissée à {(z - table_z) * 1000:.0f} mm de la table (hors d'atteinte plus haut)")
                print(f"  dépose prévue à {(z - table_z) * 1000:.0f} mm de la table, pince inclinée de "
                      f"{drop[1]:.0f}°, pré-approche {a * 100:.1f} cm")
                return pre[0], drop[0]
    return None


def bin_drop(bot: dict, bin_: dict, bcfg: dict, table_z: float, roll_ref: float, max_tilt: float, q_seed):
    """drop_poses avec les réglages de la section bins : pré-approche bins.approach, plancher à
    bins.drop_margin_min au-dessus du marqueur (une pièce qui accroche le bord)."""
    z_floor = bin_["drop"][2] + float(bcfg.get("drop_margin_min", 0.02))
    return drop_poses(bot, bin_, table_z, roll_ref, max_tilt, float(bcfg.get("approach", 0.05)), z_floor, q_seed)


def drop_angles(bin_name: str, taught: dict, bot: dict, cfg: dict, img_l, img_r, q, cal: dict, offset) -> list:
    """Angles jusqu'au point de dépose du bac `bin_name` : pose apprise (`taught`, {bac: 5 angles
    driver}), sinon marqueur ArUco du bac bins.boxes.<bac> vu dans la paire (img_l, img_r) prise
    aux angles q, et bin_drop. ValueError si le bac est inconnu, non vu ou hors d'atteinte."""
    if bin_name in taught:
        return [taught[bin_name]]
    bcfg = cfg.get("bins") or {}
    if bin_name not in (bcfg.get("boxes") or {}):
        raise ValueError(f"Bac « {bin_name} » : ni pose apprise (bin --name {bin_name}), ni marqueur dans bins.boxes")
    found = markers.find_bin(img_l, q, cal, bot["kin"], cal["T_gripper_camL"], offset, bcfg, bin_name, img_r=img_r)
    if found is None:
        raise ValueError(f"Marqueur du bac « {bin_name} » non vu depuis la pose d'observation")
    lim = limits(cfg["robot"], bcfg)
    poses = bin_drop(bot, found, bcfg, lim["table_z"], lim["roll_ref"], lim["max_tilt"], q)
    if poses is None:
        raise ValueError(f"Bac « {bin_name} » hors d'atteinte")
    return list(poses)


# ======================================================================
# Vérification des trajets
# ======================================================================
def path_clear(k_: dict, q_a, q_b, bin_: dict, table_z: float, n: int = 25, bin_radius: float = 0.12) -> bool:
    """Le trajet articulaire linéaire (celui de robot.move_q) de q_a à q_b passe-t-il sans
    risque ? TCP à 2 cm au moins au-dessus du bac à moins de bin_radius de son ouverture,
    à 3 cm au moins au-dessus de la table ailleurs. Sinon, passer par la pose d'observation."""
    q_a, q_b = np.asarray(q_a, float), np.asarray(q_b, float)
    for s in np.linspace(0, 1, n):
        p = kin.fk(k_, q_a + (q_b - q_a) * s)[:3, 3]
        near_bin = np.linalg.norm(p[:2] - bin_["drop"][:2]) < bin_radius
        if p[2] < (bin_["drop"][2] + 0.02 if near_bin else table_z + 0.03):
            return False
    return True


def validate_path(bot: dict, waypoints, step_deg: float = STEP_DEG) -> None:
    """Vérifie chaque point ET l'interpolation entre points AVANT tout mouvement : butées
    articulaires et workspace du TCP (robot.check_q ; pas de détection de collision du bras
    entier). ValueError (point invalide, butée) ou robot.SafetyError (workspace)."""
    lo, hi = kin.bounds_deg(bot["kin"])
    qs = [np.asarray(q, float) for q in waypoints]
    if any(q.shape != (5,) or not np.isfinite(q).all() for q in qs):
        raise ValueError("Cinq angles driver finis attendus par point")
    for q in qs:
        if np.any(q < lo) or np.any(q > hi):
            raise ValueError("Butée articulaire dépassée")
        robot.check_q(bot, q)
    for a, b in zip(qs, qs[1:]):
        # au moins aussi fin que l'exécution, points intermédiaires compris
        n = max(2, int(np.ceil(np.max(abs(b - a)) / step_deg)) + 1)
        for t in np.linspace(0, 1, n):
            robot.check_q(bot, a + (b - a) * t)


# ======================================================================
# Prise planifiée d'avance (7_sort_objects.py)
# ======================================================================
def plan_pick(bot: dict, xyz, axis, z: float, q_obs, drop: list, open_value: float, approach: float = 0.05,
              roll_ref: float = 100.0, roll_max: float = 90.0, n_descent: int = 15,
              step_deg: float = STEP_DEG) -> dict:
    """Trajet articulaire complet d'une prise verticale en (xyz[0], xyz[1], z), mors en travers de
    `axis` : observation -> pré-approche -> descente (n_descent points, échantillonnée en cartésien)
    -> remontée -> observation -> `drop` (angles jusqu'au point de dépose : [pose du bac] ou
    [pré-approche, dépose]) -> retour -> observation. Les deux lacets sont planifiés, celui qui
    tourne le moins le poignet est gardé. ValueError si aucun trajet n'est valide (validate_path)."""
    if not drop:
        raise ValueError("Pose de dépose du bac inconnue")
    yaw = cross_yaw(axis)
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
            for zz in np.linspace(z + approach, z, n_descent + 1)[1:]:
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
            validate_path(bot, path, step_deg)
            plans.append((dev, {"q_observation": q0.tolist(), "q_pre": qp.tolist(),
                                "descent": [q.tolist() for q in descent], "drop": [q.tolist() for q in drop],
                                "grasp_xyz_m": grasp[:3, 3].tolist(), "open_value": open_value,
                                "path": [q.tolist() for q in path]}))
        except (ValueError, RuntimeError) as e:  # IKError et SafetyError sont des RuntimeError
            failures.append(str(e))
    if not plans:
        raise ValueError("Aucun trajet de prise valide : " + "; ".join(failures))
    return min(plans, key=lambda p: p[0])[1]


def follow(bot: dict, q, speed: float, max_tracking: float = MAX_TRACKING) -> None:
    """Un mouvement vérifié (robot.move_q, check=True) puis contrôle de l'écart de suivi.

    correct=False : la correction statique enverrait des consignes non vérifiées par validate_path.
    RuntimeError si le bras s'arrête à plus de max_tracking degrés de la consigne."""
    robot.move_q(bot, q, speed_deg_s=speed, check=True, correct=False)
    err = np.max(abs(robot.read_q(bot) - np.asarray(q, float)))
    if err > max_tracking:
        raise RuntimeError(f"Écart de suivi {err:.1f}° > {max_tracking}° : arrêt avant le mouvement suivant")


def execute_pick(bot: dict, plan: dict, speed: float, max_tracking: float = MAX_TRACKING,
                 step_deg: float = STEP_DEG) -> None:
    """Exécute un plan de plan_pick relu : seulement après nouvelle prise de vue et confirmation
    de l'opérateur. Refuse si le bras a bougé de plus de 0,5° depuis l'observation ; le trajet
    est revérifié avant le premier mouvement."""
    if np.max(abs(robot.read_q(bot) - plan["q_observation"])) > .5:
        raise ValueError("Le bras a bougé depuis l'observation : reprendre la scène")
    validate_path(bot, plan["path"], step_deg)
    robot.gripper(bot, plan["open_value"])
    follow(bot, plan["q_pre"], speed, max_tracking)
    for q in plan["descent"]:
        follow(bot, q, speed, max_tracking)
    robot.gripper(bot, bot["grip_closed"])
    for q in plan["descent"][-2::-1]:
        follow(bot, q, speed, max_tracking)
    follow(bot, plan["q_pre"], speed, max_tracking)
    follow(bot, plan["q_observation"], speed, max_tracking)
    for q in plan["drop"]:
        follow(bot, q, speed, max_tracking)
    robot.gripper(bot, bot["grip_open"])
    for q in plan["drop"][-2::-1]:
        follow(bot, q, speed, max_tracking)
    follow(bot, plan["q_observation"], speed, max_tracking)
