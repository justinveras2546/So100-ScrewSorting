"""Cinématique du SO-101 : directe (ikpy, depuis le URDF), inverse (moindres carrés scipy),
passage caméra -> base et pose « regarder un point ».

Les angles sont en degrés « driver » (convention LeRobot use_degrees=True), dans l'ordre
ARM_JOINTS. Conversion vers les angles URDF : q_urdf = sign * (q_driver - offset), avec
offset / sign mesurés dans config.yaml (robot.kinematics).

Chaîne caméra -> base : p_base = FK(q) . T_pince_cam . p_camL + vision_offset
(T_pince_cam = calibration main-oeil, vision_offset = correction mesurée au toucher).
"""

import logging
import warnings

import numpy as np

from lib import files

log = logging.getLogger(__name__)

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
_AXES = {"X": 0, "Y": 1, "Z": 2}
_DOWN = np.array([0.0, 0.0, -1.0])
_DEG = 180.0 / np.pi


class IKError(RuntimeError):
    """La cinématique inverse n'a pas convergé vers la cible."""


def load(kcfg: dict) -> dict:
    """Chaîne ikpy depuis la section robot.kinematics. Renvoie le dict utilisé par fk / ik."""
    from ikpy.chain import Chain

    urdf = files.resolve(kcfg["urdf"])
    if not urdf.exists():
        raise FileNotFoundError(f"URDF introuvable : {urdf} (voir urdf/README.md)")
    names = kcfg.get("joints") or {"shoulder_pan": "Rotation", "shoulder_lift": "Pitch", "elbow_flex": "Elbow",
                                   "wrist_flex": "Wrist_Pitch", "wrist_roll": "Wrist_Roll"}
    axis = kcfg.get("approach_axis", "Z").strip().upper()
    if axis.lstrip("+-") not in _AXES:
        raise ValueError(f"approach_axis invalide : {axis}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ikpy avertit sur les liens fixes
        chain = Chain.from_urdf_file(str(urdf), base=kcfg.get("base_link"),
                                     tip={"name": kcfg.get("last_joint", "Wrist_Roll"), "type": "joint"},
                                     tip_offset=np.asarray(kcfg.get("tcp_offset", (0, 0, 0)), dtype=float),
                                     symbolic=False)
    link_names = [link.name for link in chain.links]
    missing = [j for j in names.values() if j not in link_names]
    if missing:
        raise ValueError(f"Joints absents du URDF : {missing} (disponibles : {link_names})")
    # indice de chaque joint bras (ordre ARM_JOINTS) dans le vecteur ikpy complet
    idx = [link_names.index(names[n]) for n in ARM_JOINTS]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chain = Chain(chain.links, active_links_mask=[i in idx for i in range(len(link_names))], name="so100")
    return {"chain": chain, "idx": idx,
            "offsets": np.array([(kcfg.get("offsets_deg") or {}).get(n, 0.0) for n in ARM_JOINTS], dtype=float),
            "signs": np.array([(kcfg.get("signs") or {}).get(n, 1.0) for n in ARM_JOINTS], dtype=float),
            "approach_axis": axis.lstrip("+-"), "approach_sign": -1.0 if axis.startswith("-") else 1.0}


def fk(kin: dict, q_deg) -> np.ndarray:
    """FK : 5 angles driver (deg) -> T_base_gripper (4x4, TCP)."""
    q = np.asarray(q_deg, dtype=float).ravel()
    full = np.zeros(len(kin["chain"].links))
    full[kin["idx"]] = np.deg2rad(kin["signs"] * (q - kin["offsets"]))
    return np.asarray(kin["chain"].forward_kinematics(full), dtype=float)


def bounds_deg(kin: dict) -> tuple[np.ndarray, np.ndarray]:
    """Butées articulaires du URDF converties en degrés driver."""
    b = np.array([kin["chain"].links[i].bounds for i in kin["idx"]], dtype=float)
    ends = np.rad2deg(b) / kin["signs"][:, None] + kin["offsets"][:, None]
    # LeRobot (use_degrees) ne dépasse jamais +-180 deg, même pour le moteur à tour complet
    return np.maximum(ends.min(axis=1), -180.0), np.minimum(ends.max(axis=1), 180.0)


def _approach(kin, T):
    """Axe d'approche du TCP (doit valoir -z base pour une saisie verticale)."""
    return T[:3, _AXES[kin["approach_axis"]]] * kin["approach_sign"]


def _yaw_dir(kin, T):
    """Direction horizontale (cos, sin) du premier axe du TCP perpendiculaire à l'approche."""
    v = T[:2, 0 if kin["approach_axis"] != "X" else 1]
    return v / max(float(np.linalg.norm(v)), 1e-9)


def _pose_errors(kin, q, p_t, yaw_t):
    """(position m, axe d'approche deg, lacet deg) de la configuration q."""
    T = fk(kin, q)
    e_pos = float(np.linalg.norm(T[:3, 3] - p_t))
    e_axis = float(np.degrees(np.arccos(np.clip(_approach(kin, T) @ _DOWN, -1.0, 1.0))))
    e_yaw = float(np.degrees(np.arccos(np.clip(_yaw_dir(kin, T) @ yaw_t, -1.0, 1.0))))
    return e_pos, e_axis, e_yaw


def _ik_seeds(q0, lo, hi):
    """q_init d'abord, puis une grille de postures (épaule, coude, poignet) autour de q_init."""
    yield np.clip(q0, lo, hi)
    for lift in (-40.0, -10.0, 20.0):
        for elbow in (20.0, 50.0, 80.0):
            for flex in (30.0, 60.0, 90.0):
                yield np.clip(np.array([q0[0], lift, elbow, flex, q0[4]]), lo + 1e-6, hi - 1e-6)


def ik(kin: dict, T_target: np.ndarray, q_init=None, tol_pos: float = 2e-3, tol_axis_deg: float = 2.0,
       tol_yaw_deg: float = 5.0) -> np.ndarray:
    """IK : T_base_gripper cible -> 5 angles driver (deg).

    Bras 5 DDL : on impose la position, l'axe d'approche vertical (vers le bas) et le lacet de
    T_target, dans les butées du URDF. Moindres carrés bornés (scipy) lancés depuis q_init puis
    depuis une grille de configurations « coude haut » : l'optimiseur local d'ikpy restait
    bloqué dans des minimums locaux. Parmi les solutions valides, on garde la plus proche de
    q_init (continuité du mouvement). Lève IKError si la position ou l'axe ne sont pas atteints.
    """
    from scipy.optimize import least_squares

    q0 = np.zeros(len(ARM_JOINTS)) if q_init is None else np.asarray(q_init, dtype=float)
    lo, hi = bounds_deg(kin)
    p_t = np.asarray(T_target[:3, 3], dtype=float)
    yaw_t = _yaw_dir(kin, T_target)

    def residuals(q):
        T = fk(kin, q)
        r_pos = (T[:3, 3] - p_t) * 1000.0                        # mm
        r_axis = np.cross(_approach(kin, T), _DOWN) * _DEG       # ~deg
        r_yaw = (_yaw_dir(kin, T) - yaw_t) * _DEG                # ~deg
        return np.concatenate([r_pos, r_axis, r_yaw])

    best, valid = None, []
    for seed in _ik_seeds(q0, lo, hi):
        sol = least_squares(residuals, seed, bounds=(lo, hi), method="trf", max_nfev=300, xtol=1e-10, ftol=1e-10)
        errs = _pose_errors(kin, sol.x, p_t, yaw_t)
        if best is None or errs[0] + errs[1] / 1000 < best[1][0] + best[1][1] / 1000:
            best = (sol.x, errs)
        if errs[0] <= tol_pos and errs[1] <= tol_axis_deg:
            valid.append((sol.x, errs))
            if len(valid) >= 3 or np.allclose(seed, np.clip(q0, lo, hi)):
                break  # la graine q_init a convergé : solution continue, inutile de chercher plus

    if not valid:
        _, (e_pos, e_axis, _) = best
        raise IKError(f"IK : cible non atteinte (position {e_pos * 1000:.1f} mm, axe {e_axis:.1f}°)")
    q, (_, _, e_yaw) = min(valid, key=lambda s: np.linalg.norm(s[0] - q0))
    if e_yaw > tol_yaw_deg:
        log.warning("IK : lacet non atteint (%.1f°)", e_yaw)
    return q


# ======================================================================
# Caméra <-> base
# ======================================================================
def ik_tilted(kin: dict, p_target, roll_deg: float, q_init=None, max_tilt_deg: float = 45.0,
              tol_pos: float = 2e-3) -> tuple[np.ndarray, float]:
    """IK en position seule, pour la dépose (on lâche une vis : l'orientation importe peu) :
    roulis du poignet fixé à roll_deg (câble de la caméra), pince aussi verticale que possible.
    Plus haut et plus loin que la pince verticale. Renvoie (angles driver, inclinaison en deg) ;
    IKError si la position n'est pas atteinte ou si la pince penche de plus de max_tilt_deg."""
    from scipy.optimize import least_squares

    q0 = np.zeros(len(ARM_JOINTS)) if q_init is None else np.asarray(q_init, dtype=float)
    lo, hi = bounds_deg(kin)
    p_t = np.asarray(p_target, dtype=float)

    def residuals(x):  # x : les 4 premiers joints, le roulis est fixé
        T = fk(kin, np.r_[x, roll_deg])
        # position imposée ; verticalité seulement préférée (poids faible)
        return np.concatenate([(T[:3, 3] - p_t) * 1000.0, 0.1 * np.cross(_approach(kin, T), _DOWN) * _DEG])

    best = None
    for seed in [np.clip(q0, lo, hi)] + list(_ik_seeds(q0, lo, hi)):
        sol = least_squares(residuals, seed[:4], bounds=(lo[:4], hi[:4]), method="trf", max_nfev=300)
        q = np.r_[sol.x, roll_deg]
        T = fk(kin, q)
        e_pos = float(np.linalg.norm(T[:3, 3] - p_t))
        tilt = float(np.degrees(np.arccos(np.clip(_approach(kin, T) @ _DOWN, -1, 1))))
        if e_pos <= tol_pos and tilt <= max_tilt_deg and (best is None or tilt < best[1]):
            best = (q, tilt)
            if tilt < 1.0:
                break
    if best is None:
        raise IKError(f"IK inclinée : {np.round(p_t * 1000)} mm non atteint avec moins de {max_tilt_deg:.0f}° d'inclinaison")
    return best


def cam_to_base(kin: dict, p_cam, q, T_gc: np.ndarray, offset=None) -> np.ndarray:
    """Point(s) du repère caméra gauche (m, (...,3)) vers le repère base, angles driver q."""
    T = fk(kin, q) @ T_gc
    p = np.asarray(p_cam, float) @ T[:3, :3].T + T[:3, 3]
    return p if offset is None else p + offset


def dir_cam_to_base(kin: dict, v_cam, q, T_gc: np.ndarray) -> np.ndarray:
    """Direction(s) du repère caméra gauche vers le repère base (rotation seule)."""
    return np.asarray(v_cam, float) @ (fk(kin, q) @ T_gc)[:3, :3].T


def look_at(kin: dict, T_gc: np.ndarray, target, dist: float, q0, z_min: float = 0.0,
            reg: float = 0.02) -> np.ndarray:
    """Angles qui placent la caméra gauche à `dist` (m) du point `target` (repère base), son axe
    optique passant par le point. Le bras ayant 5 axes, les 2 degrés restants sont réglés au plus
    près de q0 (terme de régularisation `reg`, en mm par degré). Moindres carrés bornés, plusieurs
    départs. Lève IKError si la visée est impossible (écart > 5 mm) ou si le TCP passe sous z_min.
    """
    from scipy.optimize import least_squares

    lo, hi = bounds_deg(kin)
    target, q0 = np.asarray(target, float), np.asarray(q0, float)

    def residuals(q):
        T = fk(kin, q) @ T_gc
        aim = T[:3, 3] + dist * T[:3, 2] - target  # point visé à dist sur l'axe optique
        return np.concatenate([aim * 1000.0, reg * (q - q0)])

    best = None
    for seed in (q0, *(np.clip(q0 + d, lo, hi) for d in
                       ([0, -20, 20, 0, 0], [0, 20, -20, 0, 0], [0, 0, 0, 25, 0], [0, 0, 0, -25, 0]))):
        sol = least_squares(residuals, np.clip(seed, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=300)
        err = float(np.linalg.norm(sol.fun[:3]))
        if fk(kin, sol.x)[2, 3] >= z_min and (best is None or err < best[1]):
            best = (sol.x, err)
    if best is None or best[1] > 5.0:
        raise IKError("visée impossible : point hors de portée de la caméra à cette distance")
    return best[0]
