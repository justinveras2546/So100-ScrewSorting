"""Passage caméra -> repère base du robot, et pose « regarder un point » (robotique).

Chaîne : p_base = FK(q) . T_pince_cam . p_camL + vision_offset
(T_pince_cam = calibration main-oeil, vision_offset = correction constante mesurée au toucher).
"""

from __future__ import annotations

import numpy as np

from sorting.geometry.kinematics import IKError


def cam_to_base(p_cam: np.ndarray, q: np.ndarray, kin, T_gc: np.ndarray, offset: np.ndarray | None = None
                ) -> np.ndarray:
    """Point(s) du repère caméra gauche (m, (...,3)) vers le repère base, angles driver q."""
    T = kin.fk(q) @ T_gc
    p = np.asarray(p_cam, float) @ T[:3, :3].T + T[:3, 3]
    return p if offset is None else p + offset


def dir_cam_to_base(v_cam: np.ndarray, q: np.ndarray, kin, T_gc: np.ndarray) -> np.ndarray:
    """Direction(s) du repère caméra gauche vers le repère base (rotation seule)."""
    return np.asarray(v_cam, float) @ (kin.fk(q) @ T_gc)[:3, :3].T


def look_at(kin, T_gc: np.ndarray, target: np.ndarray, dist: float, q0: np.ndarray,
            z_min: float = 0.0, reg: float = 0.02) -> np.ndarray:
    """Angles qui placent la caméra gauche à `dist` (m) du point `target` (repère base), son axe
    optique passant par le point. Le bras ayant 5 axes, les 2 degrés restants sont réglés au plus
    près de q0 (terme de régularisation `reg`, en mm par degré). Moindres carrés bornés, plusieurs
    départs. Lève IKError si la visée est impossible (écart > 5 mm) ou si le TCP passe sous z_min.
    """
    from scipy.optimize import least_squares

    lo, hi = kin.bounds_deg()
    target = np.asarray(target, float)

    def residuals(q):
        T = kin.fk(q) @ T_gc
        aim = T[:3, 3] + dist * T[:3, 2] - target  # point visé à dist sur l'axe optique
        return np.concatenate([aim * 1000.0, reg * (q - q0)])

    best = None
    for seed in (q0, *(np.clip(q0 + d, lo, hi) for d in
                       ([0, -20, 20, 0, 0], [0, 20, -20, 0, 0], [0, 0, 0, 25, 0], [0, 0, 0, -25, 0]))):
        sol = least_squares(residuals, np.clip(seed, lo + 1e-6, hi - 1e-6), bounds=(lo, hi), max_nfev=300)
        err = float(np.linalg.norm(sol.fun[:3]))
        if kin.fk(sol.x)[2, 3] >= z_min and (best is None or err < best[1]):
            best = (sol.x, err)
    if best is None or best[1] > 5.0:
        raise IKError("visée impossible : point hors de portée de la caméra à cette distance")
    return best[0]
