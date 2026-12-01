"""Transformations homogènes 4x4. Convention : T_dest_src (p_dest = T_dest_src @ p_src)."""

import cv2
import numpy as np


def make_T(R=None, t=None) -> np.ndarray:
    """Matrice homogène 4x4 depuis R (3x3) et t (3,)."""
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = np.asarray(R, dtype=float)
    if t is not None:
        T[:3, 3] = np.asarray(t, dtype=float).ravel()
    return T


def invert_T(T: np.ndarray) -> np.ndarray:
    """Inverse d'une transformation rigide (sans inversion matricielle générique)."""
    R, t = T[:3, :3], T[:3, 3]
    return make_T(R.T, -R.T @ t)


def rot_x(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=float)


def rot_y(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=float)


def rot_z(deg: float) -> np.ndarray:
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=float)


def rvec_tvec_to_T(rvec, tvec) -> np.ndarray:
    """(rvec Rodrigues, tvec) OpenCV -> matrice 4x4."""
    R, _ = cv2.Rodrigues(np.asarray(rvec, dtype=float).reshape(3, 1))
    return make_T(R, tvec)


def transform_points(T: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Applique T à des points Nx3."""
    pts = np.atleast_2d(pts)
    return pts @ T[:3, :3].T + T[:3, 3]


def yaw_deg(T: np.ndarray) -> float:
    """Angle (deg) de l'axe x de T projeté dans le plan xy."""
    return float(np.degrees(np.arctan2(T[1, 0], T[0, 0])))


def rot_angle_deg(R: np.ndarray) -> float:
    """Angle (deg) d'une rotation."""
    return float(np.degrees(np.arccos(np.clip((np.trace(R[:3, :3]) - 1) / 2, -1, 1))))
