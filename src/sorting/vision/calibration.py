"""Calibration intrinsèque (damier) et hand-eye (eye-in-hand)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sorting.geometry.transforms import make_T, rvec_tvec_to_T


@dataclass
class Board:
    """Damier : nombre de coins intérieurs et taille d'une case (m)."""

    cols: int = 9
    rows: int = 6
    square_size: float = 0.025

    def object_points(self) -> np.ndarray:
        """Coins du damier dans le repère mire (z=0), forme (N,3)."""
        grid = np.mgrid[0 : self.cols, 0 : self.rows].T.reshape(-1, 2)
        pts = np.zeros((self.cols * self.rows, 3), np.float32)
        pts[:, :2] = grid * self.square_size
        return pts


def find_corners(img: np.ndarray, board: Board) -> np.ndarray | None:
    """Détecte et affine les coins du damier ; None si absent."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    ok, corners = cv2.findChessboardCorners(gray, (board.cols, board.rows))
    if not ok:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)


def calibrate_intrinsics(images: list[np.ndarray], board: Board) -> tuple[np.ndarray, np.ndarray, float]:
    """Calibre K et dist à partir d'images du damier. Renvoie (K, dist, rms px)."""
    obj_pts, img_pts = [], []
    size = None
    for img in images:
        corners = find_corners(img, board)
        if corners is None:
            continue
        obj_pts.append(board.object_points())
        img_pts.append(corners)
        size = img.shape[1], img.shape[0]
    if len(obj_pts) < 3:
        raise ValueError(f"Damier trouvé dans {len(obj_pts)} images seulement (>= 3 requis)")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
    return K, dist.ravel(), float(rms)


def board_pose(img: np.ndarray, board: Board, K: np.ndarray, dist: np.ndarray) -> np.ndarray | None:
    """Pose du damier dans le repère caméra (T_cam_target) ; None si non détecté."""
    corners = find_corners(img, board)
    if corners is None:
        return None
    ok, rvec, tvec = cv2.solvePnP(board.object_points(), corners, K, dist)
    return rvec_tvec_to_T(rvec, tvec) if ok else None


def calibrate_hand_eye(T_base_gripper_list: list[np.ndarray], T_cam_target_list: list[np.ndarray]) -> np.ndarray:
    """Hand-eye eye-in-hand (méthode PARK). Renvoie T_gripper_cam."""
    if len(T_base_gripper_list) != len(T_cam_target_list) or len(T_base_gripper_list) < 3:
        raise ValueError("Au moins 3 paires de poses de même longueur sont requises")
    R_g2b = [T[:3, :3] for T in T_base_gripper_list]
    t_g2b = [T[:3, 3].reshape(3, 1) for T in T_base_gripper_list]
    R_t2c = [T[:3, :3] for T in T_cam_target_list]
    t_t2c = [T[:3, 3].reshape(3, 1) for T in T_cam_target_list]
    R, t = cv2.calibrateHandEye(R_g2b, t_g2b, R_t2c, t_t2c, method=cv2.CALIB_HAND_EYE_PARK)
    return make_T(R, t)


def save_intrinsics(path: str | Path, K: np.ndarray, dist: np.ndarray) -> None:
    np.savez(path, K=K, dist=dist)


def load_intrinsics(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["K"], data["dist"]


def save_hand_eye(path: str | Path, T_gripper_cam: np.ndarray) -> None:
    np.savez(path, T_gripper_cam=T_gripper_cam)


def load_hand_eye(path: str | Path) -> np.ndarray:
    return np.load(path)["T_gripper_cam"]
