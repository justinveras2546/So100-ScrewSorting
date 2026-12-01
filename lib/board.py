"""Mires de calibration (section `board` de config.yaml).

Une mire est décrite par un dict : type, cols, rows, square_size (m), et pour la ChArUco
marker_size (m) et dictionary. Tailles à MESURER au pied à coulisse.
  chessboard : cols x rows = coins INTÉRIEURS du damier (10 x 7 cases -> 9 x 6)
  charuco    : cols x rows = nombre de CASES

Ajouter un type de mire : écrire ses trois fonctions (points 3D, détection, image à
imprimer) et l'ajouter à BOARDS. Le reste de la calibration ne change pas.
"""

from functools import lru_cache

import cv2
import numpy as np


# --- damier ---
def chessboard_points(b: dict) -> np.ndarray:
    grid = np.mgrid[0:b["cols"], 0:b["rows"]].T.reshape(-1, 2)
    pts = np.zeros((len(grid), 3), np.float64)
    pts[:, :2] = grid * b["square_size"]
    return pts


def chessboard_detect(gray: np.ndarray, b: dict):
    size = (b["cols"], b["rows"])
    # Détecteur "SB" (secteurs) : plus précis et plus robuste au flou et à la distorsion
    ok, corners = cv2.findChessboardCornersSB(gray, size, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    if not ok:
        ok, corners = cv2.findChessboardCorners(gray, size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
        if not ok:
            return None
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
    pts = corners.reshape(-1, 2).astype(np.float64)
    return np.arange(len(pts)), pts


def chessboard_image(b: dict, px_per_m: float) -> np.ndarray:
    sq = int(round(b["square_size"] * px_per_m))
    img = np.full(((b["rows"] + 1) * sq, (b["cols"] + 1) * sq), 255, np.uint8)
    for r in range(b["rows"] + 1):
        for c in range(b["cols"] + 1):
            if (r + c) % 2 == 0:
                img[r * sq:(r + 1) * sq, c * sq:(c + 1) * sq] = 0
    return img


# --- ChArUco ---
@lru_cache(maxsize=None)
def _charuco(cols, rows, square, marker, dictionary, legacy):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary))
    board = cv2.aruco.CharucoBoard((cols, rows), square, marker, d)
    board.setLegacyPattern(legacy)  # mire générée avec OpenCV < 4.6
    return board, cv2.aruco.CharucoDetector(board)


def charuco_board(b: dict):
    return _charuco(b["cols"], b["rows"], b["square_size"], b["marker_size"], b["dictionary"],
                    bool(b.get("legacy", False)))[0]


def charuco_points(b: dict) -> np.ndarray:
    return np.asarray(charuco_board(b).getChessboardCorners(), np.float64).reshape(-1, 3)


def charuco_detect(gray: np.ndarray, b: dict):
    detector = _charuco(b["cols"], b["rows"], b["square_size"], b["marker_size"], b["dictionary"],
                        bool(b.get("legacy", False)))[1]
    corners, ids, _, _ = detector.detectBoard(gray)
    if ids is None or len(ids) < 6:  # 6 coins minimum pour une pose fiable
        return None
    return ids.ravel().astype(int), corners.reshape(-1, 2).astype(np.float64)


def charuco_image(b: dict, px_per_m: float) -> np.ndarray:
    w = int(round(b["cols"] * b["square_size"] * px_per_m))
    h = int(round(b["rows"] * b["square_size"] * px_per_m))
    return charuco_board(b).generateImage((w, h), marginSize=0)


BOARDS = {
    "chessboard": {"points": chessboard_points, "detect": chessboard_detect, "image": chessboard_image},
    "charuco": {"points": charuco_points, "detect": charuco_detect, "image": charuco_image},
}


# --- interface commune ---
def object_points(b: dict) -> np.ndarray:
    """Tous les coins de la mire dans son repère (z = 0), forme (N, 3), indexés par id."""
    return BOARDS[b["type"]]["points"](b)


def center(b: dict) -> np.ndarray:
    return object_points(b).mean(axis=0)


def detect(img: np.ndarray, b: dict):
    """(ids (N,), points image (N, 2) sous-pixel) ou None si la mire est absente."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return BOARDS[b["type"]]["detect"](gray, b)


def view(img: np.ndarray, b: dict, name: str = ""):
    """Vue détectée : dict(name, ids, img_pts (N,2), obj_pts (N,3)), ou None."""
    det = detect(img, b)
    if det is None:
        return None
    ids, pts = det
    return {"name": name, "ids": ids, "img_pts": pts, "obj_pts": object_points(b)[ids]}


def image(b: dict, px_per_m: float) -> np.ndarray:
    """Image de la mire à imprimer (px_per_m = résolution d'impression)."""
    return BOARDS[b["type"]]["image"](b, px_per_m)
