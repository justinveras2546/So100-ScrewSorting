"""Disparité dense et nuage de points sur une paire rectifiée (étape 3 du pipeline).

Bibliothèque : OpenCV (`StereoSGBM`, `reprojectImageTo3D`). La relation utilisée est celle
du cours (paire rectifiée) :

    disparité d = x_gauche - x_droite = f * B / Z      =>      Z = f * B / d

Toutes les coordonnées 3D sont en mètres, dans le repère de la caméra gauche RECTIFIÉE ;
`rect_to_cam` les ramène dans le repère de la caméra gauche d'origine (celui de la main-oeil).

Ajouter une méthode d'appariement : une fonction (min_disp, num_disp, block_size) -> objet
avec `.compute(gauche_gris, droite_gris)` (disparité x16, comme OpenCV), ajoutée à MATCHERS.
"""

import cv2
import numpy as np

from lib import calib as calib_


def sgbm(min_disp: int, num_disp: int, block_size: int):
    return cv2.StereoSGBM_create(
        minDisparity=min_disp, numDisparities=num_disp, blockSize=block_size,
        P1=8 * 3 * block_size ** 2, P2=32 * 3 * block_size ** 2, disp12MaxDiff=1,
        uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)


MATCHERS = {"sgbm": sgbm}


def make_depth(cal: dict, z_min: float = 0.12, z_max: float = 0.45, scale: float = 0.5, block_size: int = 5,
               method: str = "sgbm") -> dict:
    """Réglage de l'appariement pour la plage de profondeur [z_min, z_max] (m).

    `scale` : calcul à résolution réduite (x4 plus rapide), disparité remise à l'échelle.
    """
    fb = calib_.f_rect(cal) * calib_.baseline(cal)  # f * B (px * m)
    d_min, d_max = fb / z_max * scale, fb / z_min * scale
    min_disp = int(np.floor(d_min))
    num = int(np.ceil((d_max - min_disp) / 16.0)) * 16  # multiple de 16 exigé par OpenCV
    return {"cal": cal, "scale": scale, "min_disp": min_disp,
            "matcher": MATCHERS[method](min_disp, max(16, num), block_size)}


def K_rect(cal: dict) -> np.ndarray:
    """Intrinsèques de la caméra gauche rectifiée (3x3, depuis P1)."""
    return cal["P1"][:3, :3]


def disparity(depth: dict, rect_l: np.ndarray, rect_r: np.ndarray) -> np.ndarray:
    """Disparité (px, pleine résolution, float32) ; NaN là où il n'y a pas de correspondance."""
    scale = depth["scale"]
    size = (int(rect_l.shape[1] * scale), int(rect_l.shape[0] * scale))
    gl = cv2.cvtColor(cv2.resize(rect_l, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(cv2.resize(rect_r, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    d = depth["matcher"].compute(gl, gr).astype(np.float32) / 16.0  # OpenCV rend 16 x la disparité
    d[d < depth["min_disp"]] = np.nan
    d = cv2.resize(d, (rect_l.shape[1], rect_l.shape[0]), interpolation=cv2.INTER_NEAREST)
    return d / scale


def points(cal: dict, disp: np.ndarray) -> np.ndarray:
    """Nuage de points HxWx3 (m, repère gauche rectifié) ; NaN là où la disparité manque."""
    pts = cv2.reprojectImageTo3D(np.nan_to_num(disp, nan=-1.0), cal["Q"].astype(np.float64))
    pts[~np.isfinite(disp) | (disp <= 0)] = np.nan
    return pts


def rect_to_cam(cal: dict, pts: np.ndarray) -> np.ndarray:
    """Points (..., 3) du repère gauche rectifié vers le repère caméra gauche d'origine."""
    return pts @ cal["R1"]  # X_cam = R1^T X_rect, en lignes : X_rect @ R1


def disparity_image(disp: np.ndarray) -> np.ndarray:
    """Disparité en fausses couleurs pour l'affichage (noir = pas de correspondance)."""
    valid = np.isfinite(disp)
    out = np.zeros(disp.shape + (3,), np.uint8)
    if valid.any():
        lo, hi = np.percentile(disp[valid], (2, 98))
        norm = np.clip((disp - lo) / max(hi - lo, 1e-6) * 255, 0, 255)
        out = cv2.applyColorMap(np.nan_to_num(norm).astype(np.uint8), cv2.COLORMAP_TURBO)
        out[~valid] = 0
    return out
