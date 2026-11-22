"""Rectification, disparité dense et nuage de points (étape 3 du pipeline).

Bibliothèque : OpenCV (`remap` avec les cartes de `stereoRectify`, `StereoSGBM`,
`reprojectImageTo3D`). La relation utilisée est celle du cours (paire rectifiée) :

    disparité d = x_gauche - x_droite = f * B / Z      =>      Z = f * B / d

Toutes les coordonnées 3D sont en mètres, dans le repère de la caméra gauche RECTIFIÉE ;
`rect_to_cam` les ramène dans le repère de la caméra gauche d'origine (celui de la main-oeil).
"""

from __future__ import annotations

import cv2
import numpy as np

from sorting.vision.calibration import Calibration


class StereoDepth:
    """Disparité SGBM sur une paire rectifiée, bornée par la plage de profondeur attendue."""

    def __init__(self, calib: Calibration, z_min: float = 0.12, z_max: float = 0.45, scale: float = 0.5,
                 block_size: int = 5):
        self.calib = calib
        self.scale = scale  # calcul à résolution réduite (x4 plus rapide), disparité remise à l'échelle
        fb = calib.f_rect * calib.baseline  # f * B (px * m)
        d_min, d_max = fb / z_max * scale, fb / z_min * scale
        self.min_disp = int(np.floor(d_min))
        num = int(np.ceil((d_max - self.min_disp) / 16.0)) * 16  # multiple de 16 exigé par OpenCV
        self.sgbm = cv2.StereoSGBM_create(
            minDisparity=self.min_disp, numDisparities=max(16, num), blockSize=block_size,
            P1=8 * 3 * block_size ** 2, P2=32 * 3 * block_size ** 2, disp12MaxDiff=1,
            uniquenessRatio=10, speckleWindowSize=100, speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    @property
    def K_rect(self) -> np.ndarray:
        """Intrinsèques de la caméra gauche rectifiée (3x3, depuis P1)."""
        return self.calib.P1[:3, :3]

    def rectify(self, img_l: np.ndarray, img_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return self.calib.rectify(img_l, img_r)

    def disparity(self, rect_l: np.ndarray, rect_r: np.ndarray) -> np.ndarray:
        """Disparité (px, pleine résolution, float32) ; NaN là où SGBM n'a pas de correspondance."""
        size = (int(rect_l.shape[1] * self.scale), int(rect_l.shape[0] * self.scale))
        gl = cv2.cvtColor(cv2.resize(rect_l, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        gr = cv2.cvtColor(cv2.resize(rect_r, size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        d = self.sgbm.compute(gl, gr).astype(np.float32) / 16.0  # SGBM rend 16 x la disparité
        d[d < self.min_disp] = np.nan
        d = cv2.resize(d, (rect_l.shape[1], rect_l.shape[0]), interpolation=cv2.INTER_NEAREST)
        return d / self.scale

    def points(self, disp: np.ndarray) -> np.ndarray:
        """Nuage de points HxWx3 (m, repère gauche rectifié) ; NaN là où la disparité manque."""
        pts = cv2.reprojectImageTo3D(np.nan_to_num(disp, nan=-1.0), self.calib.Q.astype(np.float64))
        pts[~np.isfinite(disp) | (disp <= 0)] = np.nan
        return pts

    def rect_to_cam(self, pts: np.ndarray) -> np.ndarray:
        """Points (..., 3) du repère gauche rectifié vers le repère caméra gauche d'origine."""
        return pts @ self.calib.R1  # X_cam = R1^T X_rect, en lignes : X_rect @ R1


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
