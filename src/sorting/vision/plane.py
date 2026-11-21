"""Plan de table par RANSAC (étape 4 du pipeline). From scratch (numpy).

Plan : n . X + d = 0, n unitaire, orienté vers la caméra (n . (0, 0, -1) > 0), si bien que
d > 0 vaut la distance caméra -> plan et que n . X + d > 0 du côté de la caméra.
"""

from __future__ import annotations

import numpy as np


def fit_plane_lsq(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Plan des moindres carrés (ACP) sur des points Nx3."""
    c = pts.mean(axis=0)
    n = np.linalg.svd(pts - c, full_matrices=False)[2][-1]  # direction de plus faible variance
    if n[2] > 0:  # vers la caméra (z caméra < 0 depuis le plan)
        n = -n
    return n, float(-n @ c)


def fit_plane_ransac(pts: np.ndarray, thresh: float = 0.002, iters: int = 300, seed: int = 0
                     ) -> tuple[np.ndarray, float, np.ndarray]:
    """RANSAC : plans par 3 points tirés au hasard, garde celui qui a le plus d'inliers
    (|distance| < thresh, en m), puis réajuste aux moindres carrés sur ces inliers.

    Renvoie (n, d, masque des inliers).
    """
    pts = np.asarray(pts, dtype=float)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 3:
        raise ValueError("moins de 3 points valides pour estimer un plan")
    rng = np.random.default_rng(seed)
    best = np.zeros(len(pts), bool)
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:  # points alignés
            continue
        n /= norm
        inl = np.abs(pts @ n - n @ a) < thresh
        if inl.sum() > best.sum():
            best = inl
    n, d = fit_plane_lsq(pts[best])
    return n, d, np.abs(pts @ n + d) < thresh


def intersect_rays(pixels: np.ndarray, K: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    """Points 3D (Nx3) où les rayons des pixels (Nx2, caméra d'intrinsèques K) coupent le plan."""
    uv1 = np.column_stack([pixels, np.ones(len(pixels))])
    rays = uv1 @ np.linalg.inv(K).T  # directions (x/z, y/z, 1)
    t = -d / (rays @ n)
    return rays * t[:, None]
