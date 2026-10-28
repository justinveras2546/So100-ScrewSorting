"""Géométrie multi-vues : appariement ORB, pose relative, triangulation, plan de table."""

from __future__ import annotations

import cv2
import numpy as np

from sorting.geometry.transforms import invert_T, make_T


def _gray(img: np.ndarray) -> np.ndarray:
    return img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def match_orb(img1: np.ndarray, img2: np.ndarray, n_features: int = 2000, ratio: float = 0.75) -> tuple[np.ndarray, np.ndarray]:
    """Apparie deux images par ORB + ratio test. Renvoie pts1, pts2 (Nx2, float)."""
    orb = cv2.ORB_create(n_features)
    k1, d1 = orb.detectAndCompute(_gray(img1), None)
    k2, d2 = orb.detectAndCompute(_gray(img2), None)
    if d1 is None or d2 is None:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    good = [m for m, n in (p for p in matcher.knnMatch(d1, d2, k=2) if len(p) == 2) if m.distance < ratio * n.distance]
    pts1 = np.float64([k1[m.queryIdx].pt for m in good]).reshape(-1, 2)
    pts2 = np.float64([k2[m.trainIdx].pt for m in good]).reshape(-1, 2)
    return pts1, pts2


def relative_pose(pts1: np.ndarray, pts2: np.ndarray, K: np.ndarray, thresh_px: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Pose relative par findEssentialMat (RANSAC) + recoverPose.

    Renvoie (T_cam2_cam1, inlier_mask). La translation est de norme 1 (échelle inconnue).
    """
    E, mask = cv2.findEssentialMat(pts1, pts2, K, method=cv2.RANSAC, prob=0.999, threshold=thresh_px)
    if E is None:
        raise ValueError("Matrice essentielle introuvable")
    E = E[:3]  # findEssentialMat peut renvoyer plusieurs solutions empilées
    _, R, t, mask = cv2.recoverPose(E, pts1, pts2, K, mask=mask)
    return make_T(R, t.ravel()), mask.ravel().astype(bool)


def projection_matrix(K: np.ndarray, T_cam_world: np.ndarray) -> np.ndarray:
    """P = K [R|t] pour une caméra de pose T_cam_world."""
    return K @ T_cam_world[:3, :]


def triangulate(P1: np.ndarray, P2: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Triangule des correspondances (Nx2 px) en points 3D Nx3 (repère de P1/P2)."""
    X = cv2.triangulatePoints(P1, P2, np.asarray(pts1, float).T, np.asarray(pts2, float).T)
    return (X[:3] / X[3]).T


def triangulate_from_poses(K: np.ndarray, T_base_cam1: np.ndarray, T_base_cam2: np.ndarray, pts1: np.ndarray, pts2: np.ndarray) -> np.ndarray:
    """Triangule dans le repère base à partir des poses caméra connues (FK + hand-eye)."""
    P1 = projection_matrix(K, invert_T(T_base_cam1))
    P2 = projection_matrix(K, invert_T(T_base_cam2))
    return triangulate(P1, P2, pts1, pts2)


def fit_plane_ransac(
    points: np.ndarray,
    threshold: float = 0.005,
    iterations: int = 500,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Plan n·x + d = 0 par RANSAC puis raffinement SVD sur les inliers.

    Renvoie (n unitaire, d, inlier_mask). La normale est orientée vers +z.
    """
    pts = np.asarray(points, dtype=float)
    if len(pts) < 3:
        raise ValueError("Au moins 3 points requis")
    rng = rng or np.random.default_rng()
    best = np.zeros(len(pts), bool)
    for _ in range(iterations):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        inliers = np.abs(pts @ n - n @ a) < threshold
        if inliers.sum() > best.sum():
            best = inliers
    if best.sum() < 3:
        raise ValueError("Aucun plan trouvé")
    centroid = pts[best].mean(axis=0)
    _, _, Vt = np.linalg.svd(pts[best] - centroid)
    n = Vt[-1]
    if n[2] < 0:
        n = -n
    d = -float(n @ centroid)
    inliers = np.abs(pts @ n + d) < threshold
    return n, d, inliers


def pixel_ray(K: np.ndarray, dist: np.ndarray | None, uv, T_base_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rayon (origine, direction unitaire) dans le repère base passant par le pixel uv."""
    pt = np.asarray(uv, dtype=np.float64).reshape(1, 1, 2)
    xy = cv2.undistortPoints(pt, K, dist if dist is not None else np.zeros(5)).ravel()
    d_cam = np.array([xy[0], xy[1], 1.0])
    d_base = T_base_cam[:3, :3] @ d_cam
    return T_base_cam[:3, 3].copy(), d_base / np.linalg.norm(d_base)


def ray_plane_intersection(origin, direction, n, d: float) -> np.ndarray | None:
    """Intersection du rayon origin + s*direction (s>0) avec n·x + d = 0 ; None sinon."""
    origin = np.asarray(origin, float)
    direction = np.asarray(direction, float)
    denom = float(np.dot(n, direction))
    if abs(denom) < 1e-9:
        return None
    s = -(float(np.dot(n, origin)) + d) / denom
    if s <= 0:
        return None
    return origin + s * direction
