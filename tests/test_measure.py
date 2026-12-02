"""Tests synthétiques du plan de table et de la mesure métrique (sans images)."""

import cv2
import numpy as np

from lib.measure import classify, fit_plane_ransac, intersect_rays, measure_part, table_plane

K = np.array([[1145.0, 0, 960], [0, 1145.0, 540], [0, 0, 1]])
H, W = 1080, 1920


def _scene(Z=0.25, tilt_deg=8.0, noise=0.0005, outliers=0.1, seed=0):
    """Nuage HxWx3 d'une table inclinée de tilt_deg autour de x, à Z m au centre."""
    rng = np.random.default_rng(seed)
    a = np.radians(tilt_deg)
    n = np.array([0.0, np.sin(a), -np.cos(a)])  # normale vers la caméra
    d = Z * np.cos(a)
    v, u = np.mgrid[0:H, 0:W]
    P = intersect_rays(np.column_stack([u.ravel(), v.ravel()]).astype(float), K, n, d).reshape(H, W, 3)
    P += rng.normal(0, noise, P.shape)
    bad = rng.random((H, W)) < outliers
    P[bad] += rng.normal(0, 0.03, (bad.sum(), 3))
    return P, n, d


def test_ransac_plane_with_outliers():
    P, n, d = _scene()
    n_est, d_est, inl = fit_plane_ransac(P[::9, ::9].reshape(-1, 3), thresh=0.002)
    assert np.degrees(np.arccos(abs(n_est @ n))) < 0.5
    assert abs(d_est - d) < 0.001
    assert 0.8 < inl.mean() < 0.95


def test_measure_rectangle_on_plane():
    """Pièce de 40 x 6 mm posée à plat (silhouette au niveau de la table : refine=0)."""
    P, n, d = _scene(noise=0.0003, outliers=0.0)
    n_t, d_t, _ = table_plane(P)
    # masque = projection d'un rectangle 40 x 6 mm centré sur le point du plan vu au centre de l'image
    c = intersect_rays(np.array([[W / 2, H / 2]]), K, n, d)[0]
    ax = np.cross(n, [0.0, 1.0, 0.0]); ax /= np.linalg.norm(ax)
    pe = np.cross(n, ax)
    s, t = np.meshgrid(np.linspace(-0.02, 0.02, 400), np.linspace(-0.003, 0.003, 60))
    corners = c + s.ravel()[:, None] * ax + t.ravel()[:, None] * pe
    px = corners @ K.T
    px = np.round(px[:, :2] / px[:, 2:]).astype(int)
    mask = np.zeros((H, W), bool)
    mask[px[:, 1], px[:, 0]] = True
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool)
    m = measure_part(mask, P, K, plane=(n_t, d_t), refine=0)
    assert abs(m["length"] - 0.040) < 0.0008
    assert abs(m["shank"] - 0.006) < 0.0006
    assert abs(m["depth_plane"] - c[2]) < 0.002
    assert classify(m["length"], m["shank"], m["head"]) == "vis"


def test_classify():
    assert classify(0.030, 0.004, 0.007) == "vis"
    assert classify(0.005, 0.008, 0.010) == "ecrou"
    assert classify(0.200, 0.004, 0.005) == "inconnu"
    # vis courte (16 mm, tige 7, tête 9,5 : mesures réelles du 02/12) : reconnue par sa tête
    assert classify(0.016, 0.007, 0.0095) == "vis"
    assert classify(0.0115, 0.010, 0.0105) == "ecrou"  # écrou M6 à plat
