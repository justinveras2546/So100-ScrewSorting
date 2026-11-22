"""Mesure métrique d'une pièce segmentée : profondeur, longueur, largeur (étapes 4, 8 et 9).

From scratch (numpy + OpenCV pour la morphologie). Principe :
1. le plan de la table est estimé par RANSAC sur la disparité d'un ANNEAU autour du masque
   (le bois est texturé et donne une disparité fiable ; la vis, brillante et fine, beaucoup moins) ;
2. les pixels du masque sont relevés sur ce plan (intersection rayon / plan), décalé vers la
   caméra de la hauteur de la silhouette : une vis couchée montre son contour à hauteur du rayon ;
3. ACP des points 3D obtenus : axe de la vis, longueur = étendue le long de l'axe, profil de
   largeur perpendiculaire -> diamètre de tige (médiane) et largeur de tête (maximum robuste).

La profondeur est donnée deux fois : directement par la stéréo sur les pixels de la vis (quand
la disparité y existe) et par le plan de table au centre de la pièce.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from sorting.vision.plane import fit_plane_ransac, intersect_rays


@dataclass
class PartMeasure:
    """Mesures d'une pièce (longueurs en m, repère gauche rectifié sauf mention)."""

    length: float                 # étendue le long de l'axe principal
    shank_width: float            # largeur médiane du profil (diamètre de tige)
    head_width: float             # largeur maximale robuste du profil (tête)
    depth_plane: float            # Z du centre de la pièce, par le plan de table
    depth_stereo: float | None    # Z médian des pixels de la vis, par la disparité (None si absente)
    center: np.ndarray            # centre 3D (repère gauche rectifié)
    axis: np.ndarray              # axe principal unitaire (repère gauche rectifié)
    axis_px: tuple[np.ndarray, np.ndarray]  # extrémités de l'axe dans l'image (px)
    plane: tuple[np.ndarray, float]          # plan de table (n, d)
    plane_inliers: float          # proportion d'inliers RANSAC dans l'anneau
    stereo_coverage: float        # proportion des pixels de la vis avec une disparité
    extra: dict = field(default_factory=dict)


def classify(length: float, shank: float, head: float) -> str:
    """Type plausible d'après la géométrie (m) : vis allongée, écrou compact, sinon inconnu."""
    if not (0.0012 <= shank <= 0.015):
        return "inconnu"
    if length / shank >= 2.5 and 0.003 <= length <= 0.08:
        return "vis"
    if length / max(head, 1e-6) < 1.6 and 0.003 <= head <= 0.015:
        return "ecrou"
    return "inconnu"


def width_profile(pts2: np.ndarray, n_bins: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """Profil de largeur (centres des tranches, largeurs) d'un nuage 2D (axe, perpendiculaire)."""
    s, t = pts2[:, 0], pts2[:, 1]
    lo, hi = np.percentile(s, (0.5, 99.5))
    edges = np.linspace(lo, hi, n_bins + 1)
    centres, widths = [], []
    for a, b in zip(edges[:-1], edges[1:]):
        tb = t[(s >= a) & (s < b)]
        if len(tb) >= 3:
            centres.append((a + b) / 2)
            widths.append(np.percentile(tb, 98) - np.percentile(tb, 2))
    return np.array(centres), np.array(widths)


def _profile(pts2: np.ndarray, n_bins: int = 40) -> tuple[float, float, float]:
    """Longueur et largeurs d'un nuage 2D (déjà dans le repère axe / perpendiculaire)."""
    s, t = pts2[:, 0], pts2[:, 1]
    lo, hi = np.percentile(s, (0.5, 99.5))
    edges = np.linspace(lo, hi, n_bins + 1)
    widths = []
    for a, b in zip(edges[:-1], edges[1:]):
        tb = t[(s >= a) & (s < b)]
        if len(tb) >= 3:
            widths.append(np.percentile(tb, 98) - np.percentile(tb, 2))
    widths = np.array(widths) if widths else np.array([0.0])
    return float(hi - lo), float(np.median(widths)), float(np.percentile(widths, 95))


def table_plane(points: np.ndarray, exclude: np.ndarray | None = None, thresh: float = 0.002,
                step: int = 7) -> tuple[np.ndarray, float, float]:
    """Plan de la table sur toute l'image (RANSAC), hors pixels `exclude` (pièces, pince).

    Renvoie (n, d, proportion d'inliers). Un seul plan pour toute la scène est bien plus robuste
    qu'un anneau local quand la disparité du bois est clairsemée.
    """
    sel = np.isfinite(points).all(axis=2)
    if exclude is not None:
        sel &= ~exclude
    pts = points[::step, ::step][sel[::step, ::step]]
    if len(pts) < 200:
        raise ValueError(f"disparité insuffisante pour estimer la table ({len(pts)} points)")
    n, d, inl = fit_plane_ransac(pts, thresh=thresh, iters=500)
    return n, d, float(inl.mean())


def measure_part(mask: np.ndarray, points: np.ndarray, K: np.ndarray, plane: tuple[np.ndarray, float] | None = None,
                 ring_px: tuple[int, int] = (8, 40), plane_thresh: float = 0.0015, refine: int = 2) -> PartMeasure:
    """Mesure la pièce du masque binaire (image gauche rectifiée), avec le nuage `points`
    (HxWx3, `StereoDepth.points`) et les intrinsèques rectifiés K.

    `plane` : plan de table (n, d) déjà estimé (`table_plane`) ; sinon il est estimé localement
    sur un anneau autour du masque.
    """
    mask = mask.astype(bool)
    if plane is not None:
        (n, d), inl = plane, np.ones(1)
    else:
        m8 = mask.astype(np.uint8)
        inner = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px[0] + 1,) * 2))
        outer = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px[1] + 1,) * 2))
        ring = (outer > 0) & (inner == 0)
        ring_pts = points[ring]
        ring_pts = ring_pts[np.isfinite(ring_pts).all(axis=1)]
        if len(ring_pts) < 50:
            raise ValueError(f"disparité insuffisante autour de la pièce ({len(ring_pts)} points)")
        n, d, inl = fit_plane_ransac(ring_pts, thresh=plane_thresh)

    v, u = np.nonzero(mask)
    pix = np.column_stack([u, v]).astype(float)
    h = 0.0  # hauteur de la silhouette au-dessus de la table, raffinée avec la largeur mesurée
    for _ in range(refine + 1):
        P = intersect_rays(pix, K, n, d - h)
        c = P.mean(axis=0)
        # axe principal dans le plan (le plan est quasi parallèle à la vis couchée)
        Q = P - c
        Q -= np.outer(Q @ n, n)
        axis = np.linalg.svd(Q, full_matrices=False)[2][0]
        perp = np.cross(n, axis)
        length, shank, head = _profile(np.column_stack([Q @ axis, Q @ perp]))
        h = shank / 2  # le contour d'un cylindre couché est à hauteur de son rayon

    s = Q @ axis
    ends = c + np.outer(np.percentile(s, (0.5, 99.5)), axis)
    ends_px = (ends @ K.T)
    ends_px = ends_px[:, :2] / ends_px[:, 2:]

    on_part = points[mask]
    valid = np.isfinite(on_part).all(axis=1)
    depth_stereo = float(np.median(on_part[valid, 2])) if valid.sum() >= 20 else None
    return PartMeasure(length=length, shank_width=shank, head_width=head, depth_plane=float(c[2]),
                       depth_stereo=depth_stereo, center=c, axis=axis, axis_px=(ends_px[0], ends_px[1]),
                       plane=(n, d), plane_inliers=float(inl.mean()), stereo_coverage=float(valid.mean()),
                       extra={"silhouette_height": h, "profile": width_profile(np.column_stack([s, Q @ perp])),
                              "perp": perp})
