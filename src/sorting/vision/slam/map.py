"""Carte visuelle : points 3D avec descripteurs ORB, keyframes et leurs observations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from sorting.vision.mapping import fit_plane_ransac


@dataclass
class Keyframe:
    """Image clé : pose, points 2D (px, non distordus), descripteurs, association aux points carte."""

    id: int
    T_world_cam: np.ndarray
    pts: np.ndarray  # Nx2
    des: np.ndarray  # Nx32 uint8
    point_ids: np.ndarray  # N, -1 si non associé
    T_prior: np.ndarray | None = None  # pose a priori (FK + hand-eye)

    @property
    def T_cam_world(self) -> np.ndarray:
        R, t = self.T_world_cam[:3, :3], self.T_world_cam[:3, 3]
        out = np.eye(4)
        out[:3, :3] = R.T
        out[:3, 3] = -R.T @ t
        return out


class VisualMap:
    """Nuage de points du bureau, exprimé dans le repère monde."""

    def __init__(self, K: np.ndarray):
        self.K = np.asarray(K, dtype=float)
        self.points = np.empty((0, 3))
        self.descriptors = np.empty((0, 32), np.uint8)
        self.colors = np.empty((0, 3), np.uint8)
        self.keyframes: list[Keyframe] = []

    def __len__(self) -> int:
        return len(self.points)

    @property
    def has_priors(self) -> bool:
        return any(kf.T_prior is not None for kf in self.keyframes)

    def add_points(self, xyz: np.ndarray, des: np.ndarray, colors: np.ndarray) -> np.ndarray:
        """Ajoute des points ; renvoie leurs identifiants."""
        start = len(self.points)
        self.points = np.vstack([self.points, np.asarray(xyz, float).reshape(-1, 3)])
        self.descriptors = np.vstack([self.descriptors, des])
        self.colors = np.vstack([self.colors, colors])
        return np.arange(start, len(self.points))

    def n_observations(self) -> np.ndarray:
        """Nombre de keyframes observant chaque point."""
        counts = np.zeros(len(self.points), int)
        for kf in self.keyframes:
            ids = kf.point_ids[kf.point_ids >= 0]
            np.add.at(counts, ids, 1)
        return counts

    def remove_points(self, remove: np.ndarray) -> None:
        """Supprime les points (masque booléen) et réindexe les keyframes."""
        keep = ~np.asarray(remove, bool)
        new_idx = np.full(len(self.points), -1)
        new_idx[keep] = np.arange(keep.sum())
        self.points, self.descriptors, self.colors = self.points[keep], self.descriptors[keep], self.colors[keep]
        for kf in self.keyframes:
            valid = kf.point_ids >= 0
            kf.point_ids[valid] = new_idx[kf.point_ids[valid]]

    def fit_table_plane(self, threshold: float = 0.005, rng: np.random.Generator | None = None) -> tuple[np.ndarray, float, np.ndarray]:
        """Plan dominant de la carte (la table) par RANSAC : (n, d, inliers)."""
        return fit_plane_ransac(self.points, threshold=threshold, rng=rng)

    # --- persistance ---
    def save(self, path: str | Path) -> None:
        """Sauvegarde .npz (points, descripteurs, couleurs, keyframes)."""
        kfs = self.keyframes
        nan = np.full((4, 4), np.nan)
        np.savez_compressed(
            path,
            K=self.K,
            points=self.points,
            descriptors=self.descriptors,
            colors=self.colors,
            kf_ids=np.array([kf.id for kf in kfs], int),
            kf_poses=np.array([kf.T_world_cam for kf in kfs]).reshape(-1, 4, 4),
            kf_priors=np.array([kf.T_prior if kf.T_prior is not None else nan for kf in kfs]).reshape(-1, 4, 4),
            kf_sizes=np.array([len(kf.pts) for kf in kfs], int),
            kf_pts=np.vstack([kf.pts for kf in kfs]) if kfs else np.empty((0, 2)),
            kf_des=np.vstack([kf.des for kf in kfs]) if kfs else np.empty((0, 32), np.uint8),
            kf_point_ids=np.concatenate([kf.point_ids for kf in kfs]) if kfs else np.empty(0, int),
        )

    @classmethod
    def load(cls, path: str | Path) -> "VisualMap":
        d = np.load(path)
        m = cls(d["K"])
        m.points, m.descriptors, m.colors = d["points"], d["descriptors"], d["colors"]
        offsets = np.concatenate([[0], np.cumsum(d["kf_sizes"])])
        for i, kid in enumerate(d["kf_ids"]):
            a, b = offsets[i], offsets[i + 1]
            prior = d["kf_priors"][i]
            m.keyframes.append(Keyframe(int(kid), d["kf_poses"][i], d["kf_pts"][a:b], d["kf_des"][a:b],
                                        d["kf_point_ids"][a:b].copy(), None if np.isnan(prior).any() else prior))
        return m

    def save_ply(self, path: str | Path) -> None:
        """Exporte le nuage coloré (PLY ASCII, lisible par MeshLab/CloudCompare)."""
        with open(path, "w", encoding="ascii") as f:
            f.write(f"ply\nformat ascii 1.0\nelement vertex {len(self.points)}\n"
                    "property float x\nproperty float y\nproperty float z\n"
                    "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
            for (x, y, z), (b, g, r) in zip(self.points, self.colors):
                f.write(f"{x:.5f} {y:.5f} {z:.5f} {r} {g} {b}\n")

    def topdown(self, px_per_m: float = 1000.0, margin: float = 0.02) -> np.ndarray:
        """Vue de dessus (plan xy) des points et des centres des keyframes, pour visualisation."""
        if len(self.points) == 0:
            return np.zeros((100, 100, 3), np.uint8)
        lo = self.points[:, :2].min(axis=0) - margin
        hi = self.points[:, :2].max(axis=0) + margin
        w, h = ((hi - lo) * px_per_m).astype(int) + 1
        img = np.zeros((h, w, 3), np.uint8)
        uv = ((self.points[:, :2] - lo) * px_per_m).astype(int)
        img[h - 1 - uv[:, 1], uv[:, 0]] = self.colors
        for kf in self.keyframes:
            c = ((kf.T_world_cam[:2, 3] - lo) * px_per_m).astype(int)
            cv2.circle(img, (int(c[0]), int(h - 1 - c[1])), 4, (0, 0, 255), -1)
        return img
