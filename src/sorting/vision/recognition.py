"""Reconnaissance d'objets par SIFT + FLANN + ratio test de Lowe + homographie."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

_IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp"}


@dataclass
class Match2D:
    """Objet reconnu dans l'image."""

    cls: str
    center_px: tuple[float, float]
    yaw_deg: float  # orientation de l'axe x de la référence dans l'image
    n_inliers: int
    corners_px: np.ndarray  # 4x2, contour de la référence projetée


@dataclass
class _Reference:
    cls: str
    keypoints: list
    descriptors: np.ndarray
    size: tuple[int, int]  # (w, h)


class ReferenceDB:
    """Base de références SIFT : data/references/<classe>/*.png."""

    def __init__(self, ratio: float = 0.75, min_inliers: int = 12, ransac_px: float = 5.0):
        self.ratio = ratio
        self.min_inliers = min_inliers
        self.ransac_px = ransac_px
        self.sift = cv2.SIFT_create()
        self.refs: list[_Reference] = []
        self.matcher = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 5}, {"checks": 50})

    @classmethod
    def from_dir(cls, root: str | Path, **kwargs) -> "ReferenceDB":
        """Charge toutes les images de root/<classe>/."""
        db = cls(**kwargs)
        for cls_dir in sorted(p for p in Path(root).iterdir() if p.is_dir()):
            for img_path in sorted(cls_dir.iterdir()):
                if img_path.suffix.lower() in _IMG_EXT:
                    img = cv2.imread(str(img_path))
                    if img is not None:
                        db.add(cls_dir.name, img)
        log.info("ReferenceDB : %d références, classes %s", len(db.refs), db.classes)
        return db

    @property
    def classes(self) -> list[str]:
        return sorted({r.cls for r in self.refs})

    def add(self, cls: str, img: np.ndarray) -> int:
        """Ajoute une image de référence ; renvoie le nombre de points SIFT."""
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, None)
        if des is None or len(kp) < self.min_inliers:
            log.warning("Référence %s ignorée : %d points", cls, 0 if des is None else len(kp))
            return 0
        self.refs.append(_Reference(cls, kp, des, (gray.shape[1], gray.shape[0])))
        return len(kp)

    def detect(self, img: np.ndarray) -> list[Match2D]:
        """Détecte les classes présentes ; au plus une instance par classe (la meilleure)."""
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kp, des = self.sift.detectAndCompute(gray, None)
        if des is None or len(kp) < 2:
            return []
        best: dict[str, Match2D] = {}
        for ref in self.refs:
            m = self._match_ref(ref, kp, des)
            if m is not None and (m.cls not in best or m.n_inliers > best[m.cls].n_inliers):
                best[m.cls] = m
        # TODO: plusieurs instances d'une même classe (masquer les inliers et relancer)
        return sorted(best.values(), key=lambda m: -m.n_inliers)

    def _match_ref(self, ref: _Reference, kp, des) -> Match2D | None:
        pairs = self.matcher.knnMatch(ref.descriptors, des, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < self.ratio * p[1].distance]
        if len(good) < self.min_inliers:
            return None
        src = np.float32([ref.keypoints[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kp[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, self.ransac_px)
        if H is None:
            return None
        n_in = int(mask.sum())
        if n_in < self.min_inliers:
            return None
        w, h = ref.size
        corners = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H).reshape(4, 2)
        if not cv2.isContourConvex(corners.astype(np.float32)):
            return None  # homographie dégénérée
        c, x = cv2.perspectiveTransform(np.float32([[w / 2, h / 2], [w, h / 2]]).reshape(-1, 1, 2), H).reshape(2, 2)
        yaw = float(np.degrees(np.arctan2(x[1] - c[1], x[0] - c[0])))
        return Match2D(ref.cls, (float(c[0]), float(c[1])), yaw, n_in, corners)
