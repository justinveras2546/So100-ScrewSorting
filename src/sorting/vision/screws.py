"""Analyse complète d'une paire stéréo : pièces segmentées, plan de table et mesures.

Enchaîne rectification -> segmentation (YOLO ou classique) -> disparité SGBM -> plan de table
RANSAC -> mesure de chaque pièce. Utilisé par scripts/measure_screws.py et scripts/pick_screw.py.
Tout est exprimé dans le repère gauche rectifié ; `StereoDepth.rect_to_cam` ramène au repère
caméra gauche d'origine (celui de la main-oeil).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from sorting.vision.measure import PartMeasure, classify, measure_part, table_plane
from sorting.vision.segmentation import Instance
from sorting.vision.stereo import StereoDepth


@dataclass
class Part:
    instance: Instance
    measure: PartMeasure | None = None
    kind: str = "inconnu"
    error: str = ""

    @property
    def ok(self) -> bool:
        return self.measure is not None and self.kind != "inconnu"

    @property
    def centroid_px(self) -> np.ndarray:
        v, u = np.nonzero(self.instance.mask)
        return np.array([u.mean(), v.mean()])


@dataclass
class Scene:
    rect_l: np.ndarray
    disparity: np.ndarray
    plane: tuple[np.ndarray, float] | None
    plane_inliers: float | None
    parts: list[Part] = field(default_factory=list)


def touches_border(mask: np.ndarray, margin: int = 25) -> bool:
    """Pièce coupée par le bord de l'image : non mesurable."""
    return bool(mask[:margin].any() or mask[-margin:].any() or mask[:, :margin].any() or mask[:, -margin:].any())


def gripper_mask(shape, box) -> np.ndarray:
    """Zone fixe de la pince dans l'image gauche rectifiée (fractions x0 y0 x1 y1)."""
    h, w = shape[:2]
    m = np.zeros((h, w), bool)
    x0, y0, x1, y1 = box
    m[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
    return m


def analyse_pair(depth: StereoDepth, segment, img_l: np.ndarray, img_r: np.ndarray,
                 gripper_box=(0.6, 0.55, 1.0, 1.0)) -> Scene:
    rl, rr = depth.rectify(img_l, img_r)
    gripper = gripper_mask(rl.shape, gripper_box)
    # une pièce est la pince si la majorité de ses pixels est dans sa zone ; une vis qui y
    # déborde un peu (vue rapprochée, vis au centre de l'image) est gardée
    instances = [i for i in segment(rl) if (i.mask & gripper).sum() < 0.3 * i.mask.sum()]
    disp = depth.disparity(rl, rr)
    pts = depth.points(disp)
    busy = gripper.copy()
    for inst in instances:
        busy |= cv2.dilate(inst.mask.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    try:
        n, d, frac = table_plane(pts, exclude=busy)
        plane = (n, d)
    except ValueError:
        plane, frac = None, None
    scene = Scene(rl, disp, plane, frac)
    for inst in instances:
        part = Part(inst)
        if touches_border(inst.mask):
            part.error = "coupée par le bord"
        else:
            try:
                part.measure = measure_part(inst.mask, pts, depth.K_rect, plane=plane)
                part.kind = classify(part.measure.length, part.measure.shank_width, part.measure.head_width)
            except ValueError as e:
                part.error = str(e)
        scene.parts.append(part)
    return scene


def head_end(m: PartMeasure, frac: float = 0.25) -> float:
    """Abscisse (m, le long de `m.axis` depuis `m.center`) du bout côté tête : le côté dont le
    profil de largeur est le plus large sur `frac` de la longueur."""
    s, w = m.extra["profile"]
    k = max(1, int(len(s) * frac))
    return float(s[0] if w[:k].mean() >= w[-k:].mean() else s[-1])


def grasp_point(m: PartMeasure, from_head: float = 0.35) -> np.ndarray:
    """Point de saisie sur l'axe, à `from_head` x longueur depuis la tête (repère rectifié,
    à hauteur de l'axe de la vis)."""
    s_head = head_end(m)
    s, _ = m.extra["profile"]
    s_tip = float(s[-1] if s_head == s[0] else s[0])
    return m.center + m.axis * (s_head + from_head * (s_tip - s_head))
