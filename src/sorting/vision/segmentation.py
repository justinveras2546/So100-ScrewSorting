"""Segmentation d'instances des vis (étape 6 du pipeline).

- `YoloSegmenter` (bibliothèque : Ultralytics YOLO-seg) : le modèle entraîné par
  `src/screw_detection/train_screws.py` (runs/screw_segmentation/weights/best.pt).
- `classical_masks` (from scratch, version brouillon) : écart au fond local + seuillage +
  contours. Utile sans modèle, ou pour comparer.

Chaque fonction renvoie une liste de `Instance` dont le masque a la taille de l'image donnée.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Instance:
    mask: np.ndarray   # bool, HxW
    score: float
    label: str


class YoloSegmenter:
    def __init__(self, weights: str | Path, conf: float = 0.25, imgsz: int = 640, device: str | int | None = None):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # extra optionnel du projet
            raise ImportError('ultralytics absent : pip install -e ".[yolo]"') from e
        if not Path(weights).exists():
            raise FileNotFoundError(f"Poids YOLO introuvables : {weights} (entraîner avec src/screw_detection/train_screws.py)")
        self.model = YOLO(str(weights))
        self.conf, self.imgsz, self.device = conf, imgsz, device

    def __call__(self, img: np.ndarray) -> list[Instance]:
        res = self.model.predict(img, conf=self.conf, imgsz=self.imgsz, device=self.device, verbose=False)[0]
        if res.masks is None:
            return []
        out = []
        h, w = img.shape[:2]
        # masks.xy = contours en coordonnées de l'image d'origine (pas de redimensionnement à gérer)
        for poly, score, cls in zip(res.masks.xy, res.boxes.conf.tolist(), res.boxes.cls.tolist()):
            if len(poly) < 3:
                continue
            m = np.zeros((h, w), np.uint8)
            cv2.fillPoly(m, [np.round(poly).astype(np.int32)], 1)
            out.append(Instance(m.astype(bool), float(score), res.names[int(cls)]))
        return out


def classical_masks(img: np.ndarray, thresh: float = 25.0, min_area: int = 400, max_area: int = 200_000,
                    exclude: np.ndarray | None = None) -> list[Instance]:
    """Objets qui se détachent du fond local (vis sur table en bois) : |image - fond flouté|."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    background = cv2.medianBlur(cv2.convertScaleAbs(gray), 61).astype(np.float32)
    diff = np.abs(gray - background)
    m = (diff > thresh).astype(np.uint8)
    if exclude is not None:
        m[exclude] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if min_area <= area <= max_area:
            mask = lab == i
            out.append(Instance(cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE,
                                                 np.ones((7, 7), np.uint8)).astype(bool), 1.0, "objet"))
    return out
