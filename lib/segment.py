"""Segmentation d'instances des vis (étape 6 du pipeline).

- `yolo` (bibliothèque : Ultralytics YOLO-seg) : le modèle entraîné par yolo/train.py.
- `classical` (from scratch) : écart au fond local + seuillage + contours. Utile sans
  modèle, ou pour comparer.

Chaque méthode a la signature fn(img, opts) -> liste de dict(mask (bool HxW), score, label),
masques à la taille de l'image donnée. `opts` = section `vision` de la config.
Ajouter une méthode : écrire la fonction et l'ajouter à SEGMENTERS.
"""

from functools import lru_cache

import cv2
import numpy as np

from lib import files


@lru_cache(maxsize=None)
def _yolo_model(weights: str):
    try:
        from ultralytics import YOLO
    except ImportError as e:  # dépendance optionnelle
        raise ImportError('ultralytics absent : pip install -e ".[yolo]"') from e
    if not files.resolve(weights).exists():
        raise FileNotFoundError(f"Poids YOLO introuvables : {weights} (entraîner avec yolo/train.py)")
    return YOLO(str(files.resolve(weights)))


def yolo(img: np.ndarray, opts: dict) -> list[dict]:
    model = _yolo_model(str(opts["weights"]))
    res = model.predict(img, conf=opts.get("conf", 0.25), imgsz=opts.get("imgsz", 640),
                        device=opts.get("device"), verbose=False)[0]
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
        out.append({"mask": m.astype(bool), "score": float(score), "label": res.names[int(cls)]})
    return out


def classical(img: np.ndarray, opts: dict | None = None) -> list[dict]:
    """Objets qui se détachent du fond local (vis sur table en bois) : |image - fond flouté|."""
    opts = opts or {}
    thresh = opts.get("thresh", 25.0)
    min_area, max_area = opts.get("min_area", 400), opts.get("max_area", 200_000)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    background = cv2.medianBlur(cv2.convertScaleAbs(gray), 61).astype(np.float32)
    m = (np.abs(gray - background) > thresh).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        if min_area <= stats[i, cv2.CC_STAT_AREA] <= max_area:
            mask = cv2.morphologyEx((lab == i).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            out.append({"mask": mask.astype(bool), "score": 1.0, "label": "objet"})
    return out


SEGMENTERS = {"yolo": yolo, "classical": classical}


def get(opts: dict, method: str | None = None):
    """Fonction img -> instances, pour la méthode `method` (défaut : opts["segment"])."""
    method = method or opts.get("segment", "yolo")
    fn = SEGMENTERS[method]
    if method == "yolo":
        _yolo_model(str(opts["weights"]))  # charge le modèle tout de suite : erreur avant de bouger le bras
    return lambda img: fn(img, opts)
