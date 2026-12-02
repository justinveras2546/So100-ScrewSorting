"""Objets appris par photos (« teach and sort ») : reconnaissance DINOv2 et position stéréo.

Aucun accès au matériel ici (ni bras, ni caméras) : 7_sort_objects.py s'en charge, et la prise
elle-même est dans lib/pick.py. Réglages par défaut : section `objects` de config.yaml.

- Masque d'un objet : différence avec une photo de la scène vide prise de la MÊME pose
  (`foreground`), aucune hypothèse sur la forme (pas de vis).
- Reconnaissance : vecteur DINOv2 (jeton CLS normalisé) du recadrage masqué, comparé par
  similarité cosinus aux photos de référence de chaque objet (`identify`). Un objet n'est
  nommé que si son meilleur score atteint THRESHOLD et dépasse le deuxième objet de MARGIN.
- Position : médiane robuste des points stéréo visibles sur le masque (`localize`), dans le
  repère caméra gauche et, si T_base_cam est donné, dans le repère base.

La bibliothèque est un dict (path, encoder, data) ; data est le JSON enregistré :
{"version": 1, "encoder": "dinov2:<modèle>", "objects": {nom: {bin, references, ...}}, "bins": {}}.
L'encodeur est un dict (identity, describe(frame, mask) -> {"embedding": [...]}, ...).
"""

import json
import re
from pathlib import Path

import cv2
import numpy as np

from lib import calib, stereo


def image(path) -> np.ndarray:
    result = cv2.imread(str(path))
    if result is None:
        raise ValueError(f"Image illisible : {path}")
    return result


def foreground(frame: np.ndarray, background: np.ndarray, threshold: float = 30, min_area: int = 400) -> list:
    """Masques des objets : différence avec la scène vide (même pose, mêmes réglages caméra)."""
    if frame.shape != background.shape:
        raise ValueError("La scène vide et la scène doivent avoir les mêmes dimensions")
    diff = np.max(cv2.absdiff(frame, background), axis=2)
    binary = (cv2.GaussianBlur(diff, (5, 5), 0) > threshold).astype(np.uint8)
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary)
    return [labels == k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= min_area]


def crop(frame: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Recadrage carré de l'objet, fond remplacé par du gris (127), et son masque."""
    mask = np.asarray(mask, bool)
    if mask.shape != frame.shape[:2] or mask.sum() < 20:
        raise ValueError("Le masque doit avoir la taille de l'image et au moins 20 pixels")
    y, x = np.nonzero(mask)
    cut = frame[y.min():y.max() + 1, x.min():x.max() + 1].copy()
    cm = mask[y.min():y.max() + 1, x.min():x.max() + 1]
    cut[~cm] = 127
    # carré : l'encodeur garde les proportions de l'objet
    size = max(cut.shape[:2]) + 16
    canvas = np.full((size, size, 3), 127, np.uint8)
    canvas_mask = np.zeros((size, size), np.uint8)
    yy, xx = (size - cut.shape[0]) // 2, (size - cut.shape[1]) // 2
    canvas[yy:yy + cut.shape[0], xx:xx + cut.shape[1]] = cut
    canvas_mask[yy:yy + cut.shape[0], xx:xx + cut.shape[1]] = cm
    return canvas, canvas_mask


# Règle d'acceptation calibrée sur les photos de téléphone (2026-12-02, tools/phone_recognition.py) :
# objets connus 0,69-0,90 avec un écart >= 0,59, inconnus simulés <= 0,18 / écart <= 0,17.
# Valeurs par défaut des fonctions ; les scripts lisent objects.threshold / objects.margin (config.yaml).
THRESHOLD = .45
MARGIN = .35


# ======================================================================
# Encodeur DINOv2
# ======================================================================
def load_encoder(model: str = "facebook/dinov2-small") -> dict:
    """DINOv2 pré-entraîné (jeton CLS normalisé), lu dans le cache local SEULEMENT.

    Téléchargement une fois pour toutes : tools/download_object_encoder.py. Dépendances
    optionnelles : pip install -e ".[recognition]".
    """
    import torch
    from transformers import AutoImageProcessor, AutoModel

    processor = AutoImageProcessor.from_pretrained(model, local_files_only=True)
    net = AutoModel.from_pretrained(model, local_files_only=True).eval()

    def describe(frame, mask):
        from PIL import Image
        cut, _ = crop(frame, mask)
        inputs = processor(images=Image.fromarray(cv2.cvtColor(cut, cv2.COLOR_BGR2RGB)), return_tensors="pt")
        with torch.inference_mode():
            vec = net(**inputs).last_hidden_state[:, 0].cpu().numpy()[0]
        return {"embedding": (vec / max(np.linalg.norm(vec), 1e-12)).tolist()}

    return {"identity": f"dinov2:{model}", "model_id": model, "model": net, "describe": describe}


def similarity(a: dict, b: dict) -> float:
    """Similarité cosinus de deux vecteurs normalisés, dans [-1, 1]."""
    return float(np.clip(np.dot(a["embedding"], b["embedding"]), -1, 1))


# ======================================================================
# Bibliothèque d'objets
# ======================================================================
def load_library(path, encoder: dict | None = None) -> dict:
    """Bibliothèque JSON (créée vide si le fichier n'existe pas)."""
    path = Path(path)
    encoder = encoder or load_encoder()
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {
        "version": 1, "encoder": encoder["identity"], "objects": {}, "bins": {}}
    if data.get("version") != 1 or data["encoder"] != encoder["identity"]:
        raise ValueError("Version ou encodeur de la bibliothèque différent : créer une autre bibliothèque")
    return {"path": path, "encoder": encoder, "data": data}


def save_library(lib: dict) -> None:
    """Écriture dans un fichier temporaire puis remplacement : jamais de JSON à moitié écrit."""
    path = lib["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(lib["data"], indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def teach(lib: dict, name: str, bin_name: str, frame, mask, grasp_height_mm=None, open_value=30) -> None:
    """Ajoute une photo de référence à l'objet `name` (créé s'il n'existe pas), rangé dans `bin_name`."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or not bin_name.strip():
        raise ValueError("Nom d'objet : lettres, chiffres, _ ou - ; donner un nom de bac")
    if grasp_height_mm is not None and (not np.isfinite(grasp_height_mm) or not 1 <= grasp_height_mm <= 100):
        raise ValueError("Hauteur de saisie : 1 à 100 mm au-dessus de la table")
    if not np.isfinite(open_value) or not 0 < open_value <= 100:
        raise ValueError("Ouverture de pince dans ]0, 100]")
    obj = lib["data"]["objects"].setdefault(name, {"bin": bin_name, "references": [],
                                                   "grasp_height_mm": grasp_height_mm, "open_value": open_value})
    if obj["bin"] != bin_name:
        raise ValueError("Objet déjà rangé dans un autre bac")
    if grasp_height_mm is not None:
        obj["grasp_height_mm"] = grasp_height_mm
    obj["open_value"] = open_value
    obj["references"].append(lib["encoder"]["describe"](frame, mask))
    save_library(lib)


def identify(lib: dict, frame, mask, threshold: float = THRESHOLD, margin: float = MARGIN) -> dict:
    """Objet le plus proche (meilleure référence de chaque objet) ; name = None si le score est
    trop bas ou trop proche du deuxième objet."""
    if not 0 <= threshold <= 1 or not 0 <= margin <= 1:
        raise ValueError("Seuil et écart dans [0, 1]")
    desc = lib["encoder"]["describe"](frame, mask)
    objects = lib["data"]["objects"]
    ranks = sorted(((max(similarity(desc, ref) for ref in obj["references"]), name)
                    for name, obj in objects.items() if obj["references"]), reverse=True)
    if not ranks:
        return {"name": None, "bin": None, "reason": "empty_library", "score": 0.0}
    score, name = ranks[0]
    gap = score - ranks[1][0] if len(ranks) > 1 else None
    accepted = score >= threshold and (gap is None or gap >= margin)
    return {"name": name if accepted else None, "bin": objects[name]["bin"] if accepted else None,
            "candidate": name, "score": score, "margin": gap,
            "reason": "accepted" if accepted else "low_score_or_ambiguous"}


# ======================================================================
# Position
# ======================================================================
def validate_transform(T) -> np.ndarray:
    """Matrice homogène 4x4 finie, rotation propre ; sinon ValueError."""
    T = np.asarray(T, float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        raise ValueError("Transformation homogène 4x4 finie attendue")
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(R), 1, atol=1e-5):
        raise ValueError("La rotation de la transformation n'est pas orthonormée directe")
    return T


def localize(mask, points, rect_to_cam, T_base_cam=None, offset=None, min_coverage: float = .3) -> dict:
    """Position de la surface VISIBLE de l'objet (pas son centre de masse, ni une saisie validée).

    points : nuage HxWx3 du repère gauche rectifié ; rect_to_cam : passage au repère caméra gauche.
    Axe principal (ACP des points dans le plan xy de la base, ambigu à 180°) si T_base_cam est donné.
    """
    mask = np.asarray(mask, bool)
    if mask[:3].any() or mask[-3:].any() or mask[:, :3].any() or mask[:, -3:].any():
        raise ValueError("Objet coupé par le bord de l'image")
    inner = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    valid = inner & np.isfinite(points).all(axis=2) & (points[:, :, 2] > .02) & (points[:, :, 2] < 2)
    coverage = float(valid.sum() / max(inner.sum(), 1))
    if valid.sum() < 30 or coverage < min_coverage:
        raise ValueError("Pas assez de disparité sur l'objet")
    xyz = points[valid]
    z = xyz[:, 2]
    median, mad = np.median(z), np.median(abs(z - np.median(z)))
    xyz = xyz[abs(z - median) <= max(.003, 3 * 1.4826 * mad)]
    if len(xyz) < 30:
        raise ValueError("Pas assez de points de profondeur cohérents")
    camera = rect_to_cam(xyz)
    result = {"camera_xyz_m": np.median(camera, axis=0).tolist(), "stereo_coverage": coverage,
              "depth_mad_m": float(mad), "inlier_count": len(xyz), "base_xyz_m": None, "axis_base": None}
    if T_base_cam is not None:
        T = validate_transform(T_base_cam)
        off = np.zeros(3) if offset is None else np.asarray(offset, float)
        if off.shape != (3,) or not np.isfinite(off).all():
            raise ValueError("La correction doit être un vecteur fini de 3 valeurs (m)")
        base = camera @ T[:3, :3].T + T[:3, 3] + off
        center = np.median(base, axis=0)
        _, _, axes = np.linalg.svd(base[:, :2] - center[:2], full_matrices=False)
        result.update(base_xyz_m=center.tolist(), axis_base=[*axes[0].tolist(), 0.0])
    return result


def grasp_target(lib: dict, result: dict, table_z: float, z_min: float) -> tuple[np.ndarray, np.ndarray, float]:
    """(point visible xyz, axe principal, hauteur de saisie z) dans le repère base, pour un objet
    reconnu ET situé (ligne de analyse_objects) ; la hauteur est la hauteur apprise
    (teach --grasp-height-mm) au-dessus de la table table_z. ValueError si l'objet n'est pas
    saisissable : non reconnu, non situé, sans hauteur apprise, incohérent avec la table, ou
    saisie sous z_min (workspace) ou au-dessus de la surface vue."""
    if not result.get("name") or not result.get("localization"):
        raise ValueError("Reconnaissance et position doivent toutes deux avoir réussi")
    loc = result["localization"]
    if loc["base_xyz_m"] is None:
        raise ValueError("Transformation caméra -> base nécessaire pour saisir")
    height = lib["data"]["objects"][result["name"]].get("grasp_height_mm")
    if height is None:
        raise ValueError("Apprendre une hauteur de saisie (teach --grasp-height-mm) avant une prise réelle")
    xyz = np.array(loc["base_xyz_m"], float)
    # la surface visible doit correspondre à un objet posé sur la table (pas de rayon de vis supposé)
    if not table_z - .003 <= xyz[2] <= table_z + .15:
        raise ValueError("Hauteur de l'objet incohérente avec la table calibrée")
    z = table_z + height / 1000
    if z < z_min or z > xyz[2] + .005:
        raise ValueError("Hauteur de saisie apprise hors de l'objet ou sous la table")
    return xyz, np.array(loc["axis_base"], float), z


def analyse_objects(depth: dict, lib: dict, left, right, background, T_base_cam=None, offset=None,
                    threshold: float = THRESHOLD, margin: float = MARGIN, min_area: int = 400,
                    difference: float = 30) -> tuple[list, np.ndarray]:
    """Rectification -> masques (scène vide) -> reconnaissance + position de chaque objet.

    depth : réglage stéréo de lib/stereo.make_depth. Renvoie (une ligne par objet, image annotée).
    """
    cal = depth["cal"]
    if left.shape != right.shape or left.shape != background.shape:
        raise ValueError("Paire stéréo et scène vide doivent avoir les mêmes dimensions")
    if tuple(left.shape[1::-1]) != tuple(cal["size"]):
        raise ValueError("Résolution différente de celle de la calibration")
    if min_area < 20 or not 0 < difference < 255:
        raise ValueError("min_area >= 20 ; difference dans ]0, 255[")
    rect_l, rect_r = calib.rectify(cal, left, right)
    # scène vide prise par la même caméra gauche, mêmes réglages, même pose du bras
    bg, _ = calib.rectify(cal, background, right)
    masks = foreground(rect_l, bg, difference, min_area)
    points = stereo.points(cal, stereo.disparity(depth, rect_l, rect_r))
    overlay = rect_l.copy()
    results = []
    for i, mask in enumerate(masks):
        match = identify(lib, rect_l, mask, threshold, margin)
        match.update(id=i + 1, localization=None, localization_error=None)
        try:
            match["localization"] = localize(mask, points, lambda p: stereo.rect_to_cam(cal, p), T_base_cam, offset)
        except ValueError as e:
            match["localization_error"] = str(e)
        results.append(match)
        cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        colour = (0, 180, 0) if match["name"] and match["localization"] else (0, 0, 255)
        cv2.drawContours(overlay, cnts, -1, colour, 2)
        yy, xx = np.nonzero(mask)
        cv2.putText(overlay, f"{i + 1}: {match['name'] or 'INCONNU'} -> {match['bin'] or '-'} ({match['score']:.2f})",
                    (int(xx.min()), max(20, int(yy.min()) - 8)), cv2.FONT_HERSHEY_SIMPLEX, .6, colour, 2)
    return results, overlay


def pinhole_pair(width: int, height: int, f: float, baseline: float) -> dict:
    """Calibration stéréo idéale (sténopé sans distorsion, axes parallèles), au format de
    calib.load : pour la démo et les tests de synthèse."""
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1.]])
    D, R, T = np.zeros(5), np.eye(3), np.array([[-baseline], [0.], [0.]])
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K, D, K, D, (width, height), R, T)
    return {"model": "pinhole", "size": (width, height), "K1": K, "D1": D, "K2": K, "D2": D, "R": R, "T": T,
            "R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q, "rms": np.zeros(3), "date": "synthetique",
            "T_gripper_camL": None, "hand_eye_method": ""}
