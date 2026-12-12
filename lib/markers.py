"""Marqueurs ArUco des bacs de dépose : détection et pose dans le repère caméra.

Repère d'un marqueur (convention OpenCV, coins dans l'ordre haut-gauche, haut-droit,
bas-droit, bas-gauche du motif) : origine au centre, x vers la droite du motif, y vers le
haut du motif, z sortant du marqueur (vers la caméra). Le point de dépose d'un bac est donné
dans ce repère (config.yaml, bins), il suit donc le bac quand on le tourne.

Pose : avec la seule image gauche, PnP sur les 4 coins (la distance vient de la taille
apparente du marqueur, peu précise sur un petit marqueur). Si le marqueur est aussi vu à
droite, ses 4 coins sont triangulés avec la calibration stéréo (distance mesurée) et la
pose est le déplacement rigide qui amène le carré théorique sur ces 4 points.
"""

from functools import lru_cache

import cv2
import numpy as np

from lib import calib, stereo
from lib import kin as kin_
from lib.geom import make_T, transform_points, yaw_deg


@lru_cache(maxsize=None)
def _detector(dictionary: str):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX  # coins sous-pixel : pose plus stable
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params)


def detect(img: np.ndarray, dictionary: str = "DICT_4X4_50") -> dict:
    """Marqueurs vus dans l'image : {id: coins (4, 2) en pixels de l'image donnée}."""
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = _detector(dictionary).detectMarkers(gray)
    found = {}
    for i, c in zip([] if ids is None else ids.ravel(), corners):
        c = c.reshape(4, 2).astype(np.float64)
        # même id vu deux fois (reflet, marqueur en double) : on garde le plus grand, le plus proche
        if int(i) not in found or cv2.contourArea(c.astype(np.float32)) > cv2.contourArea(found[int(i)].astype(np.float32)):
            found[int(i)] = c
    return found


def object_points(size: float) -> np.ndarray:
    """Coins du marqueur (côté `size` en m) dans son repère, dans l'ordre de detectMarkers."""
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


def pose(corners: np.ndarray, size: float, K, D, model: str) -> tuple[np.ndarray, float]:
    """T_cam_marqueur et erreur de reprojection (px) ; erreur infinie si la pose est douteuse.

    Même PnP que pour la mire de calibration (points normalisés : marche aussi en fisheye).
    """
    view = {"name": "aruco", "ids": np.arange(4), "img_pts": corners, "obj_pts": object_points(size)}
    return calib.board_pose(view, K, D, model)


def fit_rigid(A: np.ndarray, B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t minimisant |R A + t - B| (Kabsch) : points (N,3) appariés."""
    ca, cb = A.mean(axis=0), B.mean(axis=0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])  # rotation, pas symétrie
    R = Vt.T @ D @ U.T
    return R, cb - R @ ca


def pose_stereo(c_l: np.ndarray, c_r: np.ndarray, size: float, cal: dict) -> tuple[np.ndarray, float]:
    """T_cam_marqueur (caméra gauche) par triangulation des 4 coins vus à gauche et à droite,
    et écart RMS (mm) entre les coins triangulés et le carré théorique (contrôle)."""
    X = stereo.rect_to_cam(cal, calib.triangulate(cal, c_l, c_r))
    P = object_points(size)
    R, t = fit_rigid(P, X)
    err = float(np.sqrt(np.mean(np.sum((P @ R.T + t - X) ** 2, axis=1))) * 1000)
    return make_T(R, t), err


def draw(img: np.ndarray, found: dict, poses: dict | None = None, cal: dict | None = None,
         size: float = 0.04) -> np.ndarray:
    """Contours et ids des marqueurs, et leurs axes x (rouge), y (vert) si poses / cal sont donnés."""
    vis = img.copy()
    if found:
        cv2.aruco.drawDetectedMarkers(vis, [c.reshape(1, 4, 2).astype(np.float32) for c in found.values()],
                                      np.array(list(found), np.int32).reshape(-1, 1))
    for i, T in (poses or {}).items():
        axes = np.array([[0, 0, 0], [size, 0, 0], [0, size, 0]], float)
        p = calib.project_points(axes, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], cal["K1"], cal["D1"], cal["model"])
        if np.all(np.isfinite(p)):
            p = np.clip(p, -1e4, 1e4).astype(int)
            cv2.line(vis, tuple(p[0]), tuple(p[1]), (0, 0, 255), 4)
            cv2.line(vis, tuple(p[0]), tuple(p[2]), (0, 255, 0), 4)
    return vis


def marker_size(bcfg: dict, mid: int) -> float | None:
    """Côté (m) du marqueur `mid` : celui de son bac (bins.boxes.<id>.marker_size), sinon
    bins.marker_size ; None si inconnu."""
    for key, box in bcfg.get("boxes", {}).items():
        if box.get("id", key) == mid and "marker_size" in box:
            return float(box["marker_size"])
    return bcfg.get("marker_size")


def find_bin(img_l, q, cal: dict, k_: dict, X, offset, bcfg: dict, kind, verbose: bool = True,
             img_r=None, max_fit_mm: float = 3.0):
    """Bac `kind` (clé de bins.boxes : id ArUco du bac) dans la paire (angles q) : point de
    dépose (repère base) ou None. Chaque bac peut avoir son propre marker_size.
    Le marqueur peut être vu par l'une ou l'autre caméra (leurs champs se recouvrent en partie
    seulement : un bac au bord de la vue n'est souvent vu que d'un côté). Vu des deux côtés :
    pose stéréo (coins triangulés) si elle est cohérente ; d'un seul côté : PnP dans cette
    caméra, ramenée au repère de la caméra gauche par la calibration stéréo.

    Chaîne : T_base_marqueur = FK(q) . T_pince_cam . T_cam_marqueur ; dépose = T_base_marqueur .
    offset_mm du bac (+ vision_offset, comme pour la saisie). Hauteur de dépose : drop_height
    au-dessus de la table si elle est donnée, sinon plan du marqueur (collé sur le dessus du bac)
    + bins.drop_margin.
    """
    say = print if verbose else (lambda *a: None)
    box = bcfg.get("boxes", {}).get(kind)
    if box is None:
        say(f"  pas de bac configuré pour « {kind} » (config : bins.boxes)")
        return None
    mid = box.get("id", kind)  # clé = id du marqueur (ancien format : champ id)
    size = float(box.get("marker_size", bcfg.get("marker_size", 0.0)))
    dico = bcfg.get("dictionary", "DICT_4X4_50")
    found = detect(img_l, dico)
    found_r = {} if img_r is None else detect(img_r, dico)
    if mid not in found and mid not in found_r:
        say(f"  marqueur {mid} du bac « {kind} » non vu (gauche : {sorted(found)}, droite : {sorted(found_r)})")
        return None
    T_cm, err, method, fit = None, np.inf, None, None
    if mid in found:
        T_cm, err = pose(found[mid], size, cal["K1"], cal["D1"], cal["model"])
        method = "gauche seule"
    if mid in found_r:
        if mid in found:
            T_s, fit = pose_stereo(found[mid], found_r[mid], size, cal)
            if fit <= max_fit_mm:
                if np.isfinite(err):
                    say(f"  marqueur {mid} : stéréo et gauche seule à "
                        f"{np.linalg.norm(T_s[:3, 3] - T_cm[:3, 3]) * 1000:.1f} mm l'une de l'autre")
                T_cm, method = T_s, "stéréo"
            else:
                say(f"  marqueur {mid} : triangulation incohérente ({fit:.1f} mm), gauche seule")
        if method != "stéréo" and not np.isfinite(err):
            # vu seulement à droite (ou mal à gauche) : PnP dans la caméra droite, puis repère
            # gauche (p_droite = R p_gauche + T)
            T_rm, err = pose(found_r[mid], size, cal["K2"], cal["D2"], cal["model"])
            T_cm, method = np.linalg.inv(make_T(cal["R"], np.ravel(cal["T"]))) @ T_rm, "droite seule"
    if method != "stéréo" and not np.isfinite(err):
        say(f"  marqueur {mid} : pose douteuse (coins mal détectés ?)")
        return None
    T_bm = kin_.fk(k_, q) @ X @ T_cm
    drop = transform_points(T_bm, np.asarray(box["offset_mm"], float) / 1000)[0] + offset
    say(f"  bac « {kind} » ({method}) : marqueur {mid} à {T_cm[2, 3] * 1000:.0f} mm de la caméra, "
        f"centre {np.round((T_bm[:3, 3] + offset) * 1000, 1)} mm, dépose {np.round(drop * 1000, 1)} mm (base)")
    return {"kind": kind, "id": mid, "drop": drop, "marker": T_bm[:3, 3] + offset, "yaw": yaw_deg(T_bm),
            "reproj_px": err, "method": method, "fit_mm": fit,
            "drop_height": box.get("drop_height"),
            "drop_z": float(drop[2] + bcfg.get("drop_margin", 0.02))}


def zone_corners(bin_: dict, bcfg: dict, margin: float = 0.01) -> np.ndarray:
    """Emprise d'un bac (dict de find_bin) sur la table, repère base : rectangle (4, 2) allant
    du marqueur jusqu'au fond de l'ouverture, dans l'axe marqueur -> ouverture, de la largeur de
    l'ouverture (bins.boxes.<id>.opening_mm = [dans l'axe, en travers]), agrandi de margin."""
    box = (bcfg.get("boxes") or {}).get(bin_["kind"]) or {}
    m, dr = np.asarray(bin_["marker"][:2], float), np.asarray(bin_["drop"][:2], float)
    u = dr - m
    dist = float(np.linalg.norm(u))
    u = u / dist if dist > 1e-6 else np.array([1.0, 0.0])
    v = np.array([-u[1], u[0]])
    along, across = np.asarray(box.get("opening_mm", (100.0, 100.0)), float) / 1000
    size = marker_size(bcfg, bin_["id"]) or 0.04
    s0, s1 = -(size / 2 + margin), dist + along / 2 + margin
    t = max(across, size) / 2 + margin
    return np.array([m + u * s0 - v * t, m + u * s1 - v * t, m + u * s1 + v * t, m + u * s0 + v * t])


def in_zone(p_xy, bin_: dict, bcfg: dict, margin: float = 0.01) -> bool:
    """Le point p_xy (repère base) est-il dans l'emprise du bac (zone_corners) ?"""
    c = zone_corners(bin_, bcfg, margin)
    u, v = c[1] - c[0], c[3] - c[0]
    rel = np.asarray(p_xy, float) - c[0]
    return bool(0 <= rel @ u <= u @ u and 0 <= rel @ v <= v @ v)


def ignore_in_scene(scene: dict, img_l: np.ndarray, cal: dict, dictionary: str = "DICT_4X4_50",
                    scale: float = 1.6) -> list[int]:
    """Écarte des pièces de la scène celles qui sont sur un marqueur : les carrés noirs du motif
    ressemblent à des vis pour la segmentation classique. Zone exclue = marqueur agrandi de
    `scale` (marge blanche comprise), reportée dans l'image gauche rectifiée de la scène.
    Renvoie les ids des marqueurs trouvés."""
    found = detect(img_l, dictionary)
    if not found:
        return []
    zone = np.zeros(scene["rect_l"].shape[:2], np.uint8)
    for c in found.values():
        r = calib.rectify_points(cal, c, "left")
        r = r.mean(axis=0) + (r - r.mean(axis=0)) * scale
        cv2.fillConvexPoly(zone, np.round(r).astype(np.int32), 1)
    for part in scene["parts"]:
        if part["measure"] is not None and (zone.astype(bool) & part["mask"]).sum() > 0.3 * part["mask"].sum():
            part["measure"], part["kind"], part["error"] = None, "inconnu", "sur un marqueur ArUco"
    return sorted(found)
