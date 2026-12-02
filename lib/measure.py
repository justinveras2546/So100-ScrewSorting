"""Mesure métrique des pièces segmentées : plan de table, longueur, largeurs (étapes 4, 8 et 9).

From scratch (numpy + OpenCV pour la morphologie). Principe :
1. le plan de la table est estimé par RANSAC sur la disparité du bois autour des pièces
   (le bois est texturé et donne une disparité fiable ; la vis, brillante et fine, beaucoup moins) ;
2. les pixels du masque sont relevés sur ce plan (intersection rayon / plan), décalé vers la
   caméra de la hauteur de la silhouette : une vis couchée montre son contour à hauteur du rayon ;
3. ACP des points 3D obtenus : axe de la vis, longueur = étendue le long de l'axe, profil de
   largeur perpendiculaire -> diamètre de tige (médiane) et largeur de tête (maximum robuste).

Plan : n . X + d = 0, n unitaire, orienté vers la caméra, si bien que d > 0 vaut la distance
caméra -> plan. Tout est exprimé dans le repère gauche rectifié.
"""

import cv2
import numpy as np

from lib import calib, stereo


# ======================================================================
# Plan de table (RANSAC)
# ======================================================================
def fit_plane_lsq(pts: np.ndarray) -> tuple[np.ndarray, float]:
    """Plan des moindres carrés (ACP) sur des points Nx3."""
    c = pts.mean(axis=0)
    n = np.linalg.svd(pts - c, full_matrices=False)[2][-1]  # direction de plus faible variance
    if n[2] > 0:  # vers la caméra (z caméra < 0 depuis le plan)
        n = -n
    return n, float(-n @ c)


def fit_plane_ransac(pts: np.ndarray, thresh: float = 0.002, iters: int = 300, seed: int = 0):
    """RANSAC : plans par 3 points tirés au hasard, garde celui qui a le plus d'inliers
    (|distance| < thresh, en m), puis réajuste aux moindres carrés sur ces inliers.
    Renvoie (n, d, masque des inliers)."""
    pts = np.asarray(pts, dtype=float)
    pts = pts[np.isfinite(pts).all(axis=1)]
    if len(pts) < 3:
        raise ValueError("moins de 3 points valides pour estimer un plan")
    rng = np.random.default_rng(seed)
    best = np.zeros(len(pts), bool)
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        norm = np.linalg.norm(n)
        if norm < 1e-12:  # points alignés
            continue
        n /= norm
        inl = np.abs(pts @ n - n @ a) < thresh
        if inl.sum() > best.sum():
            best = inl
    n, d = fit_plane_lsq(pts[best])
    return n, d, np.abs(pts @ n + d) < thresh


def intersect_rays(pixels: np.ndarray, K: np.ndarray, n: np.ndarray, d: float) -> np.ndarray:
    """Points 3D (Nx3) où les rayons des pixels (Nx2, caméra d'intrinsèques K) coupent le plan."""
    uv1 = np.column_stack([pixels, np.ones(len(pixels))])
    rays = uv1 @ np.linalg.inv(K).T  # directions (x/z, y/z, 1)
    t = -d / (rays @ n)
    return rays * t[:, None]


def table_plane(points: np.ndarray, exclude: np.ndarray | None = None, thresh: float = 0.002, step: int = 7):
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


# ======================================================================
# Mesure d'une pièce
# ======================================================================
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


def _dimensions(pts2: np.ndarray, n_bins: int = 40) -> tuple[float, float, float]:
    """Longueur, largeur médiane (tige) et largeur max robuste (tête) d'un nuage 2D."""
    s = pts2[:, 0]
    lo, hi = np.percentile(s, (0.5, 99.5))
    _, widths = width_profile(pts2, n_bins)
    if len(widths) == 0:
        widths = np.array([0.0])
    return float(hi - lo), float(np.median(widths)), float(np.percentile(widths, 95))


def measure_part(mask: np.ndarray, points: np.ndarray, K: np.ndarray, plane=None,
                 ring_px=(8, 40), plane_thresh: float = 0.0015, refine: int = 2) -> dict:
    """Mesure la pièce du masque binaire (image gauche rectifiée), avec le nuage `points`
    (HxWx3, stereo.points) et les intrinsèques rectifiés K.

    `plane` : plan de table (n, d) déjà estimé (table_plane) ; sinon il est estimé localement
    sur un anneau autour du masque. Longueurs en m. Renvoie un dict :
    length, shank, head, depth_plane, depth_stereo (None sans disparité), center, axis,
    axis_px, plane, plane_inliers, coverage, silhouette_height, profile, perp.
    """
    mask = mask.astype(bool)
    if plane is not None:
        (n, d), inl = plane, np.ones(1)
    else:
        m8 = mask.astype(np.uint8)
        inner = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px[0] + 1,) * 2))
        outer = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ring_px[1] + 1,) * 2))
        ring_pts = points[(outer > 0) & (inner == 0)]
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
        length, shank, head = _dimensions(np.column_stack([Q @ axis, Q @ perp]))
        h = shank / 2  # le contour d'un cylindre couché est à hauteur de son rayon

    s = Q @ axis
    ends = c + np.outer(np.percentile(s, (0.5, 99.5)), axis)
    ends_px = ends @ K.T
    ends_px = ends_px[:, :2] / ends_px[:, 2:]

    on_part = points[mask]
    valid = np.isfinite(on_part).all(axis=1)
    return {"length": length, "shank": shank, "head": head, "depth_plane": float(c[2]),
            "depth_stereo": float(np.median(on_part[valid, 2])) if valid.sum() >= 20 else None,
            "center": c, "axis": axis, "axis_px": (ends_px[0], ends_px[1]), "plane": (n, d),
            "plane_inliers": float(inl.mean()), "coverage": float(valid.mean()), "silhouette_height": h,
            "profile": width_profile(np.column_stack([s, Q @ perp])), "perp": perp}


def classify(length: float, shank: float, head: float) -> str:
    """Type plausible d'après la géométrie (m) : vis allongée, ou courte mais avec une tête plus
    large que la tige (vis de 16 mm : L/tige ~2,2, tête/tige ~1,3 ; essai du 02/12), écrou
    compact (aussi large partout), sinon inconnu."""
    if not (0.0012 <= shank <= 0.015):
        return "inconnu"
    elongation = length / shank
    if 0.003 <= length <= 0.08 and (elongation >= 2.5 or (elongation >= 1.8 and head / shank >= 1.15)):
        return "vis"
    if length / max(head, 1e-6) < 1.6 and 0.003 <= head <= 0.015:
        return "ecrou"
    return "inconnu"


def head_end(m: dict, frac: float = 0.25) -> float:
    """Abscisse (m, le long de l'axe depuis le centre) du bout côté tête : le côté dont le
    profil de largeur est le plus large sur `frac` de la longueur."""
    s, w = m["profile"]
    k = max(1, int(len(s) * frac))
    return float(s[0] if w[:k].mean() >= w[-k:].mean() else s[-1])


def head_length(m: dict) -> float:
    """Longueur de la tête le long de l'axe (m) : depuis le bout côté tête jusqu'à la tranche
    où la largeur redescend à mi-chemin entre tête et tige (après être passée dans la tête :
    les premières tranches, au bout arrondi, sont étroites)."""
    s, w = m["profile"]
    if s[0] != head_end(m):
        s, w = s[::-1], w[::-1]  # parcours depuis la tête
    wide = w >= (m["head"] + m["shank"]) / 2
    if not wide.any():
        return 0.0
    first = int(np.argmax(wide))
    after = np.nonzero(~wide[first:])[0]
    return float(abs(s[first + after[0]] - s[0])) if len(after) else 0.0


def grasp_point(m: dict, from_head: float = 0.35, past_head: float = 0.005) -> np.ndarray:
    """Point de saisie sur l'axe (repère rectifié, à hauteur de l'axe de la vis), à `from_head`
    x longueur depuis la tête, mais au moins `past_head` après la fin de la tête : sur une vis
    courte (16 mm), 35 % tombe sur la tête et les mors glissent. Jamais plus près du bout que
    past_head."""
    s_head = head_end(m)
    s, _ = m["profile"]
    s_tip = float(s[-1] if s_head == s[0] else s[0])
    length = abs(s_tip - s_head)
    d = min(max(from_head * length, head_length(m) + past_head), length - past_head)
    return m["center"] + m["axis"] * (s_head + np.sign(s_tip - s_head) * max(d, 0.0))


# ======================================================================
# Scène complète
# ======================================================================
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


def centroid(mask: np.ndarray) -> np.ndarray:
    v, u = np.nonzero(mask)
    return np.array([u.mean(), v.mean()])


def analyse_pair(depth: dict, segment, img_l: np.ndarray, img_r: np.ndarray,
                 gripper_box=(0.6, 0.55, 1.0, 1.0)) -> dict:
    """Rectification -> segmentation -> disparité -> plan de table -> mesure de chaque pièce.

    Renvoie dict(rect_l, disparity, plane, plane_inliers, parts) ; chaque pièce est l'instance
    de segmentation (mask, score, label) complétée de measure (dict ou None), kind et error.
    """
    cal = depth["cal"]
    rl, rr = calib.rectify(cal, img_l, img_r)
    gripper = gripper_mask(rl.shape, gripper_box)
    # une pièce est la pince si la majorité de ses pixels est dans sa zone ; une vis qui y
    # déborde un peu (vue rapprochée, vis au centre de l'image) est gardée
    instances = [i for i in segment(rl) if (i["mask"] & gripper).sum() < 0.3 * i["mask"].sum()]
    disp = stereo.disparity(depth, rl, rr)
    pts = stereo.points(cal, disp)
    busy = gripper.copy()
    for inst in instances:
        busy |= cv2.dilate(inst["mask"].astype(np.uint8), np.ones((31, 31), np.uint8)) > 0
    try:
        n, d, frac = table_plane(pts, exclude=busy)
        plane = (n, d)
    except ValueError:
        plane, frac = None, None
    parts = []
    for inst in instances:
        part = {**inst, "measure": None, "kind": "inconnu", "error": ""}
        if touches_border(inst["mask"]):
            part["error"] = "coupée par le bord"
        else:
            try:
                m = measure_part(inst["mask"], pts, stereo.K_rect(cal), plane=plane)
                part["measure"], part["kind"] = m, classify(m["length"], m["shank"], m["head"])
            except ValueError as e:
                part["error"] = str(e)
        parts.append(part)
    return {"rect_l": rl, "rect_r": rr, "disparity": disp, "plane": plane, "plane_inliers": frac, "parts": parts}


def right_only(scene: dict, segment, cal: dict, dilate: int = 41) -> list[np.ndarray]:
    """Pièces que seule la caméra droite voit (cachées à gauche par la pince, ou hors de son
    champ) : position approximative de chacune (m, repère gauche rectifié), rayon de la caméra
    droite prolongé jusqu'au plan de table. Sert seulement à viser la pièce pour que la gauche
    la voie aussi : la mesure se fait ensuite normalement, en stéréo."""
    if scene["plane"] is None:
        return []
    n, d = scene["plane"]  # n . X + d = 0
    K = stereo.K_rect(cal)
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    o = np.array([-cal["P2"][0, 3] / cal["P2"][0, 0], 0.0, 0.0])  # centre de la caméra droite rectifiée
    seen = np.zeros(scene["rect_l"].shape[:2], np.uint8)
    for part in scene["parts"]:
        seen |= part["mask"].astype(np.uint8)
    seen = cv2.dilate(seen, np.ones((dilate, dilate), np.uint8)) > 0
    h, w = seen.shape
    found = []
    for inst in segment(scene["rect_r"]):
        if touches_border(inst["mask"]):
            continue
        u, v = centroid(inst["mask"])
        ray = np.array([(u - cx) / f, (v - cy) / f, 1.0])
        t = -(n @ o + d) / (n @ ray)
        if t <= 0:
            continue
        X = o + t * ray
        ul, vl = int(round(f * X[0] / X[2] + cx)), int(round(f * X[1] / X[2] + cy))
        if 0 <= ul < w and 0 <= vl < h and seen[vl, ul]:
            continue  # la même pièce, vue aussi à gauche
        found.append(X)
    return found


def is_ok(part: dict) -> bool:
    return part["measure"] is not None and part["kind"] != "inconnu"
