"""Calibration OpenCV : intrinsèque, stéréo, rectification, main-oeil.

Conventions
-----------
- Transformations 4x4 notées T_dest_src : p_dest = T_dest_src @ p_src.
- Une vue est un dict(name, ids, img_pts, obj_pts) (voir board.view).
- Une calibration est un dict : model, size, K1 D1 K2 D2, R T (X_droite = R @ X_gauche + T),
  R1 R2 P1 P2 Q (rectification), rms [gauche, droite, stéréo], date, et après la main-oeil
  T_gripper_camL et hand_eye_method. Fichiers : calib/stereo.npz et calib/hand_eye.npz.

Modèles de caméra (config camera.model) : voir MODELS. Ajouter un modèle = écrire ses
fonctions et l'ajouter au dict ; tout le reste du fichier passe par MODELS.
Méthodes main-oeil (config hand_eye.method) : voir HAND_EYE.
"""

import datetime as dt

import cv2
import numpy as np

from lib import board as board_
from lib import files
from lib.geom import invert_T, make_T, rot_angle_deg, rvec_tvec_to_T


# ======================================================================
# Modèles de caméra
# ======================================================================
def _pinhole_project(obj, rvec, tvec, K, D):
    img, _ = cv2.projectPoints(obj, np.ascontiguousarray(rvec, np.float64), np.ascontiguousarray(tvec, np.float64), K, D)
    return img


def _fisheye_project(obj, rvec, tvec, K, D):
    img, _ = cv2.fisheye.projectPoints(obj, np.ascontiguousarray(rvec, np.float64).reshape(3, 1),
                                       np.ascontiguousarray(tvec, np.float64).reshape(3, 1), K, D)
    return img


def _pinhole_calibrate(views, size, flags=0):
    obj = [v["obj_pts"].astype(np.float32) for v in views]
    img = [v["img_pts"].reshape(-1, 1, 2).astype(np.float32) for v in views]
    rms, K, D, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None, flags=flags)
    return rms, K, D, rvecs, tvecs


def _rational_calibrate(views, size):
    """Sténopé avec modèle rationnel (k1..k6), utile en grand-angle."""
    return _pinhole_calibrate(views, size, cv2.CALIB_RATIONAL_MODEL)


def _fisheye_calibrate(views, size):
    obj = [v["obj_pts"].reshape(1, -1, 3).astype(np.float64) for v in views]
    img = [v["img_pts"].reshape(1, -1, 2).astype(np.float64) for v in views]
    flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
    return cv2.fisheye.calibrate(obj, img, size, None, None, flags=flags, criteria=crit)


def _pinhole_undistort_image(img, K, D, balance):
    h, w = img.shape[:2]
    newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), balance)
    return cv2.initUndistortRectifyMap(K, D, None, newK, (w, h), cv2.CV_16SC2)


def _fisheye_undistort_image(img, K, D, balance):
    h, w = img.shape[:2]
    newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=balance)
    return cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), newK, (w, h), cv2.CV_16SC2)


def _pinhole_stereo(pairs, K1, D1, K2, D2, size, alpha):
    obj = [l["obj_pts"].astype(np.float32) for l, _ in pairs]
    p1 = [l["img_pts"].reshape(-1, 1, 2).astype(np.float32) for l, _ in pairs]
    p2 = [r["img_pts"].reshape(-1, 1, 2).astype(np.float32) for _, r in pairs]
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
    rms, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(obj, p1, p2, K1, D1, K2, D2, size,
                                                      criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC)
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T, flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
    return rms, R, T, R1, R2, P1, P2, Q


def _fisheye_stereo(pairs, K1, D1, K2, D2, size, alpha):
    # cv2.fisheye.stereoCalibrate exige le même nombre de coins dans toutes les vues (faux
    # avec une ChArUco partiellement visible). Intrinsèques figés : on passe en coordonnées
    # normalisées (distorsion retirée) et on résout R, T avec le modèle sténopé sans
    # distorsion, qui accepte des vues de tailles différentes.
    obj = [l["obj_pts"].astype(np.float32) for l, _ in pairs]
    p1 = [undistort_points(l["img_pts"], K1, D1, "fisheye").reshape(-1, 1, 2).astype(np.float32) for l, _ in pairs]
    p2 = [undistort_points(r["img_pts"], K2, D2, "fisheye").reshape(-1, 1, 2).astype(np.float32) for _, r in pairs]
    I3, D0 = np.eye(3), np.zeros(5)
    crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-12)
    rms_n, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(obj, p1, p2, I3, D0, I3.copy(), D0.copy(), size,
                                                        criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC)
    rms = rms_n * float(np.mean([K1[0, 0], K1[1, 1], K2[0, 0], K2[1, 1]]))  # -> pixels (approx.)
    # balance (0..1) joue le rôle de alpha pour le fisheye
    R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(K1, D1, K2, D2, size, R, T, cv2.CALIB_ZERO_DISPARITY,
                                                  newImageSize=size, balance=alpha, fov_scale=1.0)
    return rms, R, T, R1, R2, P1, P2, Q


_PINHOLE = {
    "project": _pinhole_project,
    "undistort": cv2.undistortPoints,
    "calibrate": _pinhole_calibrate,
    "rect_map": cv2.initUndistortRectifyMap,
    "undistort_map": _pinhole_undistort_image,
    "stereo": _pinhole_stereo,
}
MODELS = {
    "pinhole": _PINHOLE,
    "rational": {**_PINHOLE, "calibrate": _rational_calibrate},
    "fisheye": {
        "project": _fisheye_project,
        "undistort": cv2.fisheye.undistortPoints,
        "calibrate": _fisheye_calibrate,
        "rect_map": cv2.fisheye.initUndistortRectifyMap,
        "undistort_map": _fisheye_undistort_image,
        "stereo": _fisheye_stereo,
    },
}


def project_points(obj, rvec, tvec, K, D, model: str) -> np.ndarray:
    """Projette des points 3D (N,3) -> pixels (N,2)."""
    obj = np.asarray(obj, np.float64).reshape(-1, 1, 3)
    return MODELS[model]["project"](obj, rvec, tvec, K, D).reshape(-1, 2)


def undistort_points(pts, K, D, model: str, R=None, P=None) -> np.ndarray:
    """Pixels (N,2) -> coordonnées normalisées (P=None) ou pixels rectifiés (R, P donnés)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return MODELS[model]["undistort"](pts, K, D, R=R, P=P).reshape(-1, 2)


def undistort_image(img, K, D, model: str, balance: float = 0.0) -> np.ndarray:
    """Image redressée (contrôle visuel : les lignes droites doivent être droites)."""
    m1, m2 = MODELS[model]["undistort_map"](img, K, D, balance)
    return cv2.remap(img, m1, m2, cv2.INTER_LINEAR)


# ======================================================================
# Vues détectées
# ======================================================================
def detect_views(images, b: dict, verbose: bool = True):
    """Détecte la mire dans chaque (nom, image). Renvoie (vues trouvées, taille image (w, h))."""
    views, size = [], None
    for name, img in images:
        if img is None:
            print(f"  {name}: illisible")
            continue
        s = (img.shape[1], img.shape[0])
        if size is None:
            size = s
        elif s != size:
            raise ValueError(f"{name}: taille {s} différente de {size}. Une calibration = une résolution.")
        v = board_.view(img, b, str(name))
        if v is None:
            if verbose:
                print(f"  {name}: mire NON détectée")
            continue
        views.append(v)
        if verbose:
            print(f"  {name}: {len(v['ids'])} coins")
    return views, size


def board_pose(view: dict, K, D, model: str) -> tuple[np.ndarray, float]:
    """Pose de la mire dans le repère caméra (T_cam_board) et erreur de reprojection RMS (px).

    PnP sur les points normalisés (K = I, sans distorsion) : marche pour tous les modèles.
    """
    obj, img = view["obj_pts"], view["img_pts"]
    if len(img) < 4:
        return np.eye(4), float("inf")
    norm = undistort_points(img, K, D, model)
    ok, rvec, tvec = cv2.solvePnP(obj, norm, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError(f"solvePnP a échoué sur {view['name']}")
    rvec, tvec = cv2.solvePnPRefineLM(obj, norm, np.eye(3), None, rvec, tvec)
    err = project_points(obj, rvec, tvec, K, D, model) - img
    rms = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
    # Mire partiellement visible : coins presque alignés -> pose indéterminée (NaN, ou
    # mire « derrière » la caméra). Erreur infinie pour que l'appelant ignore la vue.
    sv = np.linalg.svd(obj[:, :2] - obj[:, :2].mean(axis=0), compute_uv=False)
    if not (np.isfinite(rms) and np.all(np.isfinite(tvec)) and tvec[2] > 0 and sv[1] > 0.1 * sv[0]):
        rms = float("inf")
    return rvec_tvec_to_T(rvec, tvec), rms


# ======================================================================
# Calibration intrinsèque
# ======================================================================
def calibrate_mono(views: list, size, model: str = "pinhole", reject_factor: float = 2.0,
                   min_views: int = 10, verbose: bool = True) -> dict:
    """Calibration intrinsèque avec rejet itératif des vues aberrantes.

    À chaque tour, la pire vue est retirée si son erreur dépasse `reject_factor` x la
    médiane, puis on recalibre (guidelines 4.1 : retirer les vues nettement pires).
    Renvoie dict(model, size, K, D, rms, view_names, view_errors, rejected).
    """
    if model not in MODELS:
        raise ValueError(f"modèle inconnu : {model} (connus : {list(MODELS)})")
    views = list(views)
    if len(views) < min_views:
        print(f"  ATTENTION : {len(views)} vues seulement (>= {min_views} conseillées)")
    if len(views) < 4:
        raise ValueError("Au moins 4 vues sont nécessaires")
    rejected = []
    while True:
        rms, K, D, rvecs, tvecs = MODELS[model]["calibrate"](views, size)
        errs = np.array([
            np.sqrt(np.mean(np.sum((project_points(v["obj_pts"], r, t, K, D, model) - v["img_pts"]) ** 2, axis=1)))
            for v, r, t in zip(views, rvecs, tvecs)])
        worst = int(np.argmax(errs))
        thr = reject_factor * float(np.median(errs))
        if errs[worst] <= thr or len(views) - 1 < max(min_views, 4):
            break
        if verbose:
            print(f"  rejet {views[worst]['name']} : {errs[worst]:.3f} px > {thr:.3f} px (RMS global {rms:.3f})")
        rejected.append(f"{views[worst]['name']}:{errs[worst]:.3f}")
        views.pop(worst)
    return {"model": model, "size": tuple(size), "K": K, "D": D, "rms": float(rms),
            "view_names": [v["name"] for v in views], "view_errors": errs, "rejected": rejected}


def save_mono(path, mono: dict) -> None:
    files.save_npz(path, model=mono["model"], size=np.array(mono["size"]), K=mono["K"], D=mono["D"],
                   rms=mono["rms"], view_names=np.array(mono["view_names"]), view_errors=mono["view_errors"],
                   rejected=np.array(mono["rejected"]))


def coverage(views: list, size, grid=(8, 6)) -> tuple[float, np.ndarray]:
    """Fraction des cases d'une grille (sur l'image) contenant au moins un coin."""
    w, h = size
    occ = np.zeros(grid[::-1], bool)
    for v in views:
        gx = np.clip((v["img_pts"][:, 0] / w * grid[0]).astype(int), 0, grid[0] - 1)
        gy = np.clip((v["img_pts"][:, 1] / h * grid[1]).astype(int), 0, grid[1] - 1)
        occ[gy, gx] = True
    return float(occ.mean()), occ


def coverage_image(views: list, size) -> np.ndarray:
    """Image noire où sont dessinés tous les coins détectés : montre les zones non couvertes."""
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    for i, v in enumerate(views):
        color = tuple(int(c) for c in cv2.applyColorMap(np.uint8([[int(255 * i / max(1, len(views) - 1))]]),
                                                        cv2.COLORMAP_JET)[0, 0])
        for x, y in v["img_pts"]:
            cv2.circle(img, (int(x), int(y)), 4, color, -1)
    return img


# ======================================================================
# Stéréo
# ======================================================================
def match_stereo_views(left: list, right: list, min_common: int = 6) -> list:
    """Associe les vues gauche/droite de même numéro (left_0007 <-> right_0007) et garde les
    coins communs. Damier : si l'ordre des coins est inversé entre G et D (ambiguïté de
    180°), l'ordre de droite est retourné pour correspondre."""
    def key(v):
        return v["name"].rsplit("_", 1)[-1].split(".")[0]

    rmap = {key(v): v for v in right}
    pairs = []
    for vl in left:
        vr = rmap.get(key(vl))
        if vr is None:
            continue
        common, il, ir = np.intersect1d(vl["ids"], vr["ids"], return_indices=True)
        if len(common) < min_common:
            continue
        pl, pr = vl["img_pts"][il], vr["img_pts"][ir]
        if np.array_equal(vl["ids"], np.arange(len(vl["ids"]))) and len(vl["ids"]) == len(vr["ids"]):
            # damier : même orientation attendue (axes parallèles)
            if np.dot(pl[-1] - pl[0], pr[-1] - pr[0]) < 0:
                pr = pr[::-1].copy()
        obj = vl["obj_pts"][il]
        pairs.append(({"name": vl["name"], "ids": common, "img_pts": pl, "obj_pts": obj},
                      {"name": vr["name"], "ids": common, "img_pts": pr, "obj_pts": obj}))
    return pairs


def stereo_calibrate(pairs: list, left: dict, right: dict, alpha: float = 0.0) -> dict:
    """Stéréo à intrinsèques figés puis rectification. Renvoie le dict de calibration."""
    if left["model"] != right["model"] or tuple(left["size"]) != tuple(right["size"]):
        raise ValueError("Les deux caméras doivent avoir le même modèle et la même résolution")
    model, size = left["model"], tuple(left["size"])
    K1, D1, K2, D2 = left["K"], left["D"], right["K"], right["D"]
    rms, R, T, R1, R2, P1, P2, Q = MODELS[model]["stereo"](pairs, K1, D1, K2, D2, size, alpha)
    return {"model": model, "size": size, "K1": K1, "D1": D1, "K2": K2, "D2": D2,
            "R": np.asarray(R, float), "T": np.asarray(T, float).reshape(3, 1),
            "R1": R1, "R2": R2, "P1": P1, "P2": P2, "Q": Q,
            "rms": np.array([left["rms"], right["rms"], float(rms)]),
            "date": dt.datetime.now().isoformat(timespec="seconds"),
            "T_gripper_camL": None, "hand_eye_method": ""}


def baseline(cal: dict) -> float:
    return float(np.linalg.norm(cal["T"]))


def f_rect(cal: dict) -> float:
    """Focale (px) des images rectifiées."""
    return float(cal["P1"][0, 0])


def fundamental(cal: dict) -> np.ndarray:
    """F = K2^-T [t]x R K1^-1, valable sur les pixels NON distordus (cours EP6, 7.1)."""
    x, y, z = cal["T"].ravel()
    tx = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    F = np.linalg.inv(cal["K2"]).T @ tx @ cal["R"] @ np.linalg.inv(cal["K1"])
    return F / F[2, 2]


def rectify(cal: dict, img_l: np.ndarray, img_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Paire rectifiée (cartes calculées une fois, gardées dans cal["maps"])."""
    if "maps" not in cal:
        init = MODELS[cal["model"]]["rect_map"]
        cal["maps"] = (init(cal["K1"], cal["D1"], cal["R1"], cal["P1"], cal["size"], cv2.CV_32FC1),
                       init(cal["K2"], cal["D2"], cal["R2"], cal["P2"], cal["size"], cv2.CV_32FC1))
    (l1, l2), (r1, r2) = cal["maps"]
    return cv2.remap(img_l, l1, l2, cv2.INTER_LINEAR), cv2.remap(img_r, r1, r2, cv2.INTER_LINEAR)


def rectify_points(cal: dict, pts, side: str) -> np.ndarray:
    if side == "left":
        return undistort_points(pts, cal["K1"], cal["D1"], cal["model"], cal["R1"], cal["P1"])
    return undistort_points(pts, cal["K2"], cal["D2"], cal["model"], cal["R2"], cal["P2"])


def rectification_errors(cal: dict, pairs: list) -> np.ndarray:
    """Pour chaque paire : moyenne de |y_gauche - y_droite| après rectification (px).
    Contrôle des guidelines 4.2 : un même point doit être sur la même ligne."""
    return np.array([float(np.mean(np.abs(rectify_points(cal, l["img_pts"], "left")[:, 1]
                                          - rectify_points(cal, r["img_pts"], "right")[:, 1])))
                     for l, r in pairs])


def triangulate(cal: dict, pts_l, pts_r) -> np.ndarray:
    """Points 3D (N,3) dans le repère caméra gauche RECTIFIÉ, à partir de pixels bruts."""
    X = cv2.triangulatePoints(cal["P1"], cal["P2"], rectify_points(cal, pts_l, "left").T,
                              rectify_points(cal, pts_r, "right").T)
    return (X[:3] / X[3]).T


def metric_errors(cal: dict, pairs: list) -> np.ndarray:
    """Pour chaque paire, RMS (m) entre les distances triangulées entre tous les coins et
    leurs vraies distances sur la mire."""
    out = []
    for l, r in pairs:
        X = triangulate(cal, l["img_pts"], r["img_pts"])
        iu = np.triu_indices(len(X), 1)
        d_est = np.linalg.norm(X[:, None] - X[None], axis=2)[iu]
        d_true = np.linalg.norm(l["obj_pts"][:, None] - l["obj_pts"][None], axis=2)[iu]
        out.append(float(np.sqrt(np.mean((d_est - d_true) ** 2))))
    return np.array(out)


def summary(cal: dict) -> str:
    rms = cal["rms"]
    lines = [
        f"modèle            : {cal['model']}, {cal['size'][0]}x{cal['size'][1]}",
        f"RMS mono G / D    : {rms[0]:.3f} / {rms[1]:.3f} px",
        f"RMS stéréo        : {rms[2]:.3f} px",
        f"baseline          : {baseline(cal) * 1000:.2f} mm",
        f"f rectifiée       : {f_rect(cal):.1f} px",
        f"T (G->D)          : {np.round(cal['T'].ravel() * 1000, 2)} mm",
        f"angle R           : {np.degrees(np.linalg.norm(cv2.Rodrigues(cal['R'])[0])):.2f} deg",
    ]
    if cal.get("T_gripper_camL") is not None:
        lines.append(f"main-oeil ({cal['hand_eye_method']}) : t = {np.round(cal['T_gripper_camL'][:3, 3] * 1000, 1)} mm")
    else:
        lines.append("main-oeil         : non calibrée")
    return "\n".join(lines)


# ======================================================================
# Fichiers
# ======================================================================
STEREO_KEYS = ("model", "size", "K1", "D1", "K2", "D2", "R", "T", "R1", "R2", "P1", "P2", "Q", "rms", "date")


def save_stereo(path, cal: dict) -> None:
    files.save_npz(path, **{k: cal[k] for k in STEREO_KEYS})


def save_hand_eye(path, T_gripper_camL: np.ndarray, method: str) -> None:
    files.save_npz(path, T_gripper_camL=T_gripper_camL, method=method,
                   date=dt.datetime.now().isoformat(timespec="seconds"))


def load(cfg: dict, hand_eye: bool = True) -> dict:
    """Calibration stéréo (calib.stereo de la config) + main-oeil si elle existe."""
    paths = cfg["calib"]
    cal = files.load_npz(paths["stereo"])
    cal["T_gripper_camL"], cal["hand_eye_method"] = None, ""
    he = files.resolve(paths["hand_eye"])
    if hand_eye and he.exists():
        h = files.load_npz(he)
        cal["T_gripper_camL"], cal["hand_eye_method"] = h["T_gripper_camL"], h["method"]
    return cal


# ======================================================================
# Main-oeil (eye-in-hand)
# ======================================================================
HAND_EYE = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def calibrate_hand_eye(T_bg: list, T_cb: list, method: str = "park") -> np.ndarray:
    """cv2.calibrateHandEye eye-in-hand. T_bg = T_base_gripper (FK), T_cb = T_cam_board (PnP).
    Renvoie T_gripper_cam."""
    if len(T_bg) != len(T_cb) or len(T_bg) < 3:
        raise ValueError("Au moins 3 paires de poses de même longueur sont requises")
    R, t = cv2.calibrateHandEye([T[:3, :3] for T in T_bg], [T[:3, 3].reshape(3, 1) for T in T_bg],
                                [T[:3, :3] for T in T_cb], [T[:3, 3].reshape(3, 1) for T in T_cb],
                                method=HAND_EYE[method])
    return make_T(R, t)


def fix_chessboard_flips(T_bg: list, T_cb: list, b: dict) -> list:
    """Damier : l'ordre des coins peut s'inverser (rotation de 180° de la mire) d'une vue à
    l'autre. Pour chaque vue, on garde la variante dont l'angle du mouvement caméra (relatif à
    la vue 0) est égal à celui du mouvement pince : invariant de AX = XB.
    Inutile avec une ChArUco (ids uniques)."""
    if b["type"] != "chessboard":
        return T_cb
    c = board_.center(b)
    flip = make_T(None, c) @ make_T(np.diag([-1.0, -1.0, 1.0])) @ make_T(None, -c)
    out = [T_cb[0]]
    for i in range(1, len(T_cb)):
        a = rot_angle_deg(invert_T(T_bg[0]) @ T_bg[i])
        cands = [T_cb[i], T_cb[i] @ flip]
        errs = [abs(rot_angle_deg(T_cb[0] @ invert_T(T)) - a) for T in cands]
        out.append(cands[int(np.argmin(errs))])
    return out


def _mean_rotation(Rs: list) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def hand_eye_consistency(T_bg: list, T_cb: list, T_gc: np.ndarray) -> dict:
    """La mire est fixe : T_base_board = T_bg @ T_gc @ T_cb doit être le même pour toutes les vues.
    Renvoie la dispersion en position (mm) et en rotation (deg)."""
    T_bb = [bg @ T_gc @ cb for bg, cb in zip(T_bg, T_cb)]
    p = np.array([T[:3, 3] for T in T_bb])
    p_mean = p.mean(axis=0)
    R_mean = _mean_rotation([T[:3, :3] for T in T_bb])
    d_pos = np.linalg.norm(p - p_mean, axis=1) * 1000
    d_rot = np.array([rot_angle_deg(T[:3, :3] @ R_mean.T) for T in T_bb])
    return {"pos_rms_mm": float(np.sqrt(np.mean(d_pos ** 2))), "pos_max_mm": float(d_pos.max()),
            "rot_rms_deg": float(np.sqrt(np.mean(d_rot ** 2))), "per_view_mm": d_pos,
            "T_base_board": make_T(R_mean, p_mean)}


def motion_diversity(T_bg: list) -> dict:
    """Variété des poses pince : angle max entre deux poses et répartition des axes de rotation.

    Guidelines 4.3 : rotations >= 30° sur plusieurs axes. `axis_spread` (0..1) vaut ~0 si
    toutes les rotations relatives tournent autour du même axe (cas dégénéré)."""
    n = len(T_bg)
    max_ang, axes = 0.0, []
    for i in range(n):
        for j in range(i + 1, n):
            Rij = T_bg[i][:3, :3].T @ T_bg[j][:3, :3]
            ang = rot_angle_deg(Rij)
            max_ang = max(max_ang, ang)
            if ang > 5:
                rv = cv2.Rodrigues(Rij)[0].ravel()
                axes.append(rv / np.linalg.norm(rv))
    spread = 0.0
    if len(axes) >= 2:
        A = np.array(axes)
        A = np.where((A @ A[0])[:, None] < 0, -A, A)  # l'axe et son opposé sont équivalents
        s = np.linalg.svd(A, compute_uv=False)
        spread = float(s[1] / s[0])
    return {"max_angle_deg": max_ang, "axis_spread": spread}


def refine_hand_eye_kinematics(fk, q_list: list, views: list, K, D, model: str, X0: np.ndarray,
                               T_bb0: np.ndarray, joints=(1, 2, 3), prior_deg: float = 5.0) -> dict:
    """Ajuste ensemble T_gripper_cam (X), la pose fixe de la mire T_base_board et des corrections
    d'offset dq (deg driver) sur les joints `joints`, en minimisant l'erreur de reprojection des
    coins de la mire à travers toute la chaîne FK(q + dq) · X · T_cam_board (Pradeep et al. 2014).

    fk : q (5 angles driver, deg) -> T_base_gripper. joints=() : X et la mire seuls (sans offsets).
    shoulder_pan (0) et wrist_roll (4) ne sont pas identifiables séparément : leurs offsets se
    confondent avec la rotation du repère base et celle de la caméra autour de la pince.
    Un a priori dq ~ N(0, prior_deg) évite les dérives quand les données sont peu informatives.
    """
    from scipy.optimize import least_squares

    joints = tuple(joints)

    def unpack(x):
        X = rvec_tvec_to_T(x[0:3], x[3:6])
        T_bb = rvec_tvec_to_T(x[6:9], x[9:12])
        dq = np.zeros(5)
        dq[list(joints)] = x[12:]
        return X, T_bb, dq

    def view_residuals(X, T_bb, dq, q, v):
        T_cb = invert_T(fk(q + dq) @ X) @ T_bb
        rvec = cv2.Rodrigues(np.ascontiguousarray(T_cb[:3, :3]))[0]
        return (project_points(v["obj_pts"], rvec, T_cb[:3, 3], K, D, model) - v["img_pts"]).ravel()

    def residuals(x):
        X, T_bb, dq = unpack(x)
        r = [view_residuals(X, T_bb, dq, q, v) for q, v in zip(q_list, views)]
        r.append(x[12:] / prior_deg)  # a priori : ~1 px pour prior_deg d'écart
        return np.concatenate(r)

    x0 = np.concatenate([cv2.Rodrigues(np.ascontiguousarray(X0[:3, :3]))[0].ravel(), X0[:3, 3],
                         cv2.Rodrigues(np.ascontiguousarray(T_bb0[:3, :3]))[0].ravel(), T_bb0[:3, 3],
                         np.zeros(len(joints))])
    sol = least_squares(residuals, x0, method="trf", x_scale="jac", max_nfev=2000)
    X, T_bb, dq = unpack(sol.x)
    per_view = np.array([np.sqrt(np.mean(view_residuals(X, T_bb, dq, q, v).reshape(-1, 2) ** 2 * 2))
                         for q, v in zip(q_list, views)])
    return {"X": X, "T_base_board": T_bb, "dq": dq, "per_view_px": per_view,
            "rms_px": float(np.sqrt(np.mean(per_view ** 2))), "success": bool(sol.success)}
