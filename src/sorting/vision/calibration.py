"""Calibration OpenCV : intrinsèque (Zhang / fisheye), stéréo, rectification, main-oeil.

Conventions
-----------
- Transformations 4x4 notées T_dest_src : p_dest = T_dest_src @ p_src.
- Modèle de caméra "pinhole" (cv2.calibrateCamera, distorsion radiale-tangentielle)
  ou "fisheye" (cv2.fisheye.*, objectifs grand-angle d'origine ~130°).
- Stéréo : (R, T) de cv2.stereoCalibrate, X_droite = R @ X_gauche + T,
  donc T_camR_camL = [R | T].
- Tous les résultats finissent dans UN fichier (config/calib/calibration.npz),
  chargé au démarrage par `load_calibration`.
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from sorting.geometry.transforms import invert_T, make_T, rvec_tvec_to_T

MODELS = ("pinhole", "fisheye")


# ======================================================================
# Mire
# ======================================================================
@dataclass
class Board:
    """Mire de calibration.

    type="chessboard" : `cols` x `rows` = coins INTÉRIEURS du damier.
    type="charuco"    : `cols` x `rows` = nombre de CASES ; `marker_size` et
                        `dictionary` décrivent les marqueurs ArUco.
    Les tailles sont en mètres et doivent être MESURÉES au pied à coulisse.
    """

    type: str = "chessboard"
    cols: int = 9
    rows: int = 6
    square_size: float = 0.025
    marker_size: float = 0.018
    dictionary: str = "DICT_5X5_100"
    legacy: bool = False  # ChArUco générée avec OpenCV < 4.6

    def __post_init__(self):
        if self.type not in ("chessboard", "charuco"):
            raise ValueError(f"type de mire inconnu : {self.type}")
        self._charuco = None
        self._detector = None

    # --- géométrie ---
    def object_points(self) -> np.ndarray:
        """Tous les coins de la mire dans son repère (z = 0), forme (N, 3), indexés par id."""
        if self.type == "chessboard":
            grid = np.mgrid[0:self.cols, 0:self.rows].T.reshape(-1, 2)
            pts = np.zeros((len(grid), 3), np.float64)
            pts[:, :2] = grid * self.square_size
            return pts
        return np.asarray(self.charuco_board().getChessboardCorners(), np.float64).reshape(-1, 3)

    @property
    def center(self) -> np.ndarray:
        return self.object_points().mean(axis=0)

    # --- ChArUco ---
    def charuco_board(self):
        if self._charuco is None:
            d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
            self._charuco = cv2.aruco.CharucoBoard((self.cols, self.rows), self.square_size, self.marker_size, d)
            self._charuco.setLegacyPattern(self.legacy)
        return self._charuco

    def charuco_image(self, px_per_m: float, margin_px: int = 0) -> np.ndarray:
        """Image de la mire à imprimer (px_per_m = résolution d'impression)."""
        w = int(round(self.cols * self.square_size * px_per_m))
        h = int(round(self.rows * self.square_size * px_per_m))
        return self.charuco_board().generateImage((w + 2 * margin_px, h + 2 * margin_px), marginSize=margin_px)

    # --- détection ---
    def detect(self, img: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Renvoie (ids (N,), points image (N, 2) sous-pixel) ou None si mire absente."""
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if self.type == "chessboard":
            return self._detect_chessboard(gray)
        return self._detect_charuco(gray)

    def _detect_chessboard(self, gray):
        size = (self.cols, self.rows)
        # Détecteur "SB" (secteurs) : plus précis et plus robuste au flou et à la distorsion
        ok, corners = cv2.findChessboardCornersSB(gray, size, cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
        if not ok:
            ok, corners = cv2.findChessboardCorners(
                gray, size, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if not ok:
                return None
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-4)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit)
        pts = corners.reshape(-1, 2).astype(np.float64)
        return np.arange(len(pts)), pts

    def _detect_charuco(self, gray):
        if self._detector is None:
            self._detector = cv2.aruco.CharucoDetector(self.charuco_board())
        corners, ids, _, _ = self._detector.detectBoard(gray)
        if ids is None or len(ids) < 6:  # 6 coins minimum pour une pose fiable
            return None
        return ids.ravel().astype(int), corners.reshape(-1, 2).astype(np.float64)


def board_from_config(cfg: dict) -> Board:
    return Board(**cfg)


# ======================================================================
# Vues détectées
# ======================================================================
@dataclass
class View:
    """Une image où la mire a été détectée."""

    name: str
    ids: np.ndarray       # (N,)
    img_pts: np.ndarray   # (N, 2) pixels
    obj_pts: np.ndarray   # (N, 3) repère mire


def detect_views(images: Iterable[tuple[str, np.ndarray]], board: Board, verbose: bool = True
                 ) -> tuple[list[View], tuple[int, int]]:
    """Détecte la mire dans chaque image. Renvoie (vues trouvées, taille image (w, h))."""
    obj_all = board.object_points()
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
        det = board.detect(img)
        if det is None:
            if verbose:
                print(f"  {name}: mire NON détectée")
            continue
        ids, pts = det
        views.append(View(name, ids, pts, obj_all[ids]))
        if verbose:
            print(f"  {name}: {len(ids)} coins")
    return views, size


# ======================================================================
# Fonctions communes pinhole / fisheye
# ======================================================================
def project_points(obj: np.ndarray, rvec, tvec, K, D, model: str) -> np.ndarray:
    """Projette des points 3D (N,3) -> pixels (N,2)."""
    obj = np.asarray(obj, np.float64).reshape(-1, 1, 3)
    if model == "fisheye":
        img, _ = cv2.fisheye.projectPoints(obj, np.ascontiguousarray(rvec, np.float64).reshape(3, 1),
                                           np.ascontiguousarray(tvec, np.float64).reshape(3, 1), K, D)
    else:
        img, _ = cv2.projectPoints(obj, np.ascontiguousarray(rvec, np.float64), np.ascontiguousarray(tvec, np.float64), K, D)
    return img.reshape(-1, 2)


def undistort_points(pts: np.ndarray, K, D, model: str, R=None, P=None) -> np.ndarray:
    """Pixels (N,2) -> coordonnées normalisées (P=None) ou pixels rectifiés (R, P donnés)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    if model == "fisheye":
        out = cv2.fisheye.undistortPoints(pts, K, D, R=R, P=P)
    else:
        out = cv2.undistortPoints(pts, K, D, R=R, P=P)
    return out.reshape(-1, 2)


def board_pose(view: View, K, D, model: str) -> tuple[np.ndarray, float]:
    """Pose de la mire dans le repère caméra (T_cam_board) et erreur de reprojection RMS (px).

    PnP sur les points normalisés (K = I, sans distorsion) : marche pour les deux modèles.
    """
    if len(view.img_pts) < 4:
        return np.eye(4), float("inf")
    norm = undistort_points(view.img_pts, K, D, model)
    flag = cv2.SOLVEPNP_IPPE
    ok, rvec, tvec = cv2.solvePnP(view.obj_pts, norm, np.eye(3), None, flags=flag)
    if not ok:
        raise RuntimeError(f"solvePnP a échoué sur {view.name}")
    rvec, tvec = cv2.solvePnPRefineLM(view.obj_pts, norm, np.eye(3), None, rvec, tvec)
    err = project_points(view.obj_pts, rvec, tvec, K, D, model) - view.img_pts
    rms = float(np.sqrt(np.mean(np.sum(err ** 2, axis=1))))
    # Mire partiellement visible : coins presque alignés -> pose indéterminée (NaN, ou
    # mire « derrière » la caméra). Erreur infinie pour que l'appelant ignore la vue.
    sv = np.linalg.svd(view.obj_pts[:, :2] - view.obj_pts[:, :2].mean(axis=0), compute_uv=False)
    if not (np.isfinite(rms) and np.all(np.isfinite(tvec)) and tvec[2] > 0 and sv[1] > 0.1 * sv[0]):
        rms = float("inf")
    return rvec_tvec_to_T(rvec, tvec), rms


# ======================================================================
# Calibration intrinsèque
# ======================================================================
@dataclass
class MonoCalib:
    model: str
    size: tuple[int, int]
    K: np.ndarray
    D: np.ndarray
    rms: float
    view_names: list[str]
    view_errors: np.ndarray
    rejected: list[tuple[str, float]] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, model=self.model, size=np.array(self.size), K=self.K, D=self.D, rms=self.rms,
                 view_names=np.array(self.view_names), view_errors=self.view_errors,
                 rejected=np.array([f"{n}:{e:.3f}" for n, e in self.rejected]))

    @classmethod
    def load(cls, path: str | Path) -> "MonoCalib":
        d = np.load(path, allow_pickle=False)
        rej = [(s.rsplit(":", 1)[0], float(s.rsplit(":", 1)[1])) for s in d["rejected"].tolist()]
        return cls(str(d["model"]), tuple(int(v) for v in d["size"]), d["K"], d["D"], float(d["rms"]),
                   d["view_names"].tolist(), d["view_errors"], rej)


def _calibrate_once(views: list[View], size, model: str, rational: bool):
    if model == "fisheye":
        obj = [v.obj_pts.reshape(1, -1, 3).astype(np.float64) for v in views]
        img = [v.img_pts.reshape(1, -1, 2).astype(np.float64) for v in views]
        flags = cv2.fisheye.CALIB_RECOMPUTE_EXTRINSIC | cv2.fisheye.CALIB_FIX_SKEW
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
        rms, K, D, rvecs, tvecs = cv2.fisheye.calibrate(obj, img, size, None, None, flags=flags, criteria=crit)
    else:
        obj = [v.obj_pts.astype(np.float32) for v in views]
        img = [v.img_pts.reshape(-1, 1, 2).astype(np.float32) for v in views]
        flags = cv2.CALIB_RATIONAL_MODEL if rational else 0
        rms, K, D, rvecs, tvecs = cv2.calibrateCamera(obj, img, size, None, None, flags=flags)
    errs = np.array([
        np.sqrt(np.mean(np.sum((project_points(v.obj_pts, r, t, K, D, model) - v.img_pts) ** 2, axis=1)))
        for v, r, t in zip(views, rvecs, tvecs)])
    return float(rms), K, D, errs


def calibrate_mono(views: list[View], size: tuple[int, int], model: str = "pinhole", rational: bool = False,
                   reject_factor: float = 2.0, min_views: int = 10, verbose: bool = True) -> MonoCalib:
    """Calibration intrinsèque avec rejet itératif des vues aberrantes.

    À chaque tour, la pire vue est retirée si son erreur dépasse `reject_factor` x la
    médiane, puis on recalibre (guidelines 4.1 : retirer les vues nettement pires).
    """
    if model not in MODELS:
        raise ValueError(f"modèle inconnu : {model}")
    views = list(views)
    if len(views) < min_views:
        print(f"  ATTENTION : {len(views)} vues seulement (>= {min_views} conseillées)")
    if len(views) < 4:
        raise ValueError("Au moins 4 vues sont nécessaires")
    rejected = []
    while True:
        rms, K, D, errs = _calibrate_once(views, size, model, rational)
        worst = int(np.argmax(errs))
        thr = reject_factor * float(np.median(errs))
        if errs[worst] <= thr or len(views) - 1 < max(min_views, 4):
            break
        if verbose:
            print(f"  rejet {views[worst].name} : {errs[worst]:.3f} px > {thr:.3f} px (RMS global {rms:.3f})")
        rejected.append((views[worst].name, float(errs[worst])))
        views.pop(worst)
    return MonoCalib(model, tuple(size), K, D, rms, [v.name for v in views], errs, rejected)


def coverage(views: list[View], size: tuple[int, int], grid: tuple[int, int] = (8, 6)) -> tuple[float, np.ndarray]:
    """Fraction des cases d'une grille grid (sur l'image) contenant au moins un coin."""
    w, h = size
    occ = np.zeros(grid[::-1], bool)
    for v in views:
        gx = np.clip((v.img_pts[:, 0] / w * grid[0]).astype(int), 0, grid[0] - 1)
        gy = np.clip((v.img_pts[:, 1] / h * grid[1]).astype(int), 0, grid[1] - 1)
        occ[gy, gx] = True
    return float(occ.mean()), occ


def coverage_image(views: list[View], size: tuple[int, int]) -> np.ndarray:
    """Image noire où sont dessinés tous les coins détectés : montre les zones non couvertes."""
    w, h = size
    img = np.zeros((h, w, 3), np.uint8)
    for i, v in enumerate(views):
        color = tuple(int(c) for c in cv2.applyColorMap(np.uint8([[int(255 * i / max(1, len(views) - 1))]]),
                                                        cv2.COLORMAP_JET)[0, 0])
        for x, y in v.img_pts:
            cv2.circle(img, (int(x), int(y)), 4, color, -1)
    return img


def undistort_image(img: np.ndarray, K, D, model: str, balance: float = 0.0) -> np.ndarray:
    """Image redressée (pour contrôle visuel : les lignes droites doivent être droites)."""
    h, w = img.shape[:2]
    if model == "fisheye":
        newK = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D, (w, h), np.eye(3), balance=balance)
        m1, m2 = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), newK, (w, h), cv2.CV_16SC2)
    else:
        newK, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), balance)
        m1, m2 = cv2.initUndistortRectifyMap(K, D, None, newK, (w, h), cv2.CV_16SC2)
    return cv2.remap(img, m1, m2, cv2.INTER_LINEAR)


# ======================================================================
# Stéréo
# ======================================================================
def match_stereo_views(left: list[View], right: list[View], min_common: int = 6
                       ) -> list[tuple[View, View]]:
    """Associe les vues gauche/droite de même nom de paire et garde les coins communs.

    Le nom de paire est le numéro final du fichier (left_0007 <-> right_0007).
    Damier : si l'ordre des coins est inversé entre G et D (ambiguïté de 180°),
    l'ordre de droite est retourné pour correspondre.
    """
    def key(v: View) -> str:
        return v.name.rsplit("_", 1)[-1].split(".")[0]

    rmap = {key(v): v for v in right}
    pairs = []
    for vl in left:
        vr = rmap.get(key(vl))
        if vr is None:
            continue
        common, il, ir = np.intersect1d(vl.ids, vr.ids, return_indices=True)
        if len(common) < min_common:
            continue
        pl, pr = vl.img_pts[il], vr.img_pts[ir]
        if np.array_equal(vl.ids, np.arange(len(vl.ids))) and len(vl.ids) == len(vr.ids):
            # damier : même orientation attendue (axes parallèles)
            if np.dot(pl[-1] - pl[0], pr[-1] - pr[0]) < 0:
                pr = pr[::-1].copy()
        obj = vl.obj_pts[il]
        pairs.append((View(vl.name, common, pl, obj), View(vr.name, common, pr, obj)))
    return pairs


@dataclass
class Calibration:
    """Tout ce que le pipeline charge au démarrage (un seul fichier)."""

    model: str
    size: tuple[int, int]
    K1: np.ndarray
    D1: np.ndarray
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray            # rotation gauche -> droite
    T: np.ndarray            # translation gauche -> droite (m)
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    rms_left: float = float("nan")
    rms_right: float = float("nan")
    rms_stereo: float = float("nan")
    T_gripper_camL: np.ndarray | None = None   # main-oeil (None tant que non calibré)
    hand_eye_method: str = ""
    date: str = ""
    _maps: tuple | None = None

    # --- dérivés ---
    @property
    def baseline(self) -> float:
        return float(np.linalg.norm(self.T))

    @property
    def T_camR_camL(self) -> np.ndarray:
        return make_T(self.R, self.T)

    @property
    def T_gripper_camR(self) -> np.ndarray | None:
        if self.T_gripper_camL is None:
            return None
        return self.T_gripper_camL @ invert_T(self.T_camR_camL)

    @property
    def E(self) -> np.ndarray:
        return skew(self.T.ravel()) @ self.R

    @property
    def F(self) -> np.ndarray:
        """F = K2^-T [t]x R K1^-1, valable sur les pixels NON distordus (cours EP6, 7.1)."""
        return fundamental_from_calib(self.K1, self.K2, self.R, self.T)

    @property
    def f_rect(self) -> float:
        return float(self.P1[0, 0])

    # --- rectification ---
    def rectify_maps(self):
        if self._maps is None:
            if self.model == "fisheye":
                init = cv2.fisheye.initUndistortRectifyMap
            else:
                init = cv2.initUndistortRectifyMap
            m1 = init(self.K1, self.D1, self.R1, self.P1, self.size, cv2.CV_32FC1)
            m2 = init(self.K2, self.D2, self.R2, self.P2, self.size, cv2.CV_32FC1)
            self._maps = (m1, m2)
        return self._maps

    def rectify(self, img_l: np.ndarray, img_r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        (l1, l2), (r1, r2) = self.rectify_maps()
        return (cv2.remap(img_l, l1, l2, cv2.INTER_LINEAR), cv2.remap(img_r, r1, r2, cv2.INTER_LINEAR))

    def rectify_points(self, pts: np.ndarray, side: str) -> np.ndarray:
        if side == "left":
            return undistort_points(pts, self.K1, self.D1, self.model, self.R1, self.P1)
        return undistort_points(pts, self.K2, self.D2, self.model, self.R2, self.P2)

    # --- E/S ---
    _FIELDS = ("K1", "D1", "K2", "D2", "R", "T", "R1", "R2", "P1", "P2", "Q")

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        extra = {} if self.T_gripper_camL is None else {"T_gripper_camL": self.T_gripper_camL}
        np.savez(path, model=self.model, size=np.array(self.size),
                 rms=np.array([self.rms_left, self.rms_right, self.rms_stereo]),
                 hand_eye_method=self.hand_eye_method, date=self.date or _dt.datetime.now().isoformat(timespec="seconds"),
                 **{k: getattr(self, k) for k in self._FIELDS}, **extra)

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        d = np.load(path, allow_pickle=False)
        rms = d["rms"]
        return cls(str(d["model"]), tuple(int(v) for v in d["size"]), *(d[k] for k in cls._FIELDS),
                   rms_left=float(rms[0]), rms_right=float(rms[1]), rms_stereo=float(rms[2]),
                   T_gripper_camL=d["T_gripper_camL"] if "T_gripper_camL" in d.files else None,
                   hand_eye_method=str(d["hand_eye_method"]), date=str(d["date"]))

    def summary(self) -> str:
        lines = [
            f"modèle            : {self.model}, {self.size[0]}x{self.size[1]}",
            f"RMS mono G / D    : {self.rms_left:.3f} / {self.rms_right:.3f} px",
            f"RMS stéréo        : {self.rms_stereo:.3f} px",
            f"baseline          : {self.baseline * 1000:.2f} mm",
            f"f rectifiée       : {self.f_rect:.1f} px",
            f"T (G->D)          : {np.round(self.T.ravel() * 1000, 2)} mm",
            f"angle R           : {np.degrees(np.linalg.norm(cv2.Rodrigues(self.R)[0])):.2f} deg",
        ]
        if self.T_gripper_camL is not None:
            lines.append(f"main-oeil ({self.hand_eye_method}) : t = {np.round(self.T_gripper_camL[:3, 3] * 1000, 1)} mm")
        else:
            lines.append("main-oeil         : non calibrée")
        return "\n".join(lines)


def skew(t) -> np.ndarray:
    x, y, z = np.asarray(t, float).ravel()
    return np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])


def fundamental_from_calib(K1, K2, R, T) -> np.ndarray:
    F = np.linalg.inv(K2).T @ skew(T) @ R @ np.linalg.inv(K1)
    return F / F[2, 2]


def stereo_calibrate(pairs: list[tuple[View, View]], left: MonoCalib, right: MonoCalib,
                     alpha: float = 0.0) -> Calibration:
    """cv2.stereoCalibrate (intrinsèques figés) puis cv2.stereoRectify."""
    if left.model != right.model or left.size != right.size:
        raise ValueError("Les deux caméras doivent avoir le même modèle et la même résolution")
    model, size = left.model, left.size
    K1, D1, K2, D2 = left.K, left.D, right.K, right.D
    if model == "fisheye":
        # cv2.fisheye.stereoCalibrate exige le même nombre de coins dans toutes les vues
        # (faux avec une ChArUco partiellement visible). Intrinsèques figés : on passe en
        # coordonnées normalisées (distorsion retirée) et on résout R, T avec le modèle
        # sténopé sans distorsion, qui accepte des vues de tailles différentes.
        obj = [l.obj_pts.astype(np.float32) for l, _ in pairs]
        p1 = [undistort_points(l.img_pts, K1, D1, model).reshape(-1, 1, 2).astype(np.float32) for l, _ in pairs]
        p2 = [undistort_points(r.img_pts, K2, D2, model).reshape(-1, 1, 2).astype(np.float32) for _, r in pairs]
        I3, D0 = np.eye(3), np.zeros(5)
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-12)
        rms_n, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(obj, p1, p2, I3, D0, I3.copy(), D0.copy(), size,
                                                            criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC)
        rms = rms_n * float(np.mean([K1[0, 0], K1[1, 1], K2[0, 0], K2[1, 1]]))  # -> pixels (approx.)
        # balance (0..1) joue le rôle de alpha pour le fisheye
        R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(K1, D1, K2, D2, size, R, T, cv2.CALIB_ZERO_DISPARITY,
                                                      newImageSize=size, balance=alpha, fov_scale=1.0)
    else:
        obj = [l.obj_pts.astype(np.float32) for l, _ in pairs]
        p1 = [l.img_pts.reshape(-1, 1, 2).astype(np.float32) for l, _ in pairs]
        p2 = [r.img_pts.reshape(-1, 1, 2).astype(np.float32) for _, r in pairs]
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 200, 1e-9)
        rms, _, _, _, _, R, T, _, _ = cv2.stereoCalibrate(obj, p1, p2, K1, D1, K2, D2, size,
                                                          criteria=crit, flags=cv2.CALIB_FIX_INTRINSIC)
        R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(K1, D1, K2, D2, size, R, T,
                                                    flags=cv2.CALIB_ZERO_DISPARITY, alpha=alpha)
    return Calibration(model, size, K1, D1, K2, D2, np.asarray(R, float), np.asarray(T, float).reshape(3, 1),
                       R1, R2, P1, P2, Q, left.rms, right.rms, float(rms),
                       date=_dt.datetime.now().isoformat(timespec="seconds"))


def rectification_errors(calib: Calibration, pairs: list[tuple[View, View]]) -> np.ndarray:
    """Pour chaque paire : moyenne de |y_gauche - y_droite| après rectification (px).

    Contrôle des guidelines 4.2 : un même point doit être sur la même ligne.
    """
    out = []
    for l, r in pairs:
        yl = calib.rectify_points(l.img_pts, "left")[:, 1]
        yr = calib.rectify_points(r.img_pts, "right")[:, 1]
        out.append(float(np.mean(np.abs(yl - yr))))
    return np.array(out)


def triangulate(calib: Calibration, pts_l: np.ndarray, pts_r: np.ndarray) -> np.ndarray:
    """Points 3D (N,3) dans le repère caméra gauche RECTIFIÉ, à partir de pixels bruts."""
    ul = calib.rectify_points(pts_l, "left").T
    ur = calib.rectify_points(pts_r, "right").T
    X = cv2.triangulatePoints(calib.P1, calib.P2, ul, ur)
    return (X[:3] / X[3]).T


def metric_errors(calib: Calibration, pairs: list[tuple[View, View]]) -> np.ndarray:
    """Erreur 3D sur des distances connues : pour chaque paire, RMS (m) entre les distances
    triangulées entre tous les coins et leurs vraies distances sur la mire."""
    out = []
    for l, r in pairs:
        X = triangulate(calib, l.img_pts, r.img_pts)
        iu = np.triu_indices(len(X), 1)
        d_est = np.linalg.norm(X[:, None] - X[None], axis=2)[iu]
        d_true = np.linalg.norm(l.obj_pts[:, None] - l.obj_pts[None], axis=2)[iu]
        out.append(float(np.sqrt(np.mean((d_est - d_true) ** 2))))
    return np.array(out)


def load_calibration(path: str | Path) -> Calibration:
    return Calibration.load(path)


# ======================================================================
# Main-oeil (eye-in-hand)
# ======================================================================
HAND_EYE_METHODS = {
    "tsai": cv2.CALIB_HAND_EYE_TSAI,
    "park": cv2.CALIB_HAND_EYE_PARK,
    "horaud": cv2.CALIB_HAND_EYE_HORAUD,
    "andreff": cv2.CALIB_HAND_EYE_ANDREFF,
    "daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS,
}


def rot_angle_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R[:3, :3]) - 1) / 2, -1, 1))))


def fix_chessboard_flips(T_bg: list[np.ndarray], T_cb: list[np.ndarray], board: Board) -> list[np.ndarray]:
    """Damier : l'ordre des coins peut s'inverser (rotation de 180° de la mire) d'une vue à
    l'autre. Pour chaque vue, on garde la variante dont l'angle du mouvement caméra
    (relatif à la vue 0) est égal à celui du mouvement pince : invariant de AX = XB.
    Inutile avec une ChArUco (ids uniques)."""
    if board.type != "chessboard":
        return T_cb
    c = board.center
    flip = make_T(None, c) @ make_T(np.diag([-1.0, -1.0, 1.0])) @ make_T(None, -c)
    out = [T_cb[0]]
    for i in range(1, len(T_cb)):
        a = rot_angle_deg(invert_T(T_bg[0]) @ T_bg[i])
        cands = [T_cb[i], T_cb[i] @ flip]
        errs = [abs(rot_angle_deg(T_cb[0] @ invert_T(T)) - a) for T in cands]
        out.append(cands[int(np.argmin(errs))])
    return out


def _mean_rotation(Rs: list[np.ndarray]) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.sum(Rs, axis=0))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1
        R = U @ Vt
    return R


def hand_eye_consistency(T_bg: list[np.ndarray], T_cb: list[np.ndarray], T_gc: np.ndarray) -> dict:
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


def calibrate_hand_eye(T_bg: list[np.ndarray], T_cb: list[np.ndarray], method: str = "park") -> np.ndarray:
    """cv2.calibrateHandEye eye-in-hand. T_bg = T_base_gripper (FK), T_cb = T_cam_board (PnP).
    Renvoie T_gripper_cam."""
    if len(T_bg) != len(T_cb) or len(T_bg) < 3:
        raise ValueError("Au moins 3 paires de poses de même longueur sont requises")
    R, t = cv2.calibrateHandEye([T[:3, :3] for T in T_bg], [T[:3, 3].reshape(3, 1) for T in T_bg],
                                [T[:3, :3] for T in T_cb], [T[:3, 3].reshape(3, 1) for T in T_cb],
                                method=HAND_EYE_METHODS[method])
    return make_T(R, t)


def motion_diversity(T_bg: list[np.ndarray]) -> dict:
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


# ======================================================================
# Calibration cinématique + main-oeil (ajustement de faisceaux)
# ======================================================================
def refine_hand_eye_kinematics(fk, q_list: list[np.ndarray], views: list[View], K, D, model: str,
                               X0: np.ndarray, T_bb0: np.ndarray, joints: tuple[int, ...] = (1, 2, 3),
                               prior_deg: float = 5.0) -> dict:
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
        return (project_points(v.obj_pts, rvec, T_cb[:3, 3], K, D, model) - v.img_pts).ravel()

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
