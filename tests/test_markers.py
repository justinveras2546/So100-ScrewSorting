"""Marqueurs ArUco des bacs (sans matériel) : on dessine un marqueur à une pose connue dans une
image de synthèse (sténopé ou fisheye de la vraie calibration), puis on vérifie la pose estimée
et le point de dépose dans le repère base."""

import cv2
import numpy as np
import pytest

from lib import calib, files, kin, markers
from lib.geom import invert_T, make_T, rot_x, rot_z, transform_points

SIZE = 0.040
DICT, ID = "DICT_4X4_50", 3


def render_marker(img, T_cam_marker, K, D, model, size=SIZE, dictionary=DICT, marker_id=ID, margin=0.25):
    """Dessine le marqueur (avec une marge blanche de `margin` x côté) dans img, vu depuis une
    caméra (K, D, model) : pour chaque pixel, rayon -> intersection avec le plan du marqueur."""
    n_px = 400
    tex = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)),
                                        marker_id, n_px)
    pad = int(n_px * margin)
    tex = cv2.copyMakeBorder(tex, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    half = size * (0.5 + margin)  # demi-côté de la zone dessinée (m)
    h, w = img.shape[:2]
    v, u = np.mgrid[0:h, 0:w]
    rays = calib.undistort_points(np.column_stack([u.ravel(), v.ravel()]).astype(float), K, D, model)
    rays = np.column_stack([rays, np.ones(len(rays))])
    R, t = T_cam_marker[:3, :3], T_cam_marker[:3, 3]
    n = R[:, 2]
    s = (n @ t) / (rays @ n)
    P = (rays * s[:, None] - t) @ R  # points du plan, repère marqueur
    col = (P[:, 0] + half) / (2 * half) * tex.shape[1]
    row = (half - P[:, 1]) / (2 * half) * tex.shape[0]  # y du marqueur vers le haut du motif
    ok = (s > 0) & (col >= 0) & (col < tex.shape[1]) & (row >= 0) & (row < tex.shape[0])
    out = img.copy()
    val = tex[row[ok].astype(int), col[ok].astype(int)]
    out.reshape(-1, out.shape[2] if out.ndim == 3 else 1)[ok] = val[:, None]
    return out


def _check(T_true, T_est, tol_mm, tol_deg):
    assert np.linalg.norm(T_est[:3, 3] - T_true[:3, 3]) * 1000 < tol_mm
    dR = T_est[:3, :3] @ T_true[:3, :3].T
    assert np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))) < tol_deg


def test_marker_pose_pinhole():
    K = np.array([[1150.0, 0, 960], [0, 1150, 540], [0, 0, 1]])
    T = make_T(rot_x(160) @ rot_z(25), [0.03, -0.02, 0.25])  # marqueur incliné de 20°, face à la caméra
    img = render_marker(np.full((1080, 1920, 3), 170, np.uint8), T, K, np.zeros(5), "pinhole")
    found = markers.detect(img, DICT)
    assert list(found) == [ID]
    T_est, err = markers.pose(found[ID], SIZE, K, np.zeros(5), "pinhole")
    assert err < 0.5
    _check(T, T_est, 1.0, 1.5)


def test_marker_pose_fisheye_real_calibration():
    cal = calib.load(files.load_config(), hand_eye=False)
    T = make_T(rot_x(150) @ rot_z(-40), [-0.05, 0.03, 0.22])
    img = render_marker(np.full((cal["size"][1], cal["size"][0], 3), 170, np.uint8), T, cal["K1"], cal["D1"], cal["model"])
    found = markers.detect(img, DICT)
    T_est, err = markers.pose(found[ID], SIZE, cal["K1"], cal["D1"], cal["model"])
    assert err < 0.5
    _check(T, T_est, 1.5, 2.0)


def test_find_bin_drop_point_in_base_frame():
    """Chaîne complète FK . main-oeil . PnP : le point de dépose doit tomber là où on a posé le bac."""
    pytest.importorskip("ikpy")
    cfg = files.load_config()
    cal = calib.load(cfg)
    if cal["T_gripper_camL"] is None:
        pytest.skip("pas de calibration main-oeil")
    k_, X = kin.load(cfg["robot"]["kinematics"]), cal["T_gripper_camL"]
    q = np.array([19.0, -40.0, -6.0, 100.0, 102.0])
    T_bc = kin.fk(k_, q) @ X
    # marqueur collé sur le dessus d'un bac de 55 mm posé sur la table (z = 41 mm), là où l'axe
    # optique coupe ce plan, tourné de 30°
    z_top = 0.041 + 0.055
    c = T_bc[:3, 3] + T_bc[:3, 2] * (z_top - T_bc[2, 3]) / T_bc[2, 2]
    T_bm = make_T(rot_z(30), c)
    img = render_marker(np.full((cal["size"][1], cal["size"][0], 3), 170, np.uint8), invert_T(T_bc) @ T_bm,
                        cal["K1"], cal["D1"], cal["model"])
    bcfg = {"dictionary": DICT, "marker_size": SIZE,
            "drop_margin": 0.02, "boxes": {"vis": {"id": ID, "offset_mm": [-70.0, 0.0, 0.0]}}}
    b = markers.find_bin(img, q, cal, k_, X, np.zeros(3), bcfg, "vis", verbose=False)
    assert b is not None
    truth = transform_points(T_bm, [-0.070, 0.0, 0.0])[0]
    assert np.linalg.norm(b["drop"] - truth) * 1000 < 3.0
    assert abs((b["yaw"] - 30 + 180) % 360 - 180) < 2.0
    assert b["drop_height"] is None and abs(b["drop_z"] - (z_top + 0.02)) * 1000 < 3.0  # hauteur lue sur le marqueur
    # marqueur absent ou classe sans bac : None
    assert markers.find_bin(np.full_like(img, 170), q, cal, k_, X, np.zeros(3), bcfg, "vis", verbose=False) is None
    assert markers.find_bin(img, q, cal, k_, X, np.zeros(3), bcfg, "ecrou", verbose=False) is None


def test_find_bin_stereo_pose():
    """Marqueur vu par les deux caméras : coins triangulés (calibration stéréo réelle), pose
    plus juste en distance que la gauche seule, et même point de dépose."""
    pytest.importorskip("ikpy")
    cfg = files.load_config()
    cal = calib.load(cfg)
    if cal["T_gripper_camL"] is None:
        pytest.skip("pas de calibration main-oeil")
    k_, X = kin.load(cfg["robot"]["kinematics"]), cal["T_gripper_camL"]
    q = np.array([19.0, -40.0, -6.0, 100.0, 102.0])
    T_bc = kin.fk(k_, q) @ X
    z_top = 0.041 + 0.037
    c = T_bc[:3, 3] + T_bc[:3, 2] * (z_top - T_bc[2, 3]) / T_bc[2, 2]
    T_bm = make_T(rot_z(-20), c)
    T_cm = invert_T(T_bc) @ T_bm
    blank = np.full((cal["size"][1], cal["size"][0], 3), 170, np.uint8)
    img_l = render_marker(blank, T_cm, cal["K1"], cal["D1"], cal["model"])
    img_r = render_marker(blank, make_T(cal["R"], cal["T"]) @ T_cm, cal["K2"], cal["D2"], cal["model"])

    T_s, fit = markers.pose_stereo(markers.detect(img_l)[ID], markers.detect(img_r)[ID], SIZE, cal)
    assert fit < 1.0
    _check(T_cm, T_s, 1.5, 2.0)

    bcfg = {"dictionary": DICT, "marker_size": SIZE, "drop_margin": 0.04,
            "boxes": {"vis": {"id": ID, "offset_mm": [-64.3, 0.0, 0.0]}}}
    b = markers.find_bin(img_l, q, cal, k_, X, np.zeros(3), bcfg, "vis", verbose=False, img_r=img_r)
    assert b["method"] == "stéréo"
    truth = transform_points(T_bm, [-0.0643, 0.0, 0.0])[0]
    assert np.linalg.norm(b["drop"] - truth) * 1000 < 3.0
    # sans l'image droite : repli sur la gauche seule
    assert markers.find_bin(img_l, q, cal, k_, X, np.zeros(3), bcfg, "vis", verbose=False)["method"] == "gauche seule"


def test_find_bin_right_only():
    """Marqueur vu seulement par la caméra droite (bac au bord de la vue) : PnP à droite,
    ramenée au repère gauche par la calibration stéréo, même point de dépose."""
    pytest.importorskip("ikpy")
    cfg = files.load_config()
    cal = calib.load(cfg)
    if cal["T_gripper_camL"] is None:
        pytest.skip("pas de calibration main-oeil")
    k_, X = kin.load(cfg["robot"]["kinematics"]), cal["T_gripper_camL"]
    q = np.array([19.0, -40.0, -6.0, 100.0, 102.0])
    T_bc = kin.fk(k_, q) @ X
    z_top = 0.041 + 0.037
    c = T_bc[:3, 3] + T_bc[:3, 2] * (z_top - T_bc[2, 3]) / T_bc[2, 2]
    T_bm = make_T(rot_z(15), c)
    T_cm = invert_T(T_bc) @ T_bm
    blank = np.full((cal["size"][1], cal["size"][0], 3), 170, np.uint8)
    img_r = render_marker(blank, make_T(cal["R"], cal["T"]) @ T_cm, cal["K2"], cal["D2"], cal["model"])
    bcfg = {"dictionary": DICT, "drop_margin": 0.04,
            "boxes": {ID: {"marker_size": SIZE, "offset_mm": [0.0, 75.0, 0.0]}}}
    b = markers.find_bin(blank, q, cal, k_, X, np.zeros(3), bcfg, ID, verbose=False, img_r=img_r)
    assert b is not None and b["method"] == "droite seule"
    truth = transform_points(T_bm, [0.0, 0.075, 0.0])[0]
    assert np.linalg.norm(b["drop"] - truth) * 1000 < 3.0
