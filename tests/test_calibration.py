"""Tests synthétiques de la calibration (sans matériel) : on génère des vues parfaites
d'une mire avec une caméra connue, puis on vérifie qu'OpenCV retrouve les paramètres."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sorting.geometry.transforms import invert_T, make_T, rot_x, rot_y, rot_z  # noqa: E402
from sorting.vision.calibration import (Board, View, board_pose, calibrate_hand_eye, calibrate_mono,  # noqa: E402
                                        fix_chessboard_flips, hand_eye_consistency, project_points,
                                        rectification_errors, stereo_calibrate, match_stereo_views)

SIZE = (1920, 1080)
K = np.array([[1250.0, 0, 960], [0, 1250, 540], [0, 0, 1]])
BOARD = Board(cols=9, rows=6, square_size=0.025)


def _random_cam_poses(rng, n):
    """Poses caméra -> mire variées (T_cam_board), mire entière dans l'image."""
    out = []
    while len(out) < n:
        R = rot_x(rng.uniform(-35, 35)) @ rot_y(rng.uniform(-35, 35)) @ rot_z(rng.uniform(-30, 30))
        t = np.array([rng.uniform(-0.08, 0.0), rng.uniform(-0.06, 0.0), rng.uniform(0.25, 0.40)])
        T = make_T(R, t)
        pts = project_points(BOARD.object_points(), cv2.Rodrigues(R)[0], t, K, np.zeros(5), "pinhole")
        if (pts > 20).all() and (pts[:, 0] < SIZE[0] - 20).all() and (pts[:, 1] < SIZE[1] - 20).all():
            out.append(T)
    return out


def _view(T_cb, K_, D, model, rng, noise=0.1, name="v"):
    obj = BOARD.object_points()
    pts = project_points(obj, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K_, D, model)
    pts = pts + rng.normal(0, noise, pts.shape)
    return View(name, np.arange(len(obj)), pts, obj)


@pytest.mark.parametrize("model,D", [("pinhole", np.array([-0.3, 0.1, 0.001, -0.001, -0.02])),
                                      ("fisheye", np.array([-0.05, 0.01, -0.005, 0.001]))])
def test_mono_recovers_intrinsics(model, D):
    rng = np.random.default_rng(0)
    views = [_view(T, K, D, model, rng, name=f"v_{i:04d}") for i, T in enumerate(_random_cam_poses(rng, 20))]
    c = calibrate_mono(views, SIZE, model, verbose=False)
    assert c.rms < 0.2
    assert np.allclose(c.K[0, 0], K[0, 0], rtol=0.01)
    assert abs(c.K[0, 2] - K[0, 2]) < 5


def test_stereo_baseline_and_rectification():
    rng = np.random.default_rng(1)
    D = np.zeros(5)
    T_RL = make_T(rot_y(0.5), [-0.050, 0.0005, 0.001])  # caméra droite à 50 mm
    Ls, Rs = [], []
    for i, T in enumerate(_random_cam_poses(rng, 20)):
        Ls.append(_view(T, K, D, "pinhole", rng, name=f"left_{i:04d}"))
        Rs.append(_view(T_RL @ T, K, D, "pinhole", rng, name=f"right_{i:04d}"))
    cl = calibrate_mono(Ls, SIZE, "pinhole", verbose=False)
    cr = calibrate_mono(Rs, SIZE, "pinhole", verbose=False)
    pairs = match_stereo_views(Ls, Rs)
    calib = stereo_calibrate(pairs, cl, cr)
    assert abs(calib.baseline - 0.050) < 0.0005
    assert rectification_errors(calib, pairs).mean() < 0.2


def test_stereo_fisheye_partial_views():
    """Fisheye + vues partielles (nombre de coins variable, comme une ChArUco à moitié visible)."""
    rng = np.random.default_rng(3)
    D = np.array([-0.05, 0.01, -0.005, 0.001])
    T_RL = make_T(rot_y(0.5), [-0.050, 0.0005, 0.001])
    Ls, Rs = [], []
    for i, T in enumerate(_random_cam_poses(rng, 20)):
        vl = _view(T, K, D, "fisheye", rng, name=f"left_{i:04d}")
        vr = _view(T_RL @ T, K, D, "fisheye", rng, name=f"right_{i:04d}")
        keep = np.sort(rng.choice(len(vl.ids), size=rng.integers(20, len(vl.ids) + 1), replace=False))
        Ls.append(View(vl.name, vl.ids[keep], vl.img_pts[keep], vl.obj_pts[keep]))
        Rs.append(vr)
    cl = calibrate_mono(Ls, SIZE, "fisheye", verbose=False)
    cr = calibrate_mono(Rs, SIZE, "fisheye", verbose=False)
    calib = stereo_calibrate(match_stereo_views(Ls, Rs), cl, cr)
    assert abs(calib.baseline - 0.050) < 0.0005


def test_hand_eye_recovers_transform_and_flips():
    rng = np.random.default_rng(2)
    T_gc_true = make_T(rot_z(90), [0.03, -0.01, 0.05])  # caméra regarde le long de z pince (vers le bas)
    T_base_board = make_T(rot_z(20), [0.20, -0.05, 0.0])
    T_bg, T_cb, views = [], [], []
    for i in range(15):
        # pince au-dessus de la mire avec des rotations variées sur plusieurs axes
        R = rot_z(rng.uniform(-60, 60)) @ rot_x(180 + rng.uniform(-30, 30)) @ rot_y(rng.uniform(-30, 30))
        T = make_T(R, T_base_board[:3, 3] + [rng.uniform(-.05, .05), rng.uniform(-.05, .05), rng.uniform(.25, .35)])
        T_c = invert_T(T @ T_gc_true) @ T_base_board
        v = _view(T_c, K, np.zeros(5), "pinhole", rng, noise=0.2)
        if i % 3 == 1:  # simule une inversion d'ordre des coins du damier
            v = View(v.name, v.ids, v.img_pts[::-1].copy(), v.obj_pts)
        T_bg.append(T)
        T_cb.append(board_pose(v, K, np.zeros(5), "pinhole")[0])
    T_cb = fix_chessboard_flips(T_bg, T_cb, BOARD)
    for m in ("tsai", "park"):
        T_gc = calibrate_hand_eye(T_bg, T_cb, m)
        assert np.linalg.norm(T_gc[:3, 3] - T_gc_true[:3, 3]) < 0.002
        assert hand_eye_consistency(T_bg, T_cb, T_gc)["pos_rms_mm"] < 2.0


def test_kinematic_refinement_recovers_offsets():
    """Offsets faux de quelques degrés sur épaule/coude/poignet : l'ajustement de faisceaux
    les retrouve en même temps que T_gripper_cam (cinématique réelle du SO-101, URDF du dépôt)."""
    pytest.importorskip("ikpy")
    from sorting.config import PROJECT_ROOT, load_robot_config
    from sorting.geometry.kinematics import Kinematics
    from sorting.vision.calibration import refine_hand_eye_kinematics
    kin = Kinematics.from_config(load_robot_config()["kinematics"], root=PROJECT_ROOT)
    rng = np.random.default_rng(4)
    # postures réelles d'une session teach (angles driver, deg)
    Q = np.array([[38.1, -27.4, 1.3, 69.1, 97.3], [22.8, -80.8, 21.8, 91.7, 97.4], [-7.5, -3.6, -27.9, 91.7, 114.0],
                  [17.7, 45.0, -62.3, 90.5, 99.8], [-12.2, 17.2, -43.1, 90.7, 140.5], [18.2, 0.0, -22.8, 79.3, 99.6],
                  [18.9, -102.4, 72.2, 55.3, 99.6], [18.1, 23.8, -60.5, 83.5, 99.6], [-15.4, -87.3, 45.0, 83.3, 143.6],
                  [35.7, -94.3, 45.9, 74.9, 54.1], [32.6, 6.7, -1.2, 51.0, 80.5], [24.4, 17.1, -10.8, 51.1, 80.5]])
    dq_true = np.array([0.0, 2.5, -2.0, 3.0, 0.0])
    s = np.sqrt(0.5)
    X_true = make_T(np.column_stack([[1, 0, 0], [0, -s, s], [0, -s, -s]]), [0.025, 0.05, 0.04])
    obj = BOARD.object_points()
    # mire posée là où regarde la caméra dans la posture 8, face à elle
    T_bb = kin.fk(Q[7] + dq_true) @ X_true @ make_T(None, [-0.10, -0.06, 0.30])
    views, qs = [], []
    for i, q in enumerate(Q):
        T_cb = invert_T(kin.fk(q + dq_true) @ X_true) @ T_bb
        if T_cb[2, 3] <= 0.05:
            continue
        pts = project_points(obj, cv2.Rodrigues(T_cb[:3, :3])[0], T_cb[:3, 3], K, np.zeros(5), "pinhole")
        ok = (pts[:, 0] > 0) & (pts[:, 0] < SIZE[0]) & (pts[:, 1] > 0) & (pts[:, 1] < SIZE[1])
        if ok.sum() < 20:
            continue
        views.append(View(f"v_{i}", np.flatnonzero(ok), pts[ok] + rng.normal(0, 0.3, (ok.sum(), 2)), obj[ok]))
        qs.append(q)
    assert len(views) >= 6
    X0 = X_true @ make_T(rot_x(3) @ rot_z(-4), [0.008, -0.006, 0.01])  # départ volontairement faux
    r = refine_hand_eye_kinematics(kin.fk, qs, views, K, np.zeros(5), "pinhole", X0, T_bb @ make_T(None, [0.01, 0, 0]),
                                   joints=(1, 2, 3), prior_deg=10.0)
    assert np.allclose(r["dq"][[1, 2, 3]], dq_true[[1, 2, 3]], atol=0.3)
    assert np.linalg.norm(r["X"][:3, 3] - X_true[:3, 3]) < 0.002
    assert r["rms_px"] < 0.5
