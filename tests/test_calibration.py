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
