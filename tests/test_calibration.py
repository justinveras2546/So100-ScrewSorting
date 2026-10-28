import cv2
import numpy as np

from sorting.geometry.transforms import invert_T, make_T, rot_x, rot_y, rot_z
from sorting.vision.calibration import Board, board_pose, calibrate_hand_eye


def test_hand_eye_synthetic():
    rng = np.random.default_rng(0)
    T_gripper_cam = make_T(rot_z(90) @ rot_x(5), [0.02, -0.01, 0.04])
    T_base_target = make_T(rot_z(10), [0.25, 0.0, 0.0])
    T_bg, T_ct = [], []
    for _ in range(12):
        T = make_T(rot_x(180) @ rot_x(rng.uniform(-20, 20)) @ rot_y(rng.uniform(-20, 20)) @ rot_z(rng.uniform(-60, 60)),
                   [0.2 + rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.3 + rng.uniform(-0.05, 0.05)])
        T_bg.append(T)
        T_ct.append(invert_T(T @ T_gripper_cam) @ T_base_target)
    np.testing.assert_allclose(calibrate_hand_eye(T_bg, T_ct), T_gripper_cam, atol=1e-6)


def test_board_pose_on_rendered_board():
    board = Board(cols=7, rows=5, square_size=0.03)
    # damier rendu à plat, vu de face : pose attendue avec rotation identité
    sq = 40
    img = np.full(((board.rows + 3) * sq, (board.cols + 3) * sq), 255, np.uint8)
    for r in range(board.rows + 1):
        for c in range(board.cols + 1):
            if (r + c) % 2 == 0:
                img[(r + 1) * sq:(r + 2) * sq, (c + 1) * sq:(c + 2) * sq] = 0
    f = sq / board.square_size * 0.5  # distance 0.5 m
    K = np.array([[f, 0, img.shape[1] / 2], [0, f, img.shape[0] / 2], [0, 0, 1.0]])
    T = board_pose(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), board, K, np.zeros(5))
    assert T is not None
    assert abs(abs(T[2, 3]) - 0.5) < 0.01
    assert abs(abs(np.trace(T[:3, :3])) - 3) < 0.2 or abs(np.trace(T[:3, :3]) + 1) < 0.2  # rotation identité ou 180° autour de z
