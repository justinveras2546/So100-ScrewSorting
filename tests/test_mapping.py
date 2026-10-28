import cv2
import numpy as np

from sorting.geometry.transforms import invert_T, make_T, rot_x, rot_y, rot_z
from sorting.vision.mapping import (
    fit_plane_ransac, pixel_ray, projection_matrix, ray_plane_intersection, relative_pose, triangulate,
    triangulate_from_poses,
)

K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])


def project(T_cam_world, X):
    x = (K @ (X @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]).T).T
    return x[:, :2] / x[:, 2:]


def scene(rng, n=200):
    return np.column_stack([rng.uniform(-0.2, 0.2, n), rng.uniform(-0.2, 0.2, n), rng.uniform(0.8, 1.2, n)])


def test_triangulate_known_poses():
    rng = np.random.default_rng(0)
    X = scene(rng)
    T1 = np.eye(4)
    T2 = make_T(rot_y(-5), [-0.1, 0.0, 0.0])
    X_hat = triangulate(projection_matrix(K, T1), projection_matrix(K, T2), project(T1, X), project(T2, X))
    np.testing.assert_allclose(X_hat, X, atol=1e-6)


def test_triangulate_from_base_poses():
    rng = np.random.default_rng(1)
    # caméras au-dessus d'une table, regardant vers le bas (repère base)
    T_base_cam1 = make_T(rot_x(180), [0.20, 0.0, 0.40])
    T_base_cam2 = make_T(rot_x(180) @ rot_y(5), [0.25, 0.05, 0.40])
    X = np.column_stack([rng.uniform(0.1, 0.3, 100), rng.uniform(-0.1, 0.1, 100), np.zeros(100)])
    pts1 = project(invert_T(T_base_cam1), X)
    pts2 = project(invert_T(T_base_cam2), X)
    np.testing.assert_allclose(triangulate_from_poses(K, T_base_cam1, T_base_cam2, pts1, pts2), X, atol=1e-6)


def test_relative_pose_recovers_rotation_and_direction():
    rng = np.random.default_rng(2)
    X = scene(rng)
    T21 = make_T(rot_y(4) @ rot_x(-2), [-0.1, 0.02, 0.01])  # T_cam2_cam1
    pts1 = project(np.eye(4), X)
    pts2 = project(T21, X)
    T_est, mask = relative_pose(pts1, pts2, K)
    assert mask.mean() > 0.9
    np.testing.assert_allclose(T_est[:3, :3], T21[:3, :3], atol=1e-3)
    t = T21[:3, 3] / np.linalg.norm(T21[:3, 3])
    np.testing.assert_allclose(T_est[:3, 3], t, atol=1e-2)


def test_fit_plane_ransac_with_outliers():
    rng = np.random.default_rng(3)
    n_true = np.array([0.1, -0.2, 1.0])
    n_true /= np.linalg.norm(n_true)
    d_true = -0.05
    # points sur le plan + bruit + 30% d'outliers (objets posés)
    u = rng.uniform(-0.3, 0.3, (300, 2))
    a = np.cross(n_true, [1, 0, 0]); a /= np.linalg.norm(a)
    b = np.cross(n_true, a)
    pts = -d_true * n_true + u[:, :1] * a + u[:, 1:] * b + rng.normal(0, 0.001, (300, 1)) * n_true
    outliers = rng.uniform(-0.3, 0.3, (130, 3)) + [0, 0, 0.2]
    n, d, inliers = fit_plane_ransac(np.vstack([pts, outliers]), threshold=0.005, rng=rng)
    np.testing.assert_allclose(n, n_true, atol=1e-2)
    assert abs(d - d_true) < 2e-3
    assert inliers[:300].mean() > 0.95


def test_pixel_ray_hits_table():
    T_base_cam = make_T(rot_x(180) @ rot_z(30), [0.2, 0.1, 0.5])
    X = np.array([[0.25, 0.05, 0.0]])
    uv = project(invert_T(T_base_cam), X)[0]
    o, d = pixel_ray(K, None, uv, T_base_cam)
    p = ray_plane_intersection(o, d, np.array([0, 0, 1.0]), 0.0)
    np.testing.assert_allclose(p, X[0], atol=1e-9)
    assert ray_plane_intersection(o, -d, np.array([0, 0, 1.0]), 0.0) is None
    assert cv2 is not None
