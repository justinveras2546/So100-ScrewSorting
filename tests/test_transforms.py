import numpy as np

from sorting.geometry.transforms import (
    T_to_rvec_tvec, compose, invert_T, make_T, rot_x, rot_y, rot_z, rvec_tvec_to_T, transform_points, yaw_deg,
)


def random_T(rng):
    return make_T(rot_z(rng.uniform(-180, 180)) @ rot_y(rng.uniform(-90, 90)) @ rot_x(rng.uniform(-180, 180)), rng.normal(size=3))


def test_invert_gives_identity():
    rng = np.random.default_rng(0)
    for _ in range(10):
        T = random_T(rng)
        np.testing.assert_allclose(T @ invert_T(T), np.eye(4), atol=1e-12)
        np.testing.assert_allclose(invert_T(T), np.linalg.inv(T), atol=1e-12)


def test_compose_chains_frames():
    rng = np.random.default_rng(1)
    T_a_b, T_b_c, T_c_d = (random_T(rng) for _ in range(3))
    T_a_d = compose(T_a_b, T_b_c, T_c_d)
    np.testing.assert_allclose(T_a_d, T_a_b @ T_b_c @ T_c_d)
    np.testing.assert_allclose(compose(T_a_d, invert_T(T_c_d)), T_a_b @ T_b_c, atol=1e-12)
    p_d = np.array([[0.1, 0.2, 0.3]])
    np.testing.assert_allclose(transform_points(T_a_d, p_d), transform_points(T_a_b, transform_points(T_b_c, transform_points(T_c_d, p_d))))


def test_rot_z_and_yaw():
    np.testing.assert_allclose(rot_z(90) @ [1, 0, 0], [0, 1, 0], atol=1e-12)
    assert abs(yaw_deg(make_T(rot_z(37.0))) - 37.0) < 1e-9


def test_rvec_tvec_roundtrip():
    T = random_T(np.random.default_rng(2))
    rvec, tvec = T_to_rvec_tvec(T)
    np.testing.assert_allclose(rvec_tvec_to_T(rvec, tvec), T, atol=1e-10)
