import numpy as np
import pytest

from sorting.geometry.transforms import invert_T, make_T, rot_x, rot_z
from sorting.vision.slam import SlamConfig, VisualMap, VisualSlam
from sorting.vision.slam.ba import bundle_adjust
from synthetic_desk import K, camera_looking_down, lawnmower, make_texture, perturb, render


@pytest.fixture(scope="module")
def tex():
    return make_texture()


def pose_err(Ta, Tb):
    dt = np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])
    R = Ta[:3, :3].T @ Tb[:3, :3]
    return dt, np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))


def test_slam_with_exact_priors_builds_metric_map(tex):
    slam = VisualSlam(K)
    for T in lawnmower():
        res = slam.process(render(tex, T), T_prior=T)
        assert res.T_world_cam is not None
        dt, dr = pose_err(res.T_world_cam, T)
        assert dt < 0.006 and dr < 1.0  # suivi en ligne
    slam.optimize()
    for kf in slam.map.keyframes:  # après BA global
        dt, dr = pose_err(kf.T_world_cam, kf.T_prior)
        assert dt < 0.002 and dr < 0.3
    assert len(slam.map) > 500
    n, d, inl = slam.map.fit_table_plane(rng=np.random.default_rng(0))
    assert n[2] > 0.999 and abs(d) < 0.002 and inl.mean() > 0.95


def test_slam_corrects_noisy_priors(tex):
    """Pose réelle = FK + erreur (jeu, flexion) : le suivi visuel corrige l'a priori FK."""
    rng = np.random.default_rng(1)
    slam = VisualSlam(K)
    grid = lawnmower() + lawnmower(z=0.24)[::-1]
    truths = [perturb(T, rng, 0.004, 1.0) for T in grid]
    results = [slam.process(render(tex, Tt), T_prior=Tg) for Tt, Tg in zip(truths, grid)]
    assert sum(r.source == "visual" for r in results) >= len(grid) - 2
    slam.optimize()
    # la carte est plane et proche de z=0 (le repère est fixé par les a priori)
    n, d, inl = slam.map.fit_table_plane(rng=np.random.default_rng(0))
    assert n[2] > 0.995 and abs(d) < 0.006
    # nouvelle vue avec une forte erreur FK : la pose visuelle est bien plus proche de la vérité
    errs_vis, errs_fk = [], []
    for k in range(5):
        T_cmd = camera_looking_down(0.22 + 0.02 * k, 0.02, 0.28, yaw=12)
        T_true = perturb(T_cmd, rng, 0.012, 2.0)
        res = slam.process(render(tex, T_true), T_prior=T_cmd, mapping=False)
        assert res.source == "visual"
        errs_vis.append(pose_err(res.T_world_cam, T_true)[0])
        errs_fk.append(pose_err(T_cmd, T_true)[0])
    assert np.mean(errs_vis) < 0.006
    assert np.mean(errs_vis) < 0.5 * np.mean(errs_fk)


def test_monocular_slam_without_priors(tex):
    """Sans a priori : suivi purement visuel, carte plane à une échelle arbitraire."""
    slam = VisualSlam(K)
    traj = lawnmower()
    results = [slam.process(render(tex, T)) for T in traj]
    assert all(r.T_world_cam is not None for r in results[2:])
    assert sum(r.ok for r in results) >= len(traj) - 2
    n, d, inl = slam.map.fit_table_plane(threshold=0.01 * np.ptp(slam.map.points[:, :2]), rng=np.random.default_rng(0))
    assert inl.mean() > 0.9
    # trajectoire cohérente à l'échelle près : rapports de distances conservés
    est = np.array([r.T_world_cam[:3, 3] for r in results[1:]])
    gt = np.array([T[:3, 3] for T in traj[1:]])
    s = np.linalg.norm(est[-1] - est[0]) / np.linalg.norm(gt[-1] - gt[0])
    d_est = np.linalg.norm(np.diff(est, axis=0), axis=1)
    d_gt = np.linalg.norm(np.diff(gt, axis=0), axis=1)
    np.testing.assert_allclose(d_est / s, d_gt, atol=0.01)


def test_map_save_load_and_relocalize(tex, tmp_path):
    slam = VisualSlam(K)
    for T in lawnmower():
        slam.process(render(tex, T), T_prior=T)
    path = tmp_path / "map.npz"
    slam.map.save(path)
    slam.map.save_ply(tmp_path / "map.ply")
    vmap = VisualMap.load(path)
    assert len(vmap) == len(slam.map) and len(vmap.keyframes) == len(slam.map.keyframes)
    reloc = VisualSlam(K, vmap=vmap)
    T = camera_looking_down(0.22, -0.03, 0.3, yaw=-20)
    res = reloc.process(render(tex, T), mapping=False)  # sans a priori : relocalisation globale
    assert res.source == "visual"
    dt, dr = pose_err(res.T_world_cam, T)
    assert dt < 0.005 and dr < 1.0
    assert len(reloc.map) == len(vmap)
    assert vmap.topdown().ndim == 3


def test_bundle_adjust_reduces_error():
    rng = np.random.default_rng(0)
    pts = np.column_stack([rng.uniform(0.1, 0.3, 150), rng.uniform(-0.1, 0.1, 150), rng.uniform(0, 0.05, 150)])
    poses = [camera_looking_down(x, y, 0.3) for x, y in [(0.15, 0), (0.2, 0.03), (0.25, -0.02), (0.22, 0.05)]]
    cam_idx, pt_idx, uv = [], [], []
    for c, T in enumerate(poses):
        Tcw = invert_T(T)
        Xc = pts @ Tcw[:3, :3].T + Tcw[:3, 3]
        p = (K @ Xc.T).T
        cam_idx += [c] * len(pts)
        pt_idx += list(range(len(pts)))
        uv.append(p[:, :2] / p[:, 2:])
    noisy_poses = [poses[0]] + [perturb(T, rng, 0.005, 1.0) for T in poses[1:]]
    noisy_pts = pts + rng.normal(0, 0.003, pts.shape)
    res = bundle_adjust(K, noisy_poses, noisy_pts, np.array(cam_idx), np.array(pt_idx), np.vstack(uv),
                        fixed={0}, priors=[T for T in poses], prior_sigma_t=0.001, prior_sigma_r_deg=0.1)
    assert res.rms_after < 0.05 * res.rms_before
    np.testing.assert_allclose(res.points, pts, atol=1e-3)


def test_slam_config_from_dict():
    assert SlamConfig.from_dict({"n_features": 500}).n_features == 500
    with pytest.raises(KeyError):
        SlamConfig.from_dict({"bogus": 1})
    assert make_T(rot_z(0) @ rot_x(0)).shape == (4, 4)
