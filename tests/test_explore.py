"""Exploration du bureau par le bras simulé + SLAM, puis tri localisé par la carte."""

import numpy as np
import pytest

from fakes import make_ctrl
from sorting.app.explore import explore_desk, grid_viewpoints
from sorting.app.pipeline import Localizer, SortingPipeline
from sorting.geometry.transforms import compose, invert_T, make_T
from sorting.vision.recognition import Match2D
from sorting.vision.slam import VisualSlam
from synthetic_desk import K, make_texture, perturb, render

T_GRIPPER_CAM = make_T(t=[0.0, 0.0, 0.0])  # caméra alignée sur le TCP (regarde vers le bas)


@pytest.fixture(scope="module")
def tex():
    return make_texture()


def noisy_camera(ctrl, rng, sigma_t, sigma_r):
    """Image rendue depuis la pose RÉELLE = pose FK perturbée (jeu mécanique, erreurs FK)."""
    state = {}

    def grab():
        T_fk = compose(ctrl.kin.fk(ctrl.current().arm()), T_GRIPPER_CAM)
        state["T_true"] = perturb(T_fk, rng, sigma_t, sigma_r)
        return render(tex_cache["tex"], state["T_true"])

    return grab, state


tex_cache = {}


def test_grid_viewpoints_serpentine():
    vps = grid_viewpoints([0.1, 0.2], [0.0, 0.1], [0.3, 0.25], 0.05)
    xyz = np.array([T[:3, 3] for T in vps])
    assert len(vps) == 18
    np.testing.assert_allclose(xyz[3], [0.2, 0.05, 0.3])  # 2e rangée parcourue à l'envers
    np.testing.assert_allclose(xyz[9], xyz[8] * [1, 1, 0] + [0, 0, 0.25])  # 2e hauteur repart du dernier point
    assert len(grid_viewpoints([0.1, 0.2], [0.0, 0.1], 0.3, 0.05)) == 9


def test_explore_then_sort_with_slam(tex):
    tex_cache["tex"] = tex
    rng = np.random.default_rng(3)
    ctrl, drv = make_ctrl()
    grab, state = noisy_camera(ctrl, rng, 0.003, 0.5)  # erreur FK aléatoire par vue (jeu, flexion)
    slam = VisualSlam(K)
    report = explore_desk(ctrl, grab, slam, T_GRIPPER_CAM, grid_viewpoints([0.18, 0.30], [-0.06, 0.06], [0.3, 0.24], 0.04), settle_s=0)
    assert report.skipped == 0
    assert report.n_visual >= len(report.results) - 2
    n, d, _ = slam.map.fit_table_plane(rng=np.random.default_rng(0))
    assert n[2] > 0.995 and abs(d) < 0.008

    # Tri : vue de scan avec une forte erreur FK ; l'objet est un point connu du bureau
    obj = np.array([0.215, 0.02, 0.0])
    grab_bad, state_bad = noisy_camera(ctrl, np.random.default_rng(7), 0.015, 2.0)

    class Recognizer:
        def detect(self, img):
            Tcw = invert_T(state_bad["T_true"])
            p = K @ (Tcw[:3, :3] @ obj + Tcw[:3, 3])
            return [Match2D("cube", (p[0] / p[2], p[1] / p[2]), 0.0, 50, np.zeros((4, 2)))]

    loc = Localizer.from_map(K, None, slam.map)
    with_slam = SortingPipeline(ctrl, grab_bad, Recognizer(), loc, T_GRIPPER_CAM, slam).scan()
    ctrl.go_scan_pose(0)
    fk_only = SortingPipeline(ctrl, grab_bad, Recognizer(), Localizer(K, None), T_GRIPPER_CAM).scan()
    err_slam = np.linalg.norm(with_slam[0].position[:2] - obj[:2])
    err_fk = np.linalg.norm(fk_only[0].position[:2] - obj[:2])
    assert err_slam < 0.006
    assert err_slam < 0.5 * err_fk
