"""Exploration du bureau par le bras : parcours de points de vue et cartographie SLAM."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from sorting.geometry.kinematics import IKError
from sorting.geometry.transforms import compose, invert_T, make_T, rot_z
from sorting.robot.controller import RobotController, SafetyError
from sorting.vision.slam import TrackResult, VisualSlam

log = logging.getLogger(__name__)


def grid_viewpoints(x_range, y_range, z: float | list[float], step: float, yaw_deg: float = 0.0) -> list[np.ndarray]:
    """Poses T_base_gripper en serpentin au-dessus du bureau, approche verticale.

    Le serpentin garde un fort recouvrement entre vues successives, nécessaire au suivi visuel.
    Plusieurs hauteurs `z` (parcourues alternativement dans un sens puis l'autre) donnent des
    déplacements verticaux qui contraignent mieux l'échelle métrique de la carte.
    """
    xs = np.arange(x_range[0], x_range[1] + 1e-9, step)
    ys = np.arange(y_range[0], y_range[1] + 1e-9, step)
    layer = [(x, y) for j, y in enumerate(ys) for x in (xs if j % 2 == 0 else xs[::-1])]
    poses = []
    for k, zk in enumerate(np.atleast_1d(z)):
        for x, y in layer if k % 2 == 0 else layer[::-1]:
            poses.append(make_T(rot_z(yaw_deg), [x, y, float(zk)]))
    return poses


def viewpoints_from_config(cfg: dict[str, Any]) -> list[np.ndarray]:
    """Points de vue depuis la section `exploration` de slam.yaml."""
    return grid_viewpoints(cfg["x"], cfg["y"], cfg["z"], cfg["step"], cfg.get("yaw_deg", 0.0))


@dataclass
class ExplorationReport:
    results: list[TrackResult] = field(default_factory=list)
    skipped: int = 0
    rms_px: float = 0.0
    corrections_mm: list[float] = field(default_factory=list)  # |pose visuelle - FK| par vue

    @property
    def n_visual(self) -> int:
        return sum(r.source == "visual" for r in self.results)


def explore_desk(
    ctrl: RobotController,
    grab: Callable[[], np.ndarray],
    slam: VisualSlam,
    T_gripper_cam: np.ndarray,
    viewpoints: list[np.ndarray],
    settle_s: float = 0.3,
    on_frame: Callable[[np.ndarray, TrackResult], None] | None = None,
) -> ExplorationReport:
    """Déplace le bras sur chaque point de vue, cartographie, puis BA global.

    La FK + hand-eye fournit l'a priori de chaque vue (échelle métrique, repère base) ;
    le SLAM l'affine visuellement. Les points de vue inatteignables sont ignorés.
    """
    report = ExplorationReport()
    for i, T_view in enumerate(viewpoints):
        try:
            ctrl.move_to_pose(T_view)
        except (SafetyError, IKError) as e:
            log.warning("Point de vue %d ignoré : %s", i, e)
            report.skipped += 1
            continue
        if settle_s:
            ctrl.sleep(settle_s)
        img = grab()
        T_prior = compose(ctrl.kin.fk(ctrl.current().arm()), T_gripper_cam)
        res = slam.process(img, T_prior=T_prior)
        report.results.append(res)
        if res.T_world_cam is not None and res.source == "visual":
            report.corrections_mm.append(1000 * float(np.linalg.norm((invert_T(T_prior) @ res.T_world_cam)[:3, 3])))
        log.info("Vue %d/%d : %s, %d inliers, %d points", i + 1, len(viewpoints), res.source, res.n_inliers, len(slam.map))
        if on_frame is not None:
            on_frame(img, res)
    report.rms_px = slam.optimize()
    log.info("Exploration : %d vues (%d visuelles, %d ignorées), %d points, BA %.2f px",
             len(report.results), report.n_visual, report.skipped, len(slam.map), report.rms_px)
    return report


__all__ = ["ExplorationReport", "explore_desk", "grid_viewpoints", "viewpoints_from_config"]
