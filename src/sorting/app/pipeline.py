"""Pipeline de tri : scan -> détection -> localisation 3D (repère base) -> pick/place."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from sorting.geometry.transforms import compose, invert_T, make_T, rot_z
from sorting.robot.controller import RobotController
from sorting.types import Detection
from sorting.vision.mapping import pixel_ray, ray_plane_intersection
from sorting.vision.recognition import Match2D
from sorting.vision.slam import VisualMap, VisualSlam

log = logging.getLogger(__name__)


class Recognizer(Protocol):
    def detect(self, img: np.ndarray) -> list[Match2D]: ...


@dataclass
class Localizer:
    """Projette une détection 2D sur le plan de table (n·x + d = 0, repère base)."""

    K: np.ndarray
    dist: np.ndarray | None
    plane_n: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    plane_d: float = 0.0
    yaw_probe_px: float = 30.0

    @classmethod
    def from_map(cls, K: np.ndarray, dist: np.ndarray | None, vmap: VisualMap, threshold: float = 0.005) -> "Localizer":
        """Plan de table estimé par RANSAC sur le nuage de la carte SLAM."""
        n, d, inliers = vmap.fit_table_plane(threshold)
        log.info("Plan de table (carte) : n=%s d=%.4f, %.0f%% d'inliers", np.round(n, 3), d, 100 * inliers.mean())
        return cls(K, dist, n, d)

    def localize(self, m: Match2D, T_base_cam: np.ndarray) -> Detection | None:
        """Rayon caméra ∩ plan de table ; lacet obtenu en projetant aussi un point le long de l'axe x."""
        p = self._project(m.center_px, T_base_cam)
        if p is None:
            return None
        a = np.radians(m.yaw_deg)
        probe = (m.center_px[0] + self.yaw_probe_px * np.cos(a), m.center_px[1] + self.yaw_probe_px * np.sin(a))
        q = self._project(probe, T_base_cam)
        yaw = float(np.degrees(np.arctan2(q[1] - p[1], q[0] - p[0]))) if q is not None else 0.0
        return Detection(m.cls, make_T(rot_z(yaw), p), float(m.n_inliers))

    def _project(self, uv, T_base_cam) -> np.ndarray | None:
        o, d = pixel_ray(self.K, self.dist, uv, T_base_cam)
        return ray_plane_intersection(o, d, self.plane_n, self.plane_d)


def merge_detections(dets: list[Detection], radius: float = 0.03) -> list[Detection]:
    """Fusionne les détections d'une même classe à moins de `radius` m (garde la meilleure)."""
    out: list[Detection] = []
    for d in sorted(dets, key=lambda d: -d.score):
        if not any(o.cls == d.cls and np.linalg.norm(o.position - d.position) < radius for o in out):
            out.append(d)
    return out


class SortingPipeline:
    """Orchestre le scan, la localisation et le tri.

    Si `slam` est fourni (carte du bureau chargée), la pose caméra de chaque vue est estimée
    visuellement contre la carte, la FK + hand-eye servant d'a priori ; sinon FK + hand-eye seuls.
    """

    def __init__(
        self,
        controller: RobotController,
        grab: Callable[[], np.ndarray],
        recognizer: Recognizer,
        localizer: Localizer,
        T_gripper_cam: np.ndarray,
        slam: VisualSlam | None = None,
    ):
        self.ctrl = controller
        self.grab = grab
        self.recognizer = recognizer
        self.localizer = localizer
        self.T_gripper_cam = T_gripper_cam
        self.slam = slam

    def camera_pose(self, img: np.ndarray) -> np.ndarray:
        """T_base_cam de la vue courante : SLAM (localisation seule) si disponible, sinon FK."""
        T_prior = compose(self.ctrl.kin.fk(self.ctrl.current().arm()), self.T_gripper_cam)
        if self.slam is None:
            return T_prior
        res = self.slam.process(img, T_prior=T_prior, mapping=False)
        if res.source == "visual":
            corr = invert_T(T_prior) @ res.T_world_cam
            log.debug("Correction visuelle de la pose caméra : %.1f mm", 1000 * np.linalg.norm(corr[:3, 3]))
            return res.T_world_cam
        log.warning("SLAM : vue non localisée, repli sur la FK")
        return T_prior

    def scan(self) -> list[Detection]:
        """Parcourt les poses de scan et renvoie les détections fusionnées (repère base)."""
        dets: list[Detection] = []
        for i in range(self.ctrl.n_scan_poses):
            self.ctrl.go_scan_pose(i)
            img = self.grab()
            T_base_cam = self.camera_pose(img)
            for m in self.recognizer.detect(img):
                det = self.localizer.localize(m, T_base_cam)
                if det is not None:
                    dets.append(det)
        merged = merge_detections(dets)
        log.info("Scan : %d détections (%d brutes)", len(merged), len(dets))
        return merged

    def run(self, max_objects: int | None = None, dry_run: bool = False) -> list[Detection]:
        """Scan puis pick/place de chaque objet dont la classe a un bac. Renvoie les objets triés."""
        bins = self.ctrl.cfg.get("bins", {})
        done: list[Detection] = []
        for det in self.scan():
            if max_objects is not None and len(done) >= max_objects:
                break
            if det.cls not in bins:
                log.warning("Classe '%s' sans bac, ignorée", det.cls)
                continue
            log.info("Tri %s en %s", det.cls, np.round(det.position, 3))
            if not dry_run:
                self.ctrl.pick(det.T_base_obj)
                self.ctrl.place(det.cls)
            done.append(det)
        return done
