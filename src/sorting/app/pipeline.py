"""Pipeline de tri : scan -> détection -> localisation 3D (repère base) -> pick/place."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

from sorting.geometry.transforms import compose, make_T, rot_z
from sorting.robot.controller import RobotController
from sorting.types import Detection
from sorting.vision.mapping import pixel_ray, ray_plane_intersection
from sorting.vision.recognition import Match2D

log = logging.getLogger(__name__)


class Recognizer(Protocol):
    def detect(self, img: np.ndarray) -> list[Match2D]: ...


@dataclass
class Localizer:
    """Projette une détection 2D sur le plan de table (n·x + d = 0, repère base)."""

    K: np.ndarray
    dist: np.ndarray | None
    T_gripper_cam: np.ndarray
    plane_n: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    plane_d: float = 0.0
    yaw_probe_px: float = 30.0

    def localize(self, m: Match2D, T_base_gripper: np.ndarray) -> Detection | None:
        """Rayon caméra ∩ plan de table ; lacet obtenu en projetant aussi un point le long de l'axe x."""
        T_base_cam = compose(T_base_gripper, self.T_gripper_cam)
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
    """Orchestre le scan, la localisation et le tri."""

    def __init__(self, controller: RobotController, grab: Callable[[], np.ndarray], recognizer: Recognizer, localizer: Localizer):
        self.ctrl = controller
        self.grab = grab
        self.recognizer = recognizer
        self.localizer = localizer

    def scan(self) -> list[Detection]:
        """Parcourt les poses de scan et renvoie les détections fusionnées (repère base)."""
        dets: list[Detection] = []
        for i in range(self.ctrl.n_scan_poses):
            self.ctrl.go_scan_pose(i)
            T_base_gripper = self.ctrl.kin.fk(self.ctrl.current().arm())
            img = self.grab()
            for m in self.recognizer.detect(img):
                det = self.localizer.localize(m, T_base_gripper)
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
