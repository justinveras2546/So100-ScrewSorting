#!/usr/bin/env python
"""Lance le tri complet : scan, détection SIFT, localisation sur le plan de table, pick & place."""

from __future__ import annotations

import argparse
import logging

import numpy as np

from sorting.app.pipeline import Localizer, SortingPipeline
from sorting.app.setup import make_controller
from sorting.config import PROJECT_ROOT, load_camera_config, load_robot_config, resolve
from sorting.vision.calibration import load_hand_eye, load_intrinsics
from sorting.vision.camera import Camera
from sorting.vision.recognition import ReferenceDB


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fake", action="store_true", help="FakeDriver (test sans bras)")
    ap.add_argument("--dry-run", action="store_true", help="scan et détection seulement, pas de pick/place")
    ap.add_argument("--max-objects", type=int, default=None)
    ap.add_argument("--robot-config", default=None)
    ap.add_argument("--camera-config", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    rcfg = load_robot_config(args.robot_config)
    ccfg = load_camera_config(args.camera_config)
    K, dist = load_intrinsics(resolve(ccfg["intrinsics"]))
    # Plan de table z = table_z. TODO: remplacer par fit_plane_ransac sur des points
    # triangulés entre deux poses de scan (vision.mapping.triangulate_from_poses).
    localizer = Localizer(K, dist, load_hand_eye(resolve(ccfg["hand_eye"])), np.array([0.0, 0.0, 1.0]), -float(rcfg.get("table_z", 0.0)))
    recognizer = ReferenceDB.from_dir(PROJECT_ROOT / "data" / "references")
    ctrl = make_controller(rcfg, args.fake)

    with ctrl.driver, Camera.from_config(ccfg) as cam:
        pipeline = SortingPipeline(ctrl, cam.grab, recognizer, localizer)
        done = pipeline.run(max_objects=args.max_objects, dry_run=args.dry_run)
    for d in done:
        print(f"{d.cls:12s} xyz={np.round(d.position, 3)} score={d.score:.0f}")


if __name__ == "__main__":
    main()
