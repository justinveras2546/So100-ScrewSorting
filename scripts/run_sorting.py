#!/usr/bin/env python
"""Lance le tri complet : scan, détection SIFT, localisation sur le plan de table, pick & place."""

from __future__ import annotations

import argparse
import logging

import numpy as np

from sorting.app.pipeline import Localizer, SortingPipeline
from sorting.app.setup import make_controller
from sorting.config import PROJECT_ROOT, load_camera_config, load_robot_config, load_slam_config, resolve
from sorting.vision.calibration import load_hand_eye, load_intrinsics
from sorting.vision.camera import Camera
from sorting.vision.recognition import ReferenceDB
from sorting.vision.slam import SlamConfig, VisualMap, VisualSlam


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fake", action="store_true", help="FakeDriver (test sans bras)")
    ap.add_argument("--dry-run", action="store_true", help="scan et détection seulement, pas de pick/place")
    ap.add_argument("--max-objects", type=int, default=None)
    ap.add_argument("--no-map", action="store_true", help="ignorer la carte SLAM (FK + table_z seulement)")
    ap.add_argument("--slam-config", default=None)
    ap.add_argument("--robot-config", default=None)
    ap.add_argument("--camera-config", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    rcfg = load_robot_config(args.robot_config)
    ccfg = load_camera_config(args.camera_config)
    K, dist = load_intrinsics(resolve(ccfg["intrinsics"]))
    T_gripper_cam = load_hand_eye(resolve(ccfg["hand_eye"]))
    scfg = load_slam_config(args.slam_config)
    map_path = resolve(scfg["map"])
    slam = None
    if not args.no_map and map_path.exists():
        # Carte du bureau (scripts/build_map.py) : plan de table RANSAC + poses caméra visuelles
        vmap = VisualMap.load(map_path)
        slam = VisualSlam(K, dist, SlamConfig.from_dict(scfg.get("slam")), vmap)
        localizer = Localizer.from_map(K, dist, vmap)
    else:
        logging.warning("Pas de carte SLAM (%s) : plan z = table_z et poses FK", map_path)
        localizer = Localizer(K, dist, np.array([0.0, 0.0, 1.0]), -float(rcfg.get("table_z", 0.0)))
    recognizer = ReferenceDB.from_dir(PROJECT_ROOT / "data" / "references")
    ctrl = make_controller(rcfg, args.fake)

    with ctrl.driver, Camera.from_config(ccfg) as cam:
        pipeline = SortingPipeline(ctrl, cam.grab, recognizer, localizer, T_gripper_cam, slam)
        done = pipeline.run(max_objects=args.max_objects, dry_run=args.dry_run)
    for d in done:
        print(f"{d.cls:12s} xyz={np.round(d.position, 3)} score={d.score:.0f}")


if __name__ == "__main__":
    main()
