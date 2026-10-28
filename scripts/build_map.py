#!/usr/bin/env python
"""Construit la carte visuelle (SLAM ORB) du bureau.

Mode bras (défaut) : le bras parcourt la grille de slam.yaml, la FK + hand-eye sert
d'a priori (carte métrique dans le repère base). Mode --handheld : caméra seule tenue à la
main, SLAM purement visuel (échelle arbitraire) — utile pour régler le SLAM sans le bras.

Sorties : carte .npz, nuage .ply (MeshLab/CloudCompare), vue de dessus .png.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import cv2
import numpy as np

from sorting.config import load_camera_config, load_robot_config, load_slam_config, resolve
from sorting.vision.calibration import load_hand_eye, load_intrinsics
from sorting.vision.camera import Camera
from sorting.vision.slam import SlamConfig, TrackResult, VisualSlam

COLORS = {"visual": (0, 255, 0), "init": (255, 255, 0), "prior": (0, 165, 255), "lost": (0, 0, 255)}


def show(img: np.ndarray, res: TrackResult, n_points: int) -> int:
    vis = img.copy()
    cv2.putText(vis, f"{res.source}  inliers={res.n_inliers}  carte={n_points}{'  KF' if res.is_keyframe else ''}",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS.get(res.source, (255, 255, 255)), 2)
    cv2.imshow("slam", vis)
    return cv2.waitKey(1) & 0xFF


def save_outputs(slam: VisualSlam, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    slam.map.save(out)
    slam.map.save_ply(out.with_suffix(".ply"))
    cv2.imwrite(str(out.with_suffix(".png")), slam.map.topdown())
    print(f"Carte : {len(slam.map)} points, {len(slam.map.keyframes)} keyframes -> {out} (+ .ply, .png)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="FakeDriver (test sans bras)")
    ap.add_argument("--handheld", action="store_true", help="caméra seule, sans bras ni a priori")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--out", default=None, help="défaut : 'map' de slam.yaml")
    ap.add_argument("--robot-config", default=None)
    ap.add_argument("--camera-config", default=None)
    ap.add_argument("--slam-config", default=None)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    scfg = load_slam_config(args.slam_config)
    ccfg = load_camera_config(args.camera_config)
    K, dist = load_intrinsics(resolve(ccfg["intrinsics"]))
    slam = VisualSlam(K, dist, SlamConfig.from_dict(scfg.get("slam")))
    out = resolve(args.out or scfg["map"])

    if args.handheld:
        print("Déplacer lentement la caméra au-dessus du bureau ; [q] pour terminer.")
        with Camera.from_config(ccfg) as cam:
            while True:
                img = cam.grab(flush=0)
                res = slam.process(img)
                if not args.no_gui and show(img, res, len(slam.map)) == ord("q"):
                    break
        cv2.destroyAllWindows()
        print(f"BA global : {slam.optimize():.2f} px (échelle arbitraire)")
        save_outputs(slam, out)
        return

    from sorting.app.explore import explore_desk, viewpoints_from_config
    from sorting.app.setup import make_controller

    ctrl = make_controller(load_robot_config(args.robot_config), args.fake)
    T_gripper_cam = load_hand_eye(resolve(ccfg["hand_eye"]))
    exp = scfg["exploration"]
    on_frame = None if args.no_gui else (lambda img, res: show(img, res, len(slam.map)))
    with ctrl.driver, Camera.from_config(ccfg) as cam:
        report = explore_desk(ctrl, cam.grab, slam, T_gripper_cam, viewpoints_from_config(exp),
                              settle_s=exp.get("settle_s", 0.3), on_frame=on_frame)
    cv2.destroyAllWindows()
    if report.corrections_mm:
        print(f"Écart FK/vision médian : {np.median(report.corrections_mm):.1f} mm "
              "(si > 1 cm : revoir offsets_deg / hand-eye)")
    save_outputs(slam, out)


if __name__ == "__main__":
    main()
