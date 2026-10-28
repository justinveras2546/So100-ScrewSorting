#!/usr/bin/env python
"""Calibration hand-eye (eye-in-hand) : damier fixe sur la table, bras déplacé à la main.

Pour chaque pose : couple coupé, on place le bras, [espace] enregistre (FK, pose du damier).
Viser >= 10 poses avec des rotations variées du poignet.
"""

from __future__ import annotations

import argparse

import cv2
import numpy as np

from sorting.app.setup import make_controller
from sorting.config import load_camera_config, load_robot_config, resolve
from sorting.vision.calibration import Board, board_pose, calibrate_hand_eye, load_intrinsics, save_hand_eye
from sorting.vision.camera import Camera


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fake", action="store_true", help="FakeDriver (test sans bras)")
    ap.add_argument("--robot-config", default=None)
    ap.add_argument("--camera-config", default=None)
    args = ap.parse_args()

    rcfg = load_robot_config(args.robot_config)
    ccfg = load_camera_config(args.camera_config)
    board = Board(**ccfg.get("board", {}))
    K, dist = load_intrinsics(resolve(ccfg["intrinsics"]))
    ctrl = make_controller(rcfg, args.fake)

    T_bg, T_ct = [], []
    with ctrl.driver, Camera.from_config(ccfg) as cam:
        ctrl.driver.set_torque(False)
        try:
            while True:
                img = cam.grab(flush=0)
                T_cam_target = board_pose(img, board, K, dist)
                vis = img.copy()
                if T_cam_target is not None:
                    rvec, _ = cv2.Rodrigues(T_cam_target[:3, :3])
                    cv2.drawFrameAxes(vis, K, dist, rvec, T_cam_target[:3, 3], board.square_size * 3)
                cv2.putText(vis, f"{len(T_bg)} poses  [espace]=garder [q]=calculer", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("hand-eye", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" ") and T_cam_target is not None:
                    T_bg.append(ctrl.kin.fk(ctrl.current().arm()))
                    T_ct.append(T_cam_target)
                    print(f"pose {len(T_bg)} enregistrée")
        finally:
            cv2.destroyAllWindows()
            ctrl.driver.set_torque(True)

    T_gripper_cam = calibrate_hand_eye(T_bg, T_ct)
    # Contrôle : la mire doit être fixe dans le repère base
    T_base_target = np.array([bg @ T_gripper_cam @ ct for bg, ct in zip(T_bg, T_ct)])
    spread = np.std(T_base_target[:, :3, 3], axis=0)
    out = resolve(ccfg["hand_eye"])
    save_hand_eye(out, T_gripper_cam)
    print(f"T_gripper_cam =\n{np.round(T_gripper_cam, 4)}\nécart-type position mire (base) = {spread * 1000} mm\n-> {out}")


if __name__ == "__main__":
    main()
