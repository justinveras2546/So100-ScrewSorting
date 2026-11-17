#!/usr/bin/env python
"""Affiche en boucle les angles courants et la FK (TCP dans le repère base).

Sert à relever les poses de scan/bacs et à mesurer offsets_deg / signs de robot.yaml.
"""

from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401
import numpy as np

from sorting.app.setup import make_controller
from sorting.config import load_robot_config
from sorting.geometry.transforms import yaw_deg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fake", action="store_true", help="FakeDriver (test sans bras)")
    ap.add_argument("--robot-config", default=None)
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--torque", action="store_true", help="garder le couple (sinon bras libre)")
    args = ap.parse_args()

    ctrl = make_controller(load_robot_config(args.robot_config), args.fake)
    with ctrl.driver:
        ctrl.driver.set_torque(args.torque)
        try:
            while True:
                q = ctrl.current()
                T = ctrl.kin.fk(q.arm())
                arm = ", ".join(f"{v:7.2f}" for v in q.arm())
                print(f"q=[{arm}] grip={q.gripper}  xyz={np.round(T[:3, 3], 4)} yaw={yaw_deg(T):6.1f}°  z_axis={np.round(T[:3, 2], 2)}", flush=True)
                time.sleep(1.0 / args.hz)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
