"""Doublures de test : cinématique cartésienne jouet et contrôleur sur FakeDriver."""

import numpy as np

from sorting.geometry.transforms import make_T, rot_x, rot_z
from sorting.robot.controller import RobotController
from sorting.robot.driver import FakeDriver
from sorting.types import JointState


class CartesianKinematics:
    """Cinématique jouet : q[0:3] = xyz en mm, q[4] = lacet (deg), outil toujours vers le bas."""

    def fk(self, q):
        q = np.asarray(q, float)
        return make_T(rot_z(q[4]) @ rot_x(180), q[:3] / 1000.0)

    def ik(self, T, q_init=None):
        yaw = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
        return np.array([*(T[:3, 3] * 1000.0), 0.0, yaw])


CFG = {
    "motion": {"max_speed_deg_s": 100.0, "rate_hz": 30.0},
    "workspace": {"z_min": 0.01, "r_max": 0.5, "approach_height": 0.05, "grasp_z_offset": 0.0},
    "gripper": {"open": 60.0, "closed": 5.0, "wait_s": 0.0},
    "scan_poses": [[200, 0, 300, 0, 0]],
    "bins": {"cube": [0, 250, 150, 0, 0]},
}


def make_ctrl():
    drv = FakeDriver(JointState.from_arm([200, 0, 300, 0, 0], gripper=0.0))
    drv.connect()
    return RobotController(drv, CartesianKinematics(), CFG, sleep=lambda _: None), drv
