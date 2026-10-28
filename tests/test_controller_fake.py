import numpy as np
import pytest

from sorting.app.pipeline import Localizer, SortingPipeline
from sorting.geometry.transforms import invert_T, make_T, rot_x, rot_z
from sorting.robot.controller import RobotController, SafetyError
from sorting.robot.driver import FakeDriver
from sorting.types import ARM_JOINTS, JointState
from sorting.vision.recognition import Match2D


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


def test_move_to_joints_interpolates_and_respects_speed():
    ctrl, drv = make_ctrl()
    target = JointState.from_arm([230, 0, 300, 0, 0])
    ctrl.move_to_joints(target)
    np.testing.assert_allclose(ctrl.current().arm(), target.arm())
    steps = np.array([s.arm() for s in drv.history])
    deltas = np.abs(np.diff(np.vstack([[200, 0, 300, 0, 0], steps]), axis=0))
    assert len(steps) == 9  # 30 deg à 100 deg/s, 30 Hz
    assert deltas.max() <= 100.0 / 30.0 + 1e-9


def test_z_min_guard_blocks_motion():
    ctrl, drv = make_ctrl()
    with pytest.raises(SafetyError):
        ctrl.move_to_pose(make_T(rot_x(180), [0.2, 0.0, 0.0]))
    with pytest.raises(SafetyError):
        ctrl.move_to_joints(JointState.from_arm([200, 0, 5, 0, 0]))
    assert drv.history == []


def test_pick_sequence():
    ctrl, drv = make_ctrl()
    ctrl.pick(make_T(rot_z(30), [0.25, 0.05, 0.02]))
    grips = [s.gripper for s in drv.history if set(s.positions) == {"gripper"}]
    assert grips == [60.0, 5.0]
    z = [s.positions["elbow_flex"] for s in drv.history if "elbow_flex" in s.positions]
    assert min(z) == pytest.approx(20.0)  # descente jusqu'à l'objet
    assert z[-1] == pytest.approx(70.0)  # remontée de approach_height
    assert ctrl.current().positions["wrist_roll"] == pytest.approx(30.0)


def test_pipeline_with_fake_driver():
    ctrl, drv = make_ctrl()
    K = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    T_gripper_cam = make_T(rot_z(90), [0.03, 0.0, 0.0])
    obj = np.array([0.22, 0.03, 0.0])
    T_base_cam = ctrl.kin.fk(CFG["scan_poses"][0]) @ T_gripper_cam
    p_cam = invert_T(T_base_cam)[:3, :3] @ obj + invert_T(T_base_cam)[:3, 3]
    uv = (K @ p_cam)[:2] / p_cam[2]

    class StubRecognizer:
        def detect(self, img):
            return [Match2D("cube", (float(uv[0]), float(uv[1])), 0.0, 40, np.zeros((4, 2))),
                    Match2D("unknown", (320.0, 240.0), 0.0, 30, np.zeros((4, 2)))]

    pipe = SortingPipeline(ctrl, lambda: np.zeros((480, 640, 3), np.uint8), StubRecognizer(), Localizer(K, None, T_gripper_cam))
    done = pipe.run()
    assert [d.cls for d in done] == ["cube"]
    np.testing.assert_allclose(done[0].position, obj, atol=1e-6)
    np.testing.assert_allclose(ctrl.current().arm(), CFG["bins"]["cube"])
    assert ctrl.current().gripper == 60.0
    assert set(ARM_JOINTS) <= set(ctrl.current().positions)
