import numpy as np
import pytest

from sorting.app.pipeline import Localizer, SortingPipeline
from sorting.geometry.transforms import invert_T, make_T, rot_x, rot_z
from sorting.robot.controller import SafetyError
from sorting.types import ARM_JOINTS, JointState
from sorting.vision.recognition import Match2D


from fakes import CFG, make_ctrl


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

    pipe = SortingPipeline(ctrl, lambda: np.zeros((480, 640, 3), np.uint8), StubRecognizer(), Localizer(K, None), T_gripper_cam)
    done = pipe.run()
    assert [d.cls for d in done] == ["cube"]
    np.testing.assert_allclose(done[0].position, obj, atol=1e-6)
    np.testing.assert_allclose(ctrl.current().arm(), CFG["bins"]["cube"])
    assert ctrl.current().gripper == 60.0
    assert set(ARM_JOINTS) <= set(ctrl.current().positions)
