"""Correction de l'erreur statique des servos (sans matériel)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sorting.robot_control.controller import RobotController  # noqa: E402
from sorting.robot_control.driver import FakeDriver  # noqa: E402
from sorting.types import JointState  # noqa: E402

TARGET = np.array([10.0, 20.0, 30.0, 40.0, 50.0])


class SaggyDriver(FakeDriver):
    """Servo qui s'arrête avant la consigne : -4° sur l'épaule, -3° sur le coude."""

    def write_joints(self, q):
        q = q.copy()
        for name, sag in (("shoulder_lift", 4.0), ("elbow_flex", 3.0)):
            if name in q.positions:
                q.positions[name] -= sag
        return super().write_joints(q)


def _move(correction: dict) -> np.ndarray:
    driver = SaggyDriver()
    driver.connect()
    ctrl = RobotController(driver, None, {"motion": {"settle_correction": correction}}, sleep=lambda s: None)
    ctrl.move_to_joints(JointState.from_arm(TARGET), check=False)
    return TARGET - ctrl.current().arm()


def test_settle_correction_reaches_target():
    assert np.allclose(_move({}), [0, 4, 3, 0, 0])  # désactivée par défaut
    assert np.max(np.abs(_move({"iterations": 4, "tol_deg": 0.3, "wait_s": 0}))) <= 0.3


def test_settle_correction_is_bounded():
    err = _move({"iterations": 4, "tol_deg": 0.3, "max_deg": 2.0, "wait_s": 0})
    assert np.allclose(err, [0, 2, 1, 0, 0])  # ne pousse pas au-delà de max_deg
