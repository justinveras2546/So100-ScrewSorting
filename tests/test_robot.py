"""Correction de l'erreur statique des servos (bras simulé, sans matériel)."""

import numpy as np

from lib import robot

TARGET = np.array([10.0, 20.0, 30.0, 40.0, 50.0])
FAKE_WRITE = robot._fake_write


def _move(correction: dict, monkeypatch) -> np.ndarray:
    """Servo qui s'arrête avant la consigne : -4° sur l'épaule, -3° sur le coude."""
    def saggy(bot, positions):
        positions = dict(positions)
        for name, sag in (("shoulder_lift", 4.0), ("elbow_flex", 3.0)):
            if name in positions:
                positions[name] -= sag
        return FAKE_WRITE(bot, positions)

    monkeypatch.setattr(robot, "_fake_write", saggy)
    bot = robot.connect({"motion": {"settle_correction": correction}}, fake=True, with_kin=False)
    bot["sleep"] = lambda s: None
    robot.move_q(bot, TARGET, check=False)
    return TARGET - robot.read_q(bot)


def test_settle_correction_reaches_target(monkeypatch):
    assert np.allclose(_move({}, monkeypatch), [0, 4, 3, 0, 0])  # désactivée par défaut
    assert np.max(np.abs(_move({"iterations": 4, "tol_deg": 0.3, "wait_s": 0}, monkeypatch))) <= 0.3


def test_settle_correction_is_bounded(monkeypatch):
    err = _move({"iterations": 4, "tol_deg": 0.3, "max_deg": 2.0, "wait_s": 0}, monkeypatch)
    assert np.allclose(err, [0, 2, 1, 0, 0])  # ne pousse pas au-delà de max_deg
