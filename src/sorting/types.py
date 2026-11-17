"""Types partagés entre vision, robot et app."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ARM_JOINTS: tuple[str, ...] = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER = "gripper"
MOTORS: tuple[str, ...] = ARM_JOINTS + (GRIPPER,)


@dataclass
class Detection:
    """Objet détecté, pose exprimée dans le repère base du robot."""

    cls: str
    T_base_obj: np.ndarray  # 4x4
    score: float

    @property
    def position(self) -> np.ndarray:
        return self.T_base_obj[:3, 3]


@dataclass
class JointState:
    """Angles des moteurs en degrés (unités driver), pince en 0..100."""

    positions: dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_arm(cls, arm_deg, gripper: float | None = None) -> "JointState":
        """Construit un état depuis 5 angles bras (ordre ARM_JOINTS)."""
        arm = np.asarray(arm_deg, dtype=float).ravel()
        if arm.shape != (len(ARM_JOINTS),):
            raise ValueError(f"{len(ARM_JOINTS)} angles attendus, reçu {arm.shape}")
        pos = {name: float(v) for name, v in zip(ARM_JOINTS, arm)}
        if gripper is not None:
            pos[GRIPPER] = float(gripper)
        return cls(pos)

    def arm(self) -> np.ndarray:
        """Angles bras (deg) dans l'ordre ARM_JOINTS."""
        return np.array([self.positions[n] for n in ARM_JOINTS], dtype=float)

    @property
    def gripper(self) -> float | None:
        return self.positions.get(GRIPPER)

    def copy(self) -> "JointState":
        return JointState(dict(self.positions))
