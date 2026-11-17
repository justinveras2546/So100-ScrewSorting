"""Cinématique directe/inverse du SO-100 via ikpy.

Les angles exposés sont en degrés « driver » (convention LeRobot use_degrees=True),
dans l'ordre ARM_JOINTS. La conversion vers les angles URDF est :
    q_urdf = sign * (q_driver - offset)
avec offset/sign mesurés et saisis dans config/robot.yaml (section kinematics).
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import Any

import numpy as np

from sorting.types import ARM_JOINTS

log = logging.getLogger(__name__)

_AXES = {"X": 0, "Y": 1, "Z": 2}


class IKError(RuntimeError):
    """La cinématique inverse n'a pas convergé vers la cible."""


class Kinematics:
    """FK/IK du bras 5 DDL, approche verticale (axe d'approche du TCP vers -z base)."""

    def __init__(
        self,
        urdf_path: str | Path,
        base_link: str | None = None,
        last_joint: str = "Wrist_Roll",
        joints: dict[str, str] | None = None,
        offsets_deg: dict[str, float] | None = None,
        signs: dict[str, float] | None = None,
        tcp_offset=(0.0, 0.0, 0.0),
        approach_axis: str = "Z",
    ):
        from ikpy.chain import Chain

        self.joint_names = joints or {
            "shoulder_pan": "Rotation",
            "shoulder_lift": "Pitch",
            "elbow_flex": "Elbow",
            "wrist_flex": "Wrist_Pitch",
            "wrist_roll": "Wrist_Roll",
        }
        self.offsets = np.array([(offsets_deg or {}).get(n, 0.0) for n in ARM_JOINTS], dtype=float)
        self.signs = np.array([(signs or {}).get(n, 1.0) for n in ARM_JOINTS], dtype=float)

        axis = approach_axis.strip().upper()
        self.approach_sign = -1.0 if axis.startswith("-") else 1.0
        self.approach_axis = axis.lstrip("+-")
        if self.approach_axis not in _AXES:
            raise ValueError(f"approach_axis invalide : {approach_axis}")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # ikpy avertit sur les liens fixes
            chain = Chain.from_urdf_file(
                str(urdf_path),
                base=base_link,
                tip={"name": last_joint, "type": "joint"},
                tip_offset=np.asarray(tcp_offset, dtype=float),
                symbolic=False,
            )
        link_names = [link.name for link in chain.links]
        missing = [j for j in self.joint_names.values() if j not in link_names]
        if missing:
            raise ValueError(f"Joints absents du URDF : {missing} (disponibles : {link_names})")
        # Indice de chaque joint bras (ordre ARM_JOINTS) dans le vecteur ikpy complet
        self._idx = [link_names.index(self.joint_names[n]) for n in ARM_JOINTS]
        mask = [False] * len(link_names)
        for i in self._idx:
            mask[i] = True
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.chain = Chain(chain.links, active_links_mask=mask, name="so100")

    @classmethod
    def from_config(cls, kin_cfg: dict[str, Any], root: Path | None = None) -> "Kinematics":
        """Construit depuis la section `kinematics` de robot.yaml."""
        urdf = Path(kin_cfg["urdf"])
        if root is not None and not urdf.is_absolute():
            urdf = root / urdf
        return cls(
            urdf,
            base_link=kin_cfg.get("base_link"),
            last_joint=kin_cfg.get("last_joint", "Wrist_Roll"),
            joints=kin_cfg.get("joints"),
            offsets_deg=kin_cfg.get("offsets_deg"),
            signs=kin_cfg.get("signs"),
            tcp_offset=kin_cfg.get("tcp_offset", (0.0, 0.0, 0.0)),
            approach_axis=kin_cfg.get("approach_axis", "Z"),
        )

    # --- conversions driver <-> ikpy ---
    def _to_full(self, q_deg) -> np.ndarray:
        q = np.asarray(q_deg, dtype=float).ravel()
        full = np.zeros(len(self.chain.links))
        full[self._idx] = np.deg2rad(self.signs * (q - self.offsets))
        return full

    def _from_full(self, full) -> np.ndarray:
        q_urdf = np.rad2deg(np.asarray(full)[self._idx])
        return q_urdf / self.signs + self.offsets

    # --- API ---
    def fk(self, q_deg) -> np.ndarray:
        """FK : 5 angles driver (deg) -> T_base_gripper (4x4, TCP)."""
        return np.asarray(self.chain.forward_kinematics(self._to_full(q_deg)), dtype=float)

    def ik(self, T_target: np.ndarray, q_init=None, tol_pos: float = 5e-3, tol_yaw_deg: float = 5.0) -> np.ndarray:
        """IK : T_base_gripper cible -> 5 angles driver (deg).

        Bras 5 DDL : on impose la position et l'axe d'approche vertical (vers le bas),
        puis wrist_roll est ajusté pour aligner le lacet sur celui de T_target.
        Lève IKError si l'erreur de position dépasse tol_pos (m).
        """
        q0 = np.zeros(len(ARM_JOINTS)) if q_init is None else np.asarray(q_init, dtype=float)
        target_pos = T_target[:3, 3]
        down = np.array([0.0, 0.0, -1.0]) * self.approach_sign
        full = self.chain.inverse_kinematics(
            target_position=target_pos,
            target_orientation=down,
            orientation_mode=self.approach_axis,
            initial_position=self._to_full(q0),
        )
        q = self._from_full(full)

        # Ajustement du lacet par wrist_roll (rotation autour de l'axe d'approche)
        T = self.fk(q)
        yaw_err = _yaw_about_down(T, T_target)
        roll = ARM_JOINTS.index("wrist_roll")
        for _ in range(2):
            q[roll] += self.signs[roll] * yaw_err * self._roll_dir(q)
            yaw_err = _yaw_about_down(self.fk(q), T_target)
        q[roll] = _wrap_deg(q[roll] - self.offsets[roll]) + self.offsets[roll]

        err = float(np.linalg.norm(self.fk(q)[:3, 3] - target_pos))
        if err > tol_pos:
            raise IKError(f"IK : erreur de position {err * 1000:.1f} mm > {tol_pos * 1000:.1f} mm")
        if abs(_yaw_about_down(self.fk(q), T_target)) > tol_yaw_deg:
            log.warning("IK : lacet non atteint (%.1f°)", _yaw_about_down(self.fk(q), T_target))
        return q

    def _roll_dir(self, q: np.ndarray) -> float:
        """Signe reliant +wrist_roll (URDF) à +lacet autour de z base (dépend du montage)."""
        roll = ARM_JOINTS.index("wrist_roll")
        dq = np.zeros_like(q)
        dq[roll] = self.signs[roll] * 1.0
        d = _yaw_about_down(self.fk(q + dq), self.fk(q))
        return 1.0 if d >= 0 else -1.0


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def _yaw_about_down(T: np.ndarray, T_ref: np.ndarray) -> float:
    """Différence de lacet (deg, autour de z base) entre les axes x de T_ref et T."""
    a = np.arctan2(T_ref[1, 0], T_ref[0, 0])
    b = np.arctan2(T[1, 0], T[0, 0])
    return float(np.degrees(np.arctan2(np.sin(a - b), np.cos(a - b))))
