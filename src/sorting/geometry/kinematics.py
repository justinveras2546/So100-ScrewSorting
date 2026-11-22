"""Cinématique directe (ikpy, depuis le URDF) et inverse (moindres carrés scipy) du SO-101.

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
_DOWN = np.array([0.0, 0.0, -1.0])
_DEG = 180.0 / np.pi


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

    def ik(self, T_target: np.ndarray, q_init=None, tol_pos: float = 2e-3, tol_axis_deg: float = 2.0,
           tol_yaw_deg: float = 5.0) -> np.ndarray:
        """IK : T_base_gripper cible -> 5 angles driver (deg).

        Bras 5 DDL : on impose la position, l'axe d'approche vertical (vers le bas) et le
        lacet de T_target, dans les butées du URDF. Moindres carrés bornés (scipy) lancés
        depuis q_init puis depuis une grille de configurations « coude haut » : l'optimiseur
        local d'ikpy restait bloqué dans des minimums locaux. Parmi les solutions valides,
        on garde la plus proche de q_init (continuité du mouvement).
        Lève IKError si la position ou l'axe d'approche ne sont pas atteints.
        """
        from scipy.optimize import least_squares

        q0 = np.zeros(len(ARM_JOINTS)) if q_init is None else np.asarray(q_init, dtype=float)
        lo, hi = self.bounds_deg()
        p_t = np.asarray(T_target[:3, 3], dtype=float)
        yaw_t = self._yaw_dir(T_target)

        def residuals(q):
            T = self.fk(q)
            r_pos = (T[:3, 3] - p_t) * 1000.0                     # mm
            r_axis = np.cross(self._approach(T), _DOWN) * _DEG    # ~deg
            r_yaw = (self._yaw_dir(T) - yaw_t) * _DEG             # ~deg
            return np.concatenate([r_pos, r_axis, r_yaw])

        best, valid = None, []
        for seed in self._ik_seeds(q0, lo, hi):
            sol = least_squares(residuals, seed, bounds=(lo, hi), method="trf", max_nfev=300,
                                xtol=1e-10, ftol=1e-10)
            errs = self._pose_errors(sol.x, p_t, yaw_t)
            if best is None or errs[0] + errs[1] / 1000 < best[1][0] + best[1][1] / 1000:
                best = (sol.x, errs)
            if errs[0] <= tol_pos and errs[1] <= tol_axis_deg:
                valid.append((sol.x, errs))
                if len(valid) >= 3 or np.allclose(seed, np.clip(q0, lo, hi)):
                    break  # la graine q_init a convergé : solution continue, inutile de chercher plus

        if not valid:
            q, (e_pos, e_axis, _) = best
            raise IKError(f"IK : cible non atteinte (position {e_pos * 1000:.1f} mm, axe {e_axis:.1f}°)")
        q, (_, _, e_yaw) = min(valid, key=lambda s: np.linalg.norm(s[0] - q0))
        if e_yaw > tol_yaw_deg:
            log.warning("IK : lacet non atteint (%.1f°)", e_yaw)
        return q

    def bounds_deg(self) -> tuple[np.ndarray, np.ndarray]:
        """Butées articulaires du URDF converties en degrés driver."""
        b = np.array([self.chain.links[i].bounds for i in self._idx], dtype=float)
        ends = np.rad2deg(b) / self.signs[:, None] + self.offsets[:, None]
        # LeRobot (use_degrees) ne dépasse jamais +-180 deg, même pour le moteur à tour complet
        return np.maximum(ends.min(axis=1), -180.0), np.minimum(ends.max(axis=1), 180.0)

    def _approach(self, T: np.ndarray) -> np.ndarray:
        """Axe d'approche du TCP (doit valoir -z base pour une saisie verticale)."""
        return T[:3, _AXES[self.approach_axis]] * self.approach_sign

    def _yaw_dir(self, T: np.ndarray) -> np.ndarray:
        """Direction horizontale (cos, sin) du premier axe du TCP perpendiculaire à l'approche."""
        ref = 0 if self.approach_axis != "X" else 1
        v = T[:2, ref]
        return v / max(float(np.linalg.norm(v)), 1e-9)

    def _pose_errors(self, q, p_t, yaw_t) -> tuple[float, float, float]:
        """(position m, axe d'approche deg, lacet deg) de la configuration q."""
        T = self.fk(q)
        e_pos = float(np.linalg.norm(T[:3, 3] - p_t))
        e_axis = float(np.degrees(np.arccos(np.clip(self._approach(T) @ _DOWN, -1.0, 1.0))))
        e_yaw = float(np.degrees(np.arccos(np.clip(self._yaw_dir(T) @ yaw_t, -1.0, 1.0))))
        return e_pos, e_axis, e_yaw

    @staticmethod
    def _ik_seeds(q0, lo, hi):
        """q_init d'abord, puis une grille de postures (épaule, coude, poignet) autour de q_init."""
        yield np.clip(q0, lo, hi)
        for lift in (-40.0, -10.0, 20.0):
            for elbow in (20.0, 50.0, 80.0):
                for flex in (30.0, 60.0, 90.0):
                    yield np.clip(np.array([q0[0], lift, elbow, flex, q0[4]]), lo + 1e-6, hi - 1e-6)
