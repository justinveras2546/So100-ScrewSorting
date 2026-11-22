"""Contrôle haut niveau : trajectoires articulaires, pick & place, garde-fous."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Protocol

import numpy as np

from sorting.geometry.transforms import make_T
from sorting.robot_control.driver import Driver
from sorting.types import ARM_JOINTS, GRIPPER, JointState

log = logging.getLogger(__name__)


class SafetyError(RuntimeError):
    """Consigne refusée par un garde-fou (workspace, vitesse)."""


class KinematicsLike(Protocol):
    def fk(self, q_deg) -> np.ndarray: ...
    def ik(self, T_target: np.ndarray, q_init=None) -> np.ndarray: ...


class RobotController:
    """Pilote le bras via un Driver et une cinématique (angles driver en degrés)."""

    def __init__(self, driver: Driver, kinematics: KinematicsLike | None, cfg: dict[str, Any], sleep: Callable[[float], None] = time.sleep):
        self.driver = driver
        self.kin = kinematics
        self.cfg = cfg
        self.sleep = sleep
        motion = cfg.get("motion", {})
        self.max_speed = float(motion.get("max_speed_deg_s", 45.0))
        self.rate_hz = float(motion.get("rate_hz", 30.0))
        # Correction de l'erreur statique des servos (gain faible + poids du bras) : après le
        # mouvement, la consigne est décalée de l'écart mesuré jusqu'à atteindre la cible.
        corr = motion.get("settle_correction", {}) or {}
        self.corr_iters = int(corr.get("iterations", 0))
        self.corr_tol = float(corr.get("tol_deg", 0.3))
        self.corr_max = float(corr.get("max_deg", 5.0))
        self.corr_wait = float(corr.get("wait_s", 0.3))
        ws = cfg.get("workspace", {})
        self.z_min = float(ws.get("z_min", 0.01))
        self.r_max = float(ws.get("r_max", 0.40))
        # centre de la portée = axe de shoulder_pan dans le repère base (pas forcément l'origine)
        self.r_center = np.asarray(ws.get("r_center", (0.0, 0.0)), dtype=float)
        self.approach_height = float(ws.get("approach_height", 0.05))
        self.grasp_z_offset = float(ws.get("grasp_z_offset", 0.0))
        grip = cfg.get("gripper", {})
        self.grip_open = float(grip.get("open", 60.0))
        self.grip_closed = float(grip.get("closed", 5.0))
        self.grip_wait = float(grip.get("wait_s", 0.6))

    # --- garde-fous ---
    def check_pose(self, T: np.ndarray) -> None:
        """Lève SafetyError si la position TCP sort du workspace."""
        x, y, z = T[:3, 3]
        if z < self.z_min - 1e-9:
            raise SafetyError(f"z={z:.3f} m < z_min={self.z_min:.3f} m")
        r = float(np.hypot(x - self.r_center[0], y - self.r_center[1]))
        if r > self.r_max:
            raise SafetyError(f"portée {r:.3f} m > r_max={self.r_max:.3f} m")

    def check_joints(self, q_arm) -> None:
        """Vérifie, via la FK, qu'une configuration articulaire est dans le workspace."""
        if self.kin is None:
            raise SafetyError("pas de cinématique chargée : utiliser check=False pour un mouvement articulaire")
        self.check_pose(self.kin.fk(q_arm))

    # --- couple ---
    def release(self) -> None:
        """Coupe le couple : le bras se déplace à la main (attention, il tombe s'il n'est pas tenu)."""
        self.driver.set_torque(False)

    def hold_current(self) -> JointState:
        """Réactive le couple SANS à-coup : la consigne est d'abord recopiée sur la position lue.

        Sans cela, les servos repartiraient vers la dernière consigne écrite avant la
        coupure du couple, ce qui peut faire sauter le bras.
        """
        q = self.current()
        self.driver.write_joints(q)
        self.driver.set_torque(True)
        return q

    # --- mouvements ---
    def current(self) -> JointState:
        return self.driver.read_joints()

    def move_to_joints(self, target: JointState, speed_deg_s: float | None = None, check: bool = True) -> None:
        """Interpolation linéaire articulaire à ~rate_hz, vitesse bornée par max_speed."""
        speed = min(speed_deg_s or self.max_speed, self.max_speed)
        if speed <= 0:
            raise SafetyError("vitesse nulle ou négative")
        start = self.current()
        names = [n for n in target.positions if n in start.positions]
        q0 = np.array([start.positions[n] for n in names])
        q1 = np.array([target.positions[n] for n in names])
        has_arm = all(n in target.positions for n in ARM_JOINTS)
        if check and has_arm:
            self.check_joints(target.arm())
        n_steps = max(1, int(np.ceil(np.max(np.abs(q1 - q0), initial=0.0) / speed * self.rate_hz)))
        dt = 1.0 / self.rate_hz
        for k in range(1, n_steps + 1):
            q = q0 + (q1 - q0) * k / n_steps
            step = JointState(dict(zip(names, map(float, q))))
            if check and has_arm:
                self.check_joints(step.arm())
            self.driver.write_joints(step)
            self.sleep(dt)
        if has_arm and self.corr_iters > 0:
            self._settle_correct(target)

    def _settle_correct(self, target: JointState) -> np.ndarray:
        """Boucle « intégrale » logicielle : consigne = cible + somme des écarts mesurés.

        La correction totale est bornée à ±corr_max (un bras bloqué par un obstacle ne doit pas
        être poussé davantage). Renvoie l'écart final (deg) cible - mesuré, ordre ARM_JOINTS.
        """
        goal = target.arm()
        offset = np.zeros(len(ARM_JOINTS))
        err = goal - self.current().arm()
        for _ in range(self.corr_iters):
            self.sleep(self.corr_wait)
            err = goal - self.current().arm()
            if np.max(np.abs(err)) <= self.corr_tol:
                break
            offset = np.clip(offset + err, -self.corr_max, self.corr_max)
            self.driver.write_joints(JointState(dict(zip(ARM_JOINTS, map(float, goal + offset)))))
        log.debug("correction statique : écart final %s deg", np.round(err, 2))
        return err

    def move_to_pose(self, T_base_gripper: np.ndarray, speed_deg_s: float | None = None) -> np.ndarray:
        """IK puis mouvement articulaire. Renvoie les angles bras atteints."""
        self.check_pose(T_base_gripper)
        q = self.kin.ik(T_base_gripper, q_init=self.current().arm())
        self.move_to_joints(JointState.from_arm(q), speed_deg_s)
        return q

    def set_gripper(self, value: float, tol: float = 2.0, max_writes: int = 6) -> None:
        """Consigne de pince, répétée jusqu'à l'atteindre : LeRobot borne chaque commande à
        max_relative_target, et une pièce saisie bloque les mors (on s'arrête quand ils ne bougent plus)."""
        step = float(self.cfg.get("max_relative_target") or 1e9) * 0.95  # sous la bride LeRobot
        last = None
        g = self.current().gripper
        for _ in range(max_writes + int(100 // step)):
            cmd = value if g is None else g + float(np.clip(value - g, -step, step))
            self.driver.write_joints(JointState({GRIPPER: float(cmd)}))
            self.sleep(self.grip_wait if cmd == value else self.grip_wait / 3)
            g = self.current().gripper
            if g is None or abs(g - value) <= tol or (cmd == value and last is not None and abs(g - last) < 0.5):
                break
            last = g

    def open_gripper(self) -> None:
        self.set_gripper(self.grip_open)

    def close_gripper(self) -> None:
        self.set_gripper(self.grip_closed)

    # --- primitives de tâche ---
    def go_scan_pose(self, i: int) -> None:
        """Va à la i-ème pose de scan (angles de robot.yaml)."""
        poses = self.cfg.get("scan_poses", [])
        self.move_to_joints(JointState.from_arm(poses[i]), check=False)

    @property
    def n_scan_poses(self) -> int:
        return len(self.cfg.get("scan_poses", []))

    def pick(self, T_base_obj: np.ndarray) -> None:
        """Pré-approche au-dessus de l'objet, descente, fermeture, remontée."""
        p = T_base_obj[:3, 3]
        R = T_base_obj[:3, :3]
        grasp_z = max(p[2] + self.grasp_z_offset, self.z_min)
        T_grasp = make_T(R, [p[0], p[1], grasp_z])
        T_pre = make_T(R, [p[0], p[1], grasp_z + self.approach_height])
        self.open_gripper()
        self.move_to_pose(T_pre)
        self.move_to_pose(T_grasp, speed_deg_s=self.max_speed / 2)
        self.close_gripper()
        self.move_to_pose(T_pre, speed_deg_s=self.max_speed / 2)

    def place(self, cls: str) -> None:
        """Dépose dans le bac de la classe (pose articulaire de robot.yaml)."""
        bins = self.cfg.get("bins", {})
        if cls not in bins:
            raise KeyError(f"Pas de bac configuré pour la classe '{cls}'")
        self.move_to_joints(JointState.from_arm(bins[cls]), check=False)
        self.open_gripper()
