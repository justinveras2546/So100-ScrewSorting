"""Construction des objets à partir des fichiers de configuration (utilisé par les scripts)."""

from __future__ import annotations

from typing import Any

from sorting.config import PROJECT_ROOT, resolve
from sorting.robot_control.controller import RobotController
from sorting.robot_control.driver import Driver, FakeDriver, LeRobotDriver


def make_driver(robot_cfg: dict[str, Any], fake: bool) -> Driver:
    """FakeDriver si `fake`, sinon LeRobotDriver."""
    return FakeDriver() if fake else LeRobotDriver.from_config(robot_cfg)


def make_kinematics(robot_cfg: dict[str, Any]):
    """Cinématique ikpy depuis le URDF (import paresseux : ikpy n'est requis que pour la FK/IK)."""
    from sorting.geometry.kinematics import Kinematics

    kin = robot_cfg["kinematics"]
    if not resolve(kin["urdf"]).exists():
        raise FileNotFoundError(f"URDF introuvable : {resolve(kin['urdf'])} (voir urdf/README.md)")
    return Kinematics.from_config(kin, root=PROJECT_ROOT)


def make_controller(robot_cfg: dict[str, Any], fake: bool, with_kinematics: bool = True) -> RobotController:
    """Driver + cinématique + contrôleur (driver non connecté).

    `with_kinematics=False` : pas de URDF requis, seuls les mouvements articulaires
    sans garde-fou cartésien sont possibles (move_to_joints(..., check=False)).
    """
    kin = make_kinematics(robot_cfg) if with_kinematics else None
    return RobotController(make_driver(robot_cfg, fake), kin, robot_cfg)
