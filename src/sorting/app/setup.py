"""Construction des objets à partir des fichiers de configuration (utilisé par les scripts)."""

from __future__ import annotations

from typing import Any

from sorting.config import PROJECT_ROOT, resolve
from sorting.geometry.kinematics import Kinematics
from sorting.robot.controller import RobotController
from sorting.robot.driver import Driver, FakeDriver, LeRobotDriver


def make_driver(robot_cfg: dict[str, Any], fake: bool) -> Driver:
    """FakeDriver si `fake`, sinon LeRobotDriver."""
    return FakeDriver() if fake else LeRobotDriver.from_config(robot_cfg)


def make_kinematics(robot_cfg: dict[str, Any]) -> Kinematics:
    kin = robot_cfg["kinematics"]
    if not resolve(kin["urdf"]).exists():
        raise FileNotFoundError(f"URDF introuvable : {resolve(kin['urdf'])} (voir urdf/README.md)")
    return Kinematics.from_config(kin, root=PROJECT_ROOT)


def make_controller(robot_cfg: dict[str, Any], fake: bool) -> RobotController:
    """Driver + cinématique + contrôleur (driver non connecté)."""
    return RobotController(make_driver(robot_cfg, fake), make_kinematics(robot_cfg), robot_cfg)
