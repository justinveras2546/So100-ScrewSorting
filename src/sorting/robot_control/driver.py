"""Accès matériel au bras. SEUL module du projet qui importe lerobot (import paresseux).

Hypothèses vérifiées sur lerobot 0.6.1 (lerobot/robots/so_follower/) :
- classes `SOFollower` et `SOFollowerRobotConfig` dans `lerobot.robots.so_follower`,
  le type "so100_follower" est enregistré sur SOFollowerRobotConfig (alias SO100Follower*).
- `use_degrees=True` (défaut) : les 5 joints du bras sont en DEGRÉS, avec 0° au MILIEU
  de la plage enregistrée pendant la calibration LeRobot (pas le zéro URDF) ;
  la pince est toujours en plage normalisée 0..100.
  Avec use_degrees=False, les joints seraient en plage -100..100 : non supporté ici.
- get_observation() -> {"<moteur>.pos": float, ...}, send_action({"<moteur>.pos": float})
  renvoie l'action réellement envoyée (éventuellement bridée par max_relative_target).
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from typing import Any

from sorting.types import ARM_JOINTS, GRIPPER, MOTORS, JointState

log = logging.getLogger(__name__)


class Driver(ABC):
    """Interface minimale d'un bras : angles en degrés (pince 0..100)."""

    @abstractmethod
    def connect(self) -> None: ...

    @abstractmethod
    def disconnect(self) -> None: ...

    @abstractmethod
    def read_joints(self) -> JointState: ...

    @abstractmethod
    def write_joints(self, q: JointState) -> JointState:
        """Envoie une consigne (moteurs absents = inchangés). Renvoie la consigne envoyée."""

    def set_torque(self, enabled: bool) -> None:
        """Active/désactive le couple (pour déplacer le bras à la main)."""

    def __enter__(self) -> "Driver":
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.disconnect()


class FakeDriver(Driver):
    """Bras simulé : la position lue est la dernière consigne. Pour tester sans matériel."""

    def __init__(self, initial: JointState | None = None):
        self.state = initial.copy() if initial else JointState({m: 0.0 for m in MOTORS})
        self.history: list[JointState] = []
        self.connected = False

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.connected = False

    def read_joints(self) -> JointState:
        return self.state.copy()

    def write_joints(self, q: JointState) -> JointState:
        unknown = set(q.positions) - set(MOTORS)
        if unknown:
            raise KeyError(f"Moteurs inconnus : {unknown}")
        self.state.positions.update(q.positions)
        self.history.append(q.copy())
        return q.copy()


class LeRobotDriver(Driver):
    """Driver réel via lerobot (SOFollower, type so100_follower, use_degrees=True)."""

    def __init__(self, port: str, robot_id: str = "so100_follower", max_relative_target: float | None = None,
                 calibrate: bool = True, gripper_limits: dict[str, int] | None = None):
        self.port = port
        self.robot_id = robot_id
        self.max_relative_target = max_relative_target
        self.calibrate = calibrate
        self.gripper_limits = gripper_limits or {}  # registres Feetech de la pince, remplace les valeurs LeRobot
        self.connect_retries = 3
        self._robot: Any = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "LeRobotDriver":
        grip = cfg.get("gripper", {})
        limits = {reg: int(grip[key]) for key, reg in (("max_torque", "Max_Torque_Limit"),
                                                       ("protection_current", "Protection_Current"),
                                                       ("overload_torque", "Overload_Torque")) if key in grip}
        return cls(cfg["port"], cfg.get("id", "so100_follower"), cfg.get("max_relative_target"), gripper_limits=limits)

    def connect(self) -> None:
        try:
            from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
        except ImportError as e:  # pragma: no cover - dépend de l'extra "robot"
            raise ImportError('lerobot absent : pip install -e ".[robot]"') from e
        config = SOFollowerRobotConfig(
            port=self.port,
            id=self.robot_id,
            use_degrees=True,
            max_relative_target=self.max_relative_target,
        )
        # Le bus Feetech renvoie parfois un paquet perdu ou corrompu (faux contact, chute de
        # tension) pendant la configuration : on retente quelques fois avant d'abandonner.
        for attempt in range(1, self.connect_retries + 1):
            self._robot = SOFollower(config)
            try:
                self._robot.connect(calibrate=self.calibrate)
                break
            except ConnectionError as e:
                try:
                    self._robot.bus.disconnect(disable_torque=False)
                except Exception:  # port déjà fermé ou bus dans un état incohérent
                    pass
                if attempt == self.connect_retries:
                    raise
                log.warning("Connexion au bras : %s (essai %d/%d), nouvel essai", e, attempt, self.connect_retries)
                print(f"Connexion au bras : erreur de communication (essai {attempt}/{self.connect_retries}), nouvel essai...")
                time.sleep(0.5)
        if self.gripper_limits:
            # LeRobot bride la pince (couple 50 %, 25 % en surcharge) contre l'échauffement : trop
            # faible pour serrer une vis inox. Seul le moteur de la pince est désactivé le temps
            # d'écrire ses registres (EEPROM), le reste du bras garde son couple.
            bus = self._robot.bus
            with bus.torque_disabled("gripper"):
                for reg, value in self.gripper_limits.items():
                    bus.write(reg, "gripper", value)
            log.info("Pince : %s", self.gripper_limits)
        log.info("Bras connecté sur %s", self.port)

    def disconnect(self) -> None:
        if self._robot is not None:
            self._robot.disconnect()
            self._robot = None

    def read_joints(self) -> JointState:
        obs = self._robot.get_observation()
        return JointState({m: float(obs[f"{m}.pos"]) for m in MOTORS})

    def write_joints(self, q: JointState) -> JointState:
        action = {f"{m}.pos": float(v) for m, v in q.positions.items()}
        sent = self._robot.send_action(action)
        return JointState({k.removesuffix(".pos"): float(v) for k, v in sent.items()})

    def set_torque(self, enabled: bool) -> None:
        bus = self._robot.bus
        bus.enable_torque() if enabled else bus.disable_torque()


__all__ = ["ARM_JOINTS", "GRIPPER", "Driver", "FakeDriver", "LeRobotDriver"]
