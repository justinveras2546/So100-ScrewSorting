"""Pilotage du bras SO-101 : connexion LeRobot (ou bras simulé), mouvements, pince, garde-fous.

SEUL module du projet qui importe lerobot (import paresseux). Hypothèses vérifiées sur
lerobot 0.6.1 (lerobot/robots/so_follower/) :
- `use_degrees=True` : les 5 joints du bras sont en DEGRÉS, avec 0° au MILIEU de la plage
  enregistrée pendant la calibration LeRobot (pas le zéro URDF) ; pince en 0..100.
- get_observation() -> {"<moteur>.pos": float}, send_action({"<moteur>.pos": float}) renvoie
  l'action réellement envoyée (éventuellement bridée par max_relative_target).

Le bras est un dict `bot` créé par connect() (ou `with robot.session(...) as bot`) :
hw (robot LeRobot, None en simulé), cfg (section robot), kin (cinématique ou None),
q_cmd (derniers angles bras commandés), réglages lus dans la config.
Angles bras : np.array de 5 valeurs (ordre ARM_JOINTS) ; pince : float 0..100.
"""

import logging
import time
from contextlib import contextmanager

import numpy as np

from lib import kin as kin_
from lib.kin import ARM_JOINTS, IKError

log = logging.getLogger(__name__)

GRIPPER = "gripper"
MOTORS = ARM_JOINTS + (GRIPPER,)


class SafetyError(RuntimeError):
    """Consigne refusée par un garde-fou (workspace, vitesse)."""


# ======================================================================
# Connexion
# ======================================================================
def connect(rcfg: dict, fake: bool = False, with_kin: bool = True) -> dict:
    """Connecte le bras (ou crée un bras simulé : position lue = dernière consigne)."""
    motion = rcfg.get("motion", {})
    corr = motion.get("settle_correction", {}) or {}
    ws = rcfg.get("workspace", {})
    grip = rcfg.get("gripper", {})
    bot = {
        "cfg": rcfg, "hw": None, "kin": kin_.load(rcfg["kinematics"]) if with_kin else None,
        "state": {m: 0.0 for m in MOTORS}, "q_cmd": None, "sleep": time.sleep,
        "max_speed": float(motion.get("max_speed_deg_s", 45.0)), "rate_hz": float(motion.get("rate_hz", 30.0)),
        # Correction de l'erreur statique des servos (gain faible + poids du bras) : après le
        # mouvement, la consigne est décalée de l'écart mesuré jusqu'à atteindre la cible.
        "corr_iters": int(corr.get("iterations", 0)), "corr_tol": float(corr.get("tol_deg", 0.3)),
        "corr_max": float(corr.get("max_deg", 5.0)), "corr_wait": float(corr.get("wait_s", 0.3)),
        "z_min": float(ws.get("z_min", 0.01)), "r_max": float(ws.get("r_max", 0.40)),
        # centre de la portée = axe de shoulder_pan dans le repère base (pas forcément l'origine)
        "r_center": np.asarray(ws.get("r_center", (0.0, 0.0)), dtype=float),
        "grip_open": float(grip.get("open", 60.0)), "grip_closed": float(grip.get("closed", 5.0)),
        "grip_wait": float(grip.get("wait_s", 0.6)),
    }
    if not fake:
        bot["hw"] = _connect_lerobot(rcfg)
    return bot


def _connect_lerobot(rcfg: dict, retries: int = 3):
    try:
        from lerobot.robots.so_follower import SOFollower, SOFollowerRobotConfig
    except ImportError as e:  # dépendance optionnelle
        raise ImportError('lerobot absent : pip install -e ".[robot]"') from e
    config = SOFollowerRobotConfig(port=rcfg["port"], id=rcfg.get("id", "so100_follower"), use_degrees=True,
                                   max_relative_target=rcfg.get("max_relative_target"))
    # Le bus Feetech renvoie parfois un paquet perdu ou corrompu (faux contact, chute de
    # tension) pendant la configuration : on retente quelques fois avant d'abandonner.
    for attempt in range(1, retries + 1):
        hw = SOFollower(config)
        try:
            hw.connect(calibrate=True)
            break
        except ConnectionError as e:
            try:
                hw.bus.disconnect(disable_torque=False)
            except Exception:  # port déjà fermé ou bus dans un état incohérent
                pass
            if attempt == retries:
                raise
            log.warning("Connexion au bras : %s (essai %d/%d), nouvel essai", e, attempt, retries)
            print(f"Connexion au bras : erreur de communication (essai {attempt}/{retries}), nouvel essai...")
            time.sleep(0.5)
    grip = rcfg.get("gripper", {})
    limits = {reg: int(grip[key]) for key, reg in (("max_torque", "Max_Torque_Limit"),
                                                   ("protection_current", "Protection_Current"),
                                                   ("overload_torque", "Overload_Torque")) if key in grip}
    if limits:
        # LeRobot bride la pince (couple 50 %, 25 % en surcharge) contre l'échauffement : trop
        # faible pour serrer une vis inox. Seul le moteur de la pince est désactivé le temps
        # d'écrire ses registres (EEPROM), le reste du bras garde son couple.
        with hw.bus.torque_disabled("gripper"):
            for reg, value in limits.items():
                hw.bus.write(reg, "gripper", value)
        log.info("Pince : %s", limits)
    log.info("Bras connecté sur %s", rcfg["port"])
    return hw


def disconnect(bot: dict) -> None:
    """Déconnecte le bras. ATTENTION : LeRobot coupe alors le couple, le bras retombe."""
    if bot["hw"] is not None:
        bot["hw"].disconnect()
        bot["hw"] = None


@contextmanager
def session(rcfg: dict, fake: bool = False, with_kin: bool = True):
    bot = connect(rcfg, fake, with_kin)
    try:
        yield bot
    finally:
        disconnect(bot)


# ======================================================================
# Lecture / écriture
# ======================================================================
def read(bot: dict) -> dict:
    """Positions de tous les moteurs {nom: valeur}."""
    if bot["hw"] is None:
        return dict(bot["state"])
    obs = bot["hw"].get_observation()
    return {m: float(obs[f"{m}.pos"]) for m in MOTORS}


def read_q(bot: dict) -> np.ndarray:
    """Angles bras (deg driver), ordre ARM_JOINTS."""
    pos = read(bot)
    return np.array([pos[n] for n in ARM_JOINTS])


def read_gripper(bot: dict) -> float:
    return read(bot)[GRIPPER]


def _fake_write(bot: dict, positions: dict) -> dict:
    unknown = set(positions) - set(MOTORS)
    if unknown:
        raise KeyError(f"Moteurs inconnus : {unknown}")
    bot["state"].update(positions)
    return dict(positions)


def write(bot: dict, positions: dict) -> dict:
    """Envoie une consigne {moteur: valeur} (moteurs absents inchangés) ; renvoie la consigne envoyée."""
    if all(n in positions for n in ARM_JOINTS):
        bot["q_cmd"] = np.array([positions[n] for n in ARM_JOINTS])  # pour le retour vidéo
    if GRIPPER in positions:
        bot["grip_cmd"] = float(positions[GRIPPER])  # pour la visualisation (lib/viz.py)
    if bot["hw"] is None:
        return _fake_write(bot, positions)
    sent = bot["hw"].send_action({f"{m}.pos": float(v) for m, v in positions.items()})
    return {k.removesuffix(".pos"): float(v) for k, v in sent.items()}


def write_q(bot: dict, q_arm) -> dict:
    return write(bot, dict(zip(ARM_JOINTS, map(float, q_arm))))


def set_torque(bot: dict, enabled: bool) -> None:
    if bot["hw"] is not None:
        bus = bot["hw"].bus
        bus.enable_torque() if enabled else bus.disable_torque()


def release(bot: dict) -> None:
    """Coupe le couple : le bras se déplace à la main (attention, il tombe s'il n'est pas tenu)."""
    set_torque(bot, False)


def hold(bot: dict) -> np.ndarray:
    """Réactive le couple SANS à-coup : la consigne est d'abord recopiée sur la position lue.

    Sans cela, les servos repartiraient vers la dernière consigne écrite avant la coupure du
    couple, ce qui peut faire sauter le bras. Renvoie les angles bras.
    """
    pos = read(bot)
    write(bot, pos)
    set_torque(bot, True)
    return np.array([pos[n] for n in ARM_JOINTS])


# ======================================================================
# Garde-fous
# ======================================================================
def check_pose(bot: dict, T: np.ndarray) -> None:
    """Lève SafetyError si la position TCP sort du workspace."""
    x, y, z = T[:3, 3]
    if z < bot["z_min"] - 1e-9:
        raise SafetyError(f"z={z:.3f} m < z_min={bot['z_min']:.3f} m")
    r = float(np.hypot(x - bot["r_center"][0], y - bot["r_center"][1]))
    if r > bot["r_max"]:
        raise SafetyError(f"portée {r:.3f} m > r_max={bot['r_max']:.3f} m")


def check_q(bot: dict, q_arm) -> None:
    """Vérifie, via la FK, qu'une configuration articulaire est dans le workspace."""
    if bot["kin"] is None:
        raise SafetyError("pas de cinématique chargée : utiliser check=False pour un mouvement articulaire")
    check_pose(bot, kin_.fk(bot["kin"], q_arm))


def reachable(bot: dict, T: np.ndarray) -> bool:
    """La pose T est-elle dans le workspace et atteignable par l'IK depuis la position actuelle ?"""
    try:
        check_pose(bot, T)
        kin_.ik(bot["kin"], T, q_init=read_q(bot))
        return True
    except (IKError, SafetyError):
        return False


# ======================================================================
# Mouvements
# ======================================================================
def move_q(bot: dict, q_arm, speed_deg_s: float | None = None, check: bool = True, correct: bool = True) -> None:
    """Interpolation linéaire articulaire à ~rate_hz, vitesse bornée par max_speed, puis
    correction de l'erreur statique (correct=False : sans, pour les trajets qui n'ont pas
    besoin de précision ; jusqu'à iterations x wait_s secondes de gagnées)."""
    speed = min(speed_deg_s or bot["max_speed"], bot["max_speed"])
    if speed <= 0:
        raise SafetyError("vitesse nulle ou négative")
    q0, q1 = read_q(bot), np.asarray(q_arm, float)
    if check:
        check_q(bot, q1)
    bot["q_goal"] = q1
    n_steps = max(1, int(np.ceil(np.max(np.abs(q1 - q0), initial=0.0) / speed * bot["rate_hz"])))
    for k in range(1, n_steps + 1):
        q = q0 + (q1 - q0) * k / n_steps
        if check:
            check_q(bot, q)
        write_q(bot, q)
        bot["sleep"](1.0 / bot["rate_hz"])
    if correct and bot["corr_iters"] > 0:
        settle_correct(bot, q1)


def wait_still(bot: dict, timeout: float = 8.0, still_deg: float = 0.3, period: float = 0.15) -> np.ndarray:
    """Attend que le bras soit réellement immobile (deux lectures de suite à moins de still_deg
    d'écart) : les servos peuvent encore rouler après la dernière consigne. Renvoie les angles."""
    t_end = time.time() + timeout
    prev, n_still = read_q(bot), 0
    while time.time() < t_end:
        bot["sleep"](period)
        q = read_q(bot)
        n_still = n_still + 1 if np.max(np.abs(q - prev)) < still_deg else 0
        if n_still >= 2:
            return q
        prev = q
    log.warning("bras encore en mouvement après %.0f s", timeout)
    return read_q(bot)


def settle_correct(bot: dict, goal) -> np.ndarray:
    """Boucle « intégrale » logicielle : consigne = cible + somme des écarts mesurés.

    La correction totale est bornée à ±corr_max (un bras bloqué par un obstacle ne doit pas
    être poussé davantage). Renvoie l'écart final (deg) cible - mesuré, ordre ARM_JOINTS.
    """
    goal = np.asarray(goal, float)
    offset = np.zeros(len(ARM_JOINTS))
    err = goal - read_q(bot)
    for _ in range(bot["corr_iters"]):
        bot["sleep"](bot["corr_wait"])
        err = goal - read_q(bot)
        if np.max(np.abs(err)) <= bot["corr_tol"]:
            break
        offset = np.clip(offset + err, -bot["corr_max"], bot["corr_max"])
        write_q(bot, goal + offset)
    log.debug("correction statique : écart final %s deg", np.round(err, 2))
    return err


def move_pose(bot: dict, T_base_gripper: np.ndarray, speed_deg_s: float | None = None,
              correct: bool = True) -> np.ndarray:
    """IK puis mouvement articulaire. Renvoie les angles bras visés."""
    check_pose(bot, T_base_gripper)
    q = kin_.ik(bot["kin"], T_base_gripper, q_init=read_q(bot))
    move_q(bot, q, speed_deg_s, correct=correct)
    return q


def gripper(bot: dict, value: float, tol: float = 2.0, max_writes: int = 6, wait: float | None = None) -> None:
    """Consigne de pince, répétée jusqu'à l'atteindre : LeRobot borne chaque commande à
    max_relative_target, et une pièce saisie bloque les mors (on s'arrête quand ils ne bougent plus).
    wait : attente après la dernière consigne (défaut gripper.wait_s ; plus court pour une
    ouverture, où il n'y a pas de blocage à attendre)."""
    step = float(bot["cfg"].get("max_relative_target") or 1e9) * 0.95  # sous la bride LeRobot
    last = None
    g = read_gripper(bot)
    for _ in range(max_writes + int(100 // step)):
        cmd = value if g is None else g + float(np.clip(value - g, -step, step))
        write(bot, {GRIPPER: float(cmd)})
        final_wait = bot["grip_wait"] if wait is None else wait
        bot["sleep"](final_wait if cmd == value else min(final_wait, bot["grip_wait"] / 3))
        g = read_gripper(bot)
        if g is None or abs(g - value) <= tol or (cmd == value and last is not None and abs(g - last) < 0.5):
            break
        last = g
