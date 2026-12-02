"""Prise et dépose (lib/pick.py) avec le bras simulé de lib/robot.py et une cinématique de
remplacement (ni ikpy ni scipy, ni matériel).

  python -m pytest tests/test_pick.py      ou      python tests/test_pick.py
"""

import sys
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lancé seul : rend lib/ importable

import numpy as np  # noqa: E402

from lib import kin, pick, robot  # noqa: E402
from lib.geom import make_T, rot_z  # noqa: E402

FAKE_KIN = {"approach_axis": "Z", "approach_sign": -1.0}  # pince verticale : -Z du TCP vers le bas


def raises(exc, fn, *args) -> bool:
    """fn(*args) lève-t-elle exc ? (pytest.raises sans pytest, pour lancer le fichier seul)"""
    try:
        fn(*args)
    except exc:
        return True
    return False


def fake_bot(q0=(0, 0, 0, 0, 0), z_min=.01):
    """Bras simulé sans attente, correction statique activée (3 itérations), aux angles q0."""
    rcfg = {"motion": {"settle_correction": {"iterations": 3, "wait_s": 0}}, "workspace": {"z_min": z_min},
            "gripper": {"wait_s": 0}}
    bot = robot.connect(rcfg, fake=True, with_kin=False)
    bot["kin"], bot["sleep"] = FAKE_KIN, (lambda s: None)
    robot._fake_write(bot, dict(zip(kin.ARM_JOINTS, map(float, q0))))
    return bot


def no_command(bot) -> bool:
    return bot["q_cmd"] is None and "grip_cmd" not in bot


def step_kinematics(z_fn):
    """FK : TCP à (0, 0, z_fn(q)), pince verticale ; butées +-100°."""
    def fk(_, q):
        return make_T(None, [0, 0, z_fn(np.asarray(q, float))])
    return mock.patch.multiple(kin, fk=fk, bounds_deg=lambda _: (np.full(5, -100.), np.full(5, 100.)))


def cartesian_kinematics():
    """q = (100 x, 100 y, 100 z, lacet, roulis) : FK et IK exactes, butées +-500°."""
    def fk(_, q):
        q = np.asarray(q, float)
        return make_T(rot_z(q[3]), q[:3] / 100)

    def ik(_, T, q_init=None):
        yaw = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
        return np.array([*(T[:3, 3] * 100), yaw, 0 if q_init is None else q_init[4]])
    return mock.patch.multiple(kin, fk=fk, ik=ik, bounds_deg=lambda _: (np.full(5, -500.), np.full(5, 500.)))


def test_roll_dev_wraps_around():
    assert pick.roll_dev([0, 0, 0, 0, 100], 100) == 0
    assert pick.roll_dev([0, 0, 0, 0, -170], 170) == 20  # par le plus court, à travers +-180°
    assert abs(pick.cross_yaw([1, 0, 0]) - 90) < 1e-12  # mors en travers d'une pièce selon x


def test_vertical_grasp_keeps_least_wrist_rotation():
    """Des deux lacets en travers de la pièce, celui qui tourne le moins le poignet ; None si aucun."""
    def ik(_, T, q_init=None):  # roulis = lacet visé
        return np.array([0, 0, 0, 0, np.degrees(np.arctan2(T[1, 0], T[0, 0]))])
    bot = fake_bot()
    with mock.patch.object(kin, "ik", ik):
        T_pre, T_grasp = pick.vertical_grasp(bot, [.1, 0], .05, [0, 1, 0], .05, 100.0, 90.0)
        # axe selon y -> lacets 180° et 360° (= 0°) : 180° est à 80° de la référence 100°, 0° à 100°
        np.testing.assert_allclose(T_grasp[:3, :3], rot_z(180.0), atol=1e-9)
        np.testing.assert_allclose(T_grasp[:3, 3], [.1, 0, .05])
        np.testing.assert_allclose(T_pre[:3, 3], [.1, 0, .10])
        assert pick.vertical_grasp(bot, [.1, 0], .05, [0, 1, 0], .05, 100.0, 70.0) is None  # poignet limité
        assert pick.vertical_grasp(bot, [.1, 0], .001, [0, 1, 0], .05, 100.0, 90.0) is None  # sous z_min
    assert no_command(bot)


def test_path_checks_intermediate_collision_without_motion():
    bot = fake_bot(z_min=.05)
    with step_kinematics(lambda q: .1 if abs(q[0] - 5) > 1 else 0):  # sous la table vers q0 = 5°
        assert raises(robot.SafetyError, pick.validate_path, bot, [np.zeros(5), np.array([10, 0, 0, 0, 0])])
    assert no_command(bot)


def test_nonfinite_and_limits():
    bot = fake_bot()
    with step_kinematics(lambda q: .1):
        for q in ([np.nan] * 5, [200] * 5):
            assert raises(ValueError, pick.validate_path, bot, [q])


def test_path_clear_near_bin_and_table():
    bin_ = {"drop": np.array([.2, 0, .08])}
    with cartesian_kinematics():
        assert pick.path_clear(FAKE_KIN, [0, 0, 10, 0, 0], [20, 0, 11, 0, 0], bin_, .04)
        assert not pick.path_clear(FAKE_KIN, [0, 0, 10, 0, 0], [20, 0, 9, 0, 0], bin_, .04)  # bord du bac
        assert not pick.path_clear(FAKE_KIN, [-20, 0, 5, 0, 0], [-10, 0, 6, 0, 0], bin_, .04)  # table


def test_fake_pick_without_settle_correction():
    bot = fake_bot()
    q0, qp, qg, qb = [0.] * 5, [1.] * 5, [2.] * 5, [-2.] * 5
    plan = {"q_observation": q0, "q_pre": qp, "descent": [qg], "drop": [qb], "open_value": 30,
            "path": [q0, qp, qg, qp, q0, qb, q0]}
    with step_kinematics(lambda q: .1), mock.patch.object(robot, "settle_correct") as corr:
        pick.execute_pick(bot, plan, 10.0)
    np.testing.assert_allclose(robot.read_q(bot), q0)
    corr.assert_not_called()  # la correction statique enverrait des consignes non vérifiées
    assert bot["corr_iters"] == 3
    assert robot.read_gripper(bot) == bot["grip_open"]


def test_tracking_error_stops_before_next_motion():
    """Bras qui s'arrête 4° avant la consigne : arrêt après le premier mouvement."""
    bot = fake_bot()
    fake_write = robot._fake_write

    def saggy(b, positions):
        positions = dict(positions)
        if "shoulder_lift" in positions:
            positions["shoulder_lift"] -= 4.0
        return fake_write(b, positions)
    q0, qp = [0.] * 5, [0., 10., 0., 0., 0.]
    plan = {"q_observation": q0, "q_pre": qp, "descent": [qp], "drop": [q0], "open_value": 30,
            "path": [q0, qp, q0]}
    with step_kinematics(lambda q: .1), mock.patch.object(robot, "_fake_write", saggy):
        assert raises(RuntimeError, pick.execute_pick, bot, plan, 10.0, 3.0)
    assert bot["q_goal"].tolist() == qp  # aucun mouvement après celui vers la pré-approche
    assert "grip_cmd" in bot and robot.read_gripper(bot) == 30


def test_stale_pose_rejected_without_commands():
    bot = fake_bot()
    assert raises(ValueError, pick.execute_pick, bot, {"q_observation": [10.] * 5}, 10.0)
    assert no_command(bot)


def test_plan_and_execute_full_fake_kinematics():
    q0 = [0, 0, 10, 0, 100]
    bot = fake_bot(q0)
    drop = [[10, 0, 15, 0, 100]]
    with cartesian_kinematics():
        plan = pick.plan_pick(bot, [.05, 0, .055], [1, 0, 0], .05, q0, drop, 30)
        assert len(plan["descent"]) == 15
        np.testing.assert_allclose(plan["grasp_xyz_m"], [.05, 0, .05])
        assert plan["open_value"] == 30
        pick.execute_pick(bot, plan, 10.0)
        np.testing.assert_allclose(robot.read_q(bot), q0)
        assert raises(ValueError, pick.plan_pick, bot, [.05, 0, .055], [1, 0, 0], .05, q0, [], 30)  # bac inconnu
        assert raises(ValueError, pick.plan_pick, bot, [.05, 0, .055], [1, 0, 0], .005, q0, drop, 30)  # sous z_min


def test_drop_from_taught_pose_or_configured_marker():
    """Bac : pose apprise d'abord ; sinon marqueur bins.boxes.<bac> vu -> bin_drop / drop_poses."""
    bot = fake_bot()
    taught = {"A": [1, 2, 3, 4, 5]}
    cfg = {"robot": {"table_z": .041, "wrist_roll": {"ref": 100}},
           "bins": {"boxes": {"B": {"id": 3, "offset_mm": [0, 0, 0]}}, "approach": .05}}
    cal = {"T_gripper_camL": np.eye(4)}
    args = (bot, cfg, None, None, np.zeros(5), cal, np.zeros(3))
    assert pick.drop_angles("A", taught, *args) == [[1, 2, 3, 4, 5]]
    assert raises(ValueError, pick.drop_angles, "C", taught, *args)  # ni pose apprise, ni marqueur configuré
    with mock.patch("lib.markers.find_bin", return_value=None):
        assert raises(ValueError, pick.drop_angles, "B", taught, *args)  # marqueur non vu
    found = {"drop": np.array([.1, 0, .08])}
    with mock.patch("lib.markers.find_bin", return_value=found), \
            mock.patch.object(pick, "drop_poses", return_value=("pre", "drop")) as drop_poses:
        assert pick.drop_angles("B", taught, *args) == ["pre", "drop"]
    table_z, roll_ref, max_tilt, approach, z_floor, _ = drop_poses.call_args.args[2:]
    assert (table_z, roll_ref, max_tilt, approach) == (.041, 100.0, 45.0, .05)
    assert abs(z_floor - .1) < 1e-12  # plancher : marqueur + drop_margin_min


def test_drop_poses_lowered_until_reachable():
    """Dépose visée hors d'atteinte : abaissée par pas de 1 cm, pré-approche réduite."""
    bot = fake_bot()
    bin_ = {"drop": np.array([.1, 0, .08]), "drop_z": .13, "drop_height": None}

    def ik_tilted(_, p, roll, q_init=None, max_tilt=45.0):
        if p[2] > .115:  # rien au-dessus de 11,5 cm
            raise kin.IKError("trop haut")
        return np.array([*np.asarray(p) * 100, 0, roll]), 10.0
    with cartesian_kinematics(), mock.patch.object(kin, "ik_tilted", ik_tilted):
        pre, drop = pick.drop_poses(bot, bin_, .04, 100.0, 45.0, .05, .10, np.zeros(5))
        np.testing.assert_allclose(drop[:3] / 100, [.1, 0, .11])            # 13 -> 12 -> 11 cm
        np.testing.assert_allclose(pre[:3] / 100, [.1, 0, .11])             # sans pré-approche
        assert drop[4] == 100.0                                             # poignet à sa référence
        assert pick.drop_poses(bot, {**bin_, "drop_z": .20}, .04, 100.0, 45.0, .05, .15, np.zeros(5)) is None
    assert no_command(bot)


if __name__ == "__main__":  # sans pytest
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(f"ok  {name}")
