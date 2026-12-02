"""Objets appris par photos (lib/objects.py, 7_sort_objects.py), sans matériel, torch ni modèle DINOv2.

La logique de reconnaissance (bibliothèque, seuils, ambiguïté) est testée avec un petit encodeur
de remplacement (couleur moyenne) ; le vrai DINOv2 est contrôlé sur photos par
tools/phone_recognition.py. Les mouvements utilisent le bras simulé de lib/robot.py et une
cinématique de remplacement (ni ikpy ni scipy).

  python -m pytest tests/test_objects.py      ou      python tests/test_objects.py
"""

import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lancé seul : rend lib/ importable

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lib import kin, objects, robot, stereo  # noqa: E402
from lib.geom import make_T, rot_z  # noqa: E402

sort = importlib.import_module("7_sort_objects")


def mean_colour_encoder() -> dict:
    """Même interface que l'encodeur DINOv2 : couleur moyenne normalisée de l'objet."""
    def describe(frame, mask):
        cut, cm = objects.crop(frame, mask)  # mêmes recadrage et contrôle du masque que DINOv2
        vec = cut[cm.astype(bool)].mean(axis=0)
        return {"embedding": (vec / np.linalg.norm(vec)).tolist()}
    return {"identity": "test:mean-colour", "describe": describe}


def object_image(colour=(20, 20, 220), center=(90, 90), angle=0, shape=(180, 180)):
    bg = np.full((*shape, 3), 100, np.uint8)
    im = bg.copy()
    mask = np.zeros(shape, np.uint8)
    box = cv2.boxPoints((center, (60, 30), angle)).astype(np.int32)
    cv2.fillPoly(mask, [box], 1)
    im[mask.astype(bool)] = colour
    return im, mask.astype(bool), bg


class ObjectTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.lib = objects.load_library(Path(self.tmp.name) / "library.json", mean_colour_encoder())

    def tearDown(self):
        self.tmp.cleanup()

    def test_reference_roundtrip_and_rotated_match(self):
        a, mask, _ = object_image()
        objects.teach(self.lib, "red", "A", a, mask)
        b, mb, _ = object_image((220, 20, 20))
        objects.teach(self.lib, "blue", "B", b, mb)
        reloaded = objects.load_library(self.lib["path"], mean_colour_encoder())
        query, qm, _ = object_image(center=(80, 100), angle=30)
        result = objects.identify(reloaded, query, qm)
        self.assertEqual(result["name"], "red")
        self.assertEqual(result["bin"], "A")

    def test_unknown_rejected(self):
        a, m, _ = object_image()
        objects.teach(self.lib, "red", "A", a, m)
        b, mb, _ = object_image((20, 220, 20))
        self.assertIsNone(objects.identify(self.lib, b, mb)["name"])

    def test_identical_objects_are_ambiguous(self):
        a, m, _ = object_image()
        for name in ("one", "two"):
            objects.teach(self.lib, name, "A", a, m)
        self.assertIsNone(objects.identify(self.lib, a, m)["name"])

    def test_multiple_references_same_identity_not_ambiguous(self):
        a, m, _ = object_image()
        for _ in range(2):
            objects.teach(self.lib, "one", "A", a, m)
        self.assertEqual(objects.identify(self.lib, a, m)["name"], "one")

    def test_empty_background_and_two_components(self):
        a, _, bg = object_image(center=(45, 90))
        b, m, _ = object_image((220, 20, 20), center=(135, 90))
        a[m] = b[m]
        self.assertEqual(len(objects.foreground(bg, bg)), 0)
        self.assertEqual(len(objects.foreground(a, bg)), 2)

    def test_invalid_mask_and_encoder_mismatch(self):
        a, m, _ = object_image()
        with self.assertRaises(ValueError):
            objects.teach(self.lib, "x", "A", a, np.zeros((5, 5), bool))
        objects.teach(self.lib, "x", "A", a, m)
        data = json.loads(self.lib["path"].read_text())
        data["encoder"] = "other"
        self.lib["path"].write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            objects.load_library(self.lib["path"], mean_colour_encoder())

    def test_localization_transform_and_insufficient_depth(self):
        _, mask, _ = object_image()
        yy, xx = np.mgrid[:180, :180]
        pts = np.stack([(xx - 90) * .001, (yy - 90) * .001, np.full_like(xx, .3, dtype=float)], axis=-1)
        T = np.eye(4)
        T[:3, 3] = [.1, .2, .3]
        result = objects.localize(mask, pts, lambda x: x, T)
        np.testing.assert_allclose(result["base_xyz_m"], [.1, .2, .6], atol=.001)
        pts[:] = np.nan
        with self.assertRaises(ValueError):
            objects.localize(mask, pts, lambda x: x)

    def test_bad_transform_rejected(self):
        T = np.eye(4)
        T[0, 0] = 2
        with self.assertRaises(ValueError):
            objects.validate_transform(T)

    def test_end_to_end_multiple_objects(self):
        """Vraie rectification + SGBM sur une paire de synthèse : table à 0,5 m, objets à 0,4 m."""
        h, w, f, base = 240, 320, 200., .05
        rng = np.random.default_rng(0)
        bg = cv2.cvtColor(rng.integers(70, 130, (h, w), dtype=np.uint8), cv2.COLOR_GRAY2BGR)
        left, right = bg.copy(), np.roll(bg, -20, axis=1)  # table : d = fB/Z = 20 px
        refs = []
        for name, box, colour, cx in (("red", "A", (20, 20, 220), 170), ("blue", "B", (220, 20, 20), 260)):
            _, mask, _ = object_image(colour, (cx, 120), shape=(h, w))
            tex = np.clip(np.array(colour, float) + rng.normal(0, 25, (h, w, 3)), 0, 255).astype(np.uint8)
            left[mask] = tex[mask]
            right[np.roll(mask, -25, axis=1)] = tex[mask]  # objet : d = 25 px -> Z = 0,4 m
            ref = bg.copy()
            ref[mask] = tex[mask]
            refs.append((name, box, ref, mask))
        for name, box, ref, mask in refs:
            objects.teach(self.lib, name, box, ref, mask)
        depth = stereo.make_depth(objects.pinhole_pair(w, h, f, base), .1, .6)
        rows, overlay = objects.analyse_objects(depth, self.lib, left, right, bg, np.eye(4))
        self.assertEqual({r["name"] for r in rows}, {"red", "blue"})
        self.assertTrue(all(r["localization"] for r in rows), rows)
        for r in rows:
            self.assertAlmostEqual(r["localization"]["camera_xyz_m"][2], .4, delta=.01)
        self.assertFalse(np.array_equal(left, overlay))


# ======================================================================
# Mouvements : bras simulé (lib/robot.py) et cinématique de remplacement
# ======================================================================
FAKE_KIN = {"approach_axis": "Z", "approach_sign": -1.0}  # pince verticale : -Z du TCP vers le bas


def fake_bot(q0=(0, 0, 0, 0, 0), z_min=.01):
    rcfg = {"motion": {"settle_correction": {"iterations": 3, "wait_s": 0}}, "workspace": {"z_min": z_min},
            "gripper": {"wait_s": 0}}
    bot = robot.connect(rcfg, fake=True, with_kin=False)
    bot["kin"], bot["sleep"] = FAKE_KIN, (lambda s: None)
    robot._fake_write(bot, dict(zip(kin.ARM_JOINTS, map(float, q0))))
    return bot


def no_command(bot) -> bool:
    return bot["q_cmd"] is None and "grip_cmd" not in bot


def step_kinematics(z_fn):
    """FK : TCP à (0, 0, z_fn(q)), pince verticale ; bornes +-100°."""
    def fk(_, q):
        return make_T(None, [0, 0, z_fn(np.asarray(q, float))])
    return mock.patch.multiple(kin, fk=fk, bounds_deg=lambda _: (np.full(5, -100.), np.full(5, 100.)))


def cartesian_kinematics():
    """q = (100 x, 100 y, 100 z, lacet, roulis) : FK et IK exactes, bornes +-500°."""
    def fk(_, q):
        q = np.asarray(q, float)
        return make_T(rot_z(q[3]), q[:3] / 100)

    def ik(_, T, q_init=None):
        yaw = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
        return np.array([*(T[:3, 3] * 100), yaw, 0 if q_init is None else q_init[4]])
    return mock.patch.multiple(kin, fk=fk, ik=ik, bounds_deg=lambda _: (np.full(5, -500.), np.full(5, 500.)))


class MotionTests(unittest.TestCase):
    def test_path_checks_intermediate_collision_without_motion(self):
        bot = fake_bot(z_min=.05)
        with step_kinematics(lambda q: .1 if abs(q[0] - 5) > 1 else 0):  # sous la table vers q0 = 5°
            with self.assertRaises(robot.SafetyError):
                sort.validate_path(bot, [np.zeros(5), np.array([10, 0, 0, 0, 0])])
        self.assertTrue(no_command(bot))

    def test_nonfinite_and_limits(self):
        bot = fake_bot()
        with step_kinematics(lambda q: .1):
            for q in ([np.nan] * 5, [200] * 5):
                with self.assertRaises(ValueError):
                    sort.validate_path(bot, [q])

    def test_fake_pick_without_settle_correction(self):
        bot = fake_bot()
        q0, qp, qg, qb = [0.] * 5, [1.] * 5, [2.] * 5, [-2.] * 5
        plan = {"q_observation": q0, "q_pre": qp, "descent": [qg], "drop": [qb], "open_value": 30,
                "path": [q0, qp, qg, qp, q0, qb, q0]}
        with step_kinematics(lambda q: .1), mock.patch.object(robot, "settle_correct") as corr:
            sort.execute_pick(bot, plan)
        np.testing.assert_allclose(robot.read_q(bot), q0)
        corr.assert_not_called()  # la correction statique enverrait des consignes non vérifiées
        self.assertEqual(bot["corr_iters"], 3)
        self.assertEqual(robot.read_gripper(bot), bot["grip_open"])

    def test_stale_pose_rejected_without_commands(self):
        bot = fake_bot()
        with self.assertRaises(ValueError):
            sort.execute_pick(bot, {"q_observation": [10.] * 5})
        self.assertTrue(no_command(bot))

    def test_plan_and_execute_full_fake_kinematics(self):
        q0 = [0, 0, 10, 0, 100]
        bot = fake_bot(q0)
        lib = {"data": {"objects": {"red": {"grasp_height_mm": 10, "bin": "A", "open_value": 30}},
                        "bins": {"A": [10, 0, 15, 0, 100]}}}
        result = {"name": "red", "localization": {"base_xyz_m": [.05, 0, .055], "axis_base": [1, 0, 0]}}
        with cartesian_kinematics():
            plan = sort.plan_pick(bot, result, lib, q0, .04, [lib["data"]["bins"]["A"]])
            self.assertEqual(len(plan["descent"]), 15)
            np.testing.assert_allclose(plan["grasp_xyz_m"], [.05, 0, .05])
            sort.execute_pick(bot, plan)
            np.testing.assert_allclose(robot.read_q(bot), q0)
            with self.assertRaises(ValueError):  # table bien plus haute que l'objet
                sort.plan_pick(bot, result, lib, q0, .3, [lib["data"]["bins"]["A"]])

    def test_drop_from_taught_pose_or_configured_marker(self):
        """Bac : pose apprise d'abord ; sinon marqueur bins.boxes.<bac> vu -> dépose de 6_pick.py."""
        bot = fake_bot()
        lib = {"data": {"objects": {}, "bins": {"A": [1, 2, 3, 4, 5]}}}
        cfg = {"robot": {"table_z": .041, "wrist_roll": {"ref": 100}},
               "bins": {"boxes": {"B": {"id": 3, "offset_mm": [0, 0, 0]}}, "approach": .05}}
        cal = {"T_gripper_camL": np.eye(4)}
        args = (bot, cfg, None, None, np.zeros(5), cal, np.zeros(3))
        self.assertEqual(sort.drop_sequence(lib, "A", *args), [[1, 2, 3, 4, 5]])
        with self.assertRaises(ValueError):  # ni pose apprise, ni marqueur configuré
            sort.drop_sequence(lib, "C", *args)
        with mock.patch("lib.markers.find_bin", return_value=None), self.assertRaises(ValueError):
            sort.drop_sequence(lib, "B", *args)  # marqueur non vu
        found = {"drop": np.array([.1, 0, .08])}
        pick6 = importlib.import_module("6_pick")
        with mock.patch("lib.markers.find_bin", return_value=found), \
                mock.patch.object(pick6, "drop_poses", return_value=("pre", "drop")) as drop_poses:
            self.assertEqual(sort.drop_sequence(lib, "B", *args), ["pre", "drop"])
        self.assertAlmostEqual(drop_poses.call_args.args[4], .1)  # plancher : marqueur + drop_margin_min


if __name__ == "__main__":
    unittest.main(verbosity=2)
