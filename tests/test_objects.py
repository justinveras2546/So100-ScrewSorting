"""Objets appris par photos (lib/objects.py) : reconnaissance et position, sans matériel, torch
ni modèle DINOv2.

La logique de reconnaissance (bibliothèque, seuils, ambiguïté) est testée avec un petit encodeur
de remplacement (couleur moyenne) ; le vrai DINOv2 est contrôlé sur photos par
tools/phone_recognition.py. Les mouvements de la prise sont testés dans tests/test_pick.py.

  python -m pytest tests/test_objects.py      ou      python tests/test_objects.py
"""

import inspect
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lancé seul : rend lib/ importable

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lib import objects, stereo  # noqa: E402


def mean_colour_encoder() -> dict:
    """Même interface que l'encodeur DINOv2 : couleur moyenne normalisée de l'objet."""
    def describe(frame, mask):
        cut, cm = objects.crop(frame, mask)  # mêmes recadrage et contrôle du masque que DINOv2
        vec = cut[cm.astype(bool)].mean(axis=0)
        return {"embedding": (vec / np.linalg.norm(vec)).tolist()}
    return {"identity": "test:mean-colour", "describe": describe}


def raises(exc, fn, *args) -> bool:
    """fn(*args) lève-t-elle exc ? (pytest.raises sans pytest, pour lancer le fichier seul)"""
    try:
        fn(*args)
    except exc:
        return True
    return False


def new_library(tmp_path) -> dict:
    return objects.load_library(Path(tmp_path) / "library.json", mean_colour_encoder())


def object_image(colour=(20, 20, 220), center=(90, 90), angle=0, shape=(180, 180)):
    """(image, masque, fond) : rectangle 60 x 30 px de couleur unie sur un fond gris."""
    bg = np.full((*shape, 3), 100, np.uint8)
    im = bg.copy()
    mask = np.zeros(shape, np.uint8)
    box = cv2.boxPoints((center, (60, 30), angle)).astype(np.int32)
    cv2.fillPoly(mask, [box], 1)
    im[mask.astype(bool)] = colour
    return im, mask.astype(bool), bg


def test_reference_roundtrip_and_rotated_match(tmp_path):
    lib = new_library(tmp_path)
    a, mask, _ = object_image()
    objects.teach(lib, "red", "A", a, mask)
    b, mb, _ = object_image((220, 20, 20))
    objects.teach(lib, "blue", "B", b, mb)
    reloaded = objects.load_library(lib["path"], mean_colour_encoder())
    query, qm, _ = object_image(center=(80, 100), angle=30)
    result = objects.identify(reloaded, query, qm)
    assert result["name"] == "red"
    assert result["bin"] == "A"


def test_unknown_rejected(tmp_path):
    lib = new_library(tmp_path)
    a, m, _ = object_image()
    objects.teach(lib, "red", "A", a, m)
    b, mb, _ = object_image((20, 220, 20))
    assert objects.identify(lib, b, mb)["name"] is None


def test_identical_objects_are_ambiguous(tmp_path):
    lib = new_library(tmp_path)
    a, m, _ = object_image()
    for name in ("one", "two"):
        objects.teach(lib, name, "A", a, m)
    assert objects.identify(lib, a, m)["name"] is None


def test_multiple_references_same_identity_not_ambiguous(tmp_path):
    lib = new_library(tmp_path)
    a, m, _ = object_image()
    for _ in range(2):
        objects.teach(lib, "one", "A", a, m)
    assert objects.identify(lib, a, m)["name"] == "one"


def test_empty_background_and_two_components():
    a, _, bg = object_image(center=(45, 90))
    b, m, _ = object_image((220, 20, 20), center=(135, 90))
    a[m] = b[m]
    assert len(objects.foreground(bg, bg)) == 0
    assert len(objects.foreground(a, bg)) == 2


def test_invalid_mask_and_encoder_mismatch(tmp_path):
    lib = new_library(tmp_path)
    a, m, _ = object_image()
    assert raises(ValueError, objects.teach, lib, "x", "A", a, np.zeros((5, 5), bool))
    objects.teach(lib, "x", "A", a, m)
    data = json.loads(lib["path"].read_text())
    data["encoder"] = "other"
    lib["path"].write_text(json.dumps(data))
    assert raises(ValueError, objects.load_library, lib["path"], mean_colour_encoder())


def test_localization_transform_and_insufficient_depth():
    _, mask, _ = object_image()
    yy, xx = np.mgrid[:180, :180]
    pts = np.stack([(xx - 90) * .001, (yy - 90) * .001, np.full_like(xx, .3, dtype=float)], axis=-1)
    T = np.eye(4)
    T[:3, 3] = [.1, .2, .3]
    result = objects.localize(mask, pts, lambda x: x, T)
    np.testing.assert_allclose(result["base_xyz_m"], [.1, .2, .6], atol=.001)
    pts[:] = np.nan
    assert raises(ValueError, objects.localize, mask, pts, lambda x: x)


def test_bad_transform_rejected():
    T = np.eye(4)
    T[0, 0] = 2
    assert raises(ValueError, objects.validate_transform, T)


def test_grasp_target_checks_height_and_table():
    lib = {"data": {"objects": {"red": {"grasp_height_mm": 10, "bin": "A", "open_value": 30},
                                "blue": {"grasp_height_mm": None, "bin": "B", "open_value": 30}}}}
    result = {"name": "red", "localization": {"base_xyz_m": [.05, 0, .055], "axis_base": [1, 0, 0]}}
    xyz, axis, z = objects.grasp_target(lib, result, .04, .01)
    np.testing.assert_allclose(xyz, [.05, 0, .055])
    np.testing.assert_allclose(axis, [1, 0, 0])
    assert abs(z - .05) < 1e-12
    for bad, table_z in (({**result, "name": None}, .04),            # non reconnu
                         ({**result, "name": "blue"}, .04),          # pas de hauteur apprise
                         (result, .3)):                              # table bien plus haute que l'objet
        assert raises(ValueError, objects.grasp_target, lib, bad, table_z, .01), (bad, table_z)


def test_end_to_end_multiple_objects(tmp_path):
    """Vraie rectification + SGBM sur une paire de synthèse : table à 0,5 m, objets à 0,4 m."""
    lib = new_library(tmp_path)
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
        objects.teach(lib, name, box, ref, mask)
    depth = stereo.make_depth(objects.pinhole_pair(w, h, f, base), .1, .6)
    rows, overlay = objects.analyse_objects(depth, lib, left, right, bg, np.eye(4))
    assert {r["name"] for r in rows} == {"red", "blue"}
    assert all(r["localization"] for r in rows), rows
    for r in rows:
        assert abs(r["localization"]["camera_xyz_m"][2] - .4) < .01
    assert not np.array_equal(left, overlay)


if __name__ == "__main__":  # sans pytest
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            with tempfile.TemporaryDirectory() as tmp:
                test(*([Path(tmp)] if "tmp_path" in inspect.signature(test).parameters else []))
            print(f"ok  {name}")
