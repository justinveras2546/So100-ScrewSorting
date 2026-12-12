"""Ouverture des mors adaptée aux vis voisines (6_pick.jaw_gap) sur des scènes synthétiques."""

import importlib
import types

import numpy as np

pick = importlib.import_module("6_pick")

ARGS = types.SimpleNamespace(grasp_side=0.003, jaw_width=0.016, jaw_thick=0.006, jaw_clear=0.002,
                             gap_default=0.050)
# vis M6 de 44 mm couchée selon x (base), centrée à l'origine, saisie au centre
TARGET = {"grasp": np.zeros(3), "center": np.zeros(3), "axis": np.array([1.0, 0.0, 0.0]),
          "length_mm": 44.0, "shank_mm": 6.0, "head_mm": 9.5}


def line(y, x0=-0.02, x1=0.02, n=40):
    """Contour approché d'une vis parallèle, à la distance y de la vis visée."""
    return np.column_stack([np.linspace(x0, x1, n), np.full(n, y)])


def test_no_neighbour_gives_default():
    assert pick.jaw_gap(TARGET, 90.0, np.zeros((0, 2)), ARGS) == ARGS.gap_default


def test_neighbour_limits_opening():
    # lacet 90 : x du TCP = +y base ; mors fixe à y = -3 mm (côté -y), mors mobile s'ouvre vers +y
    gap = pick.jaw_gap(TARGET, 90.0, line(0.020), ARGS)
    # bord de la voisine à 20 mm de l'axe, soit 23 mm du TCP ; - épaisseur 6 - jeu 2 = 15 mm
    assert abs(gap - 0.015) < 1e-6
    # de l'autre côté (lacet 270), la voisine est derrière le mors fixe, au-delà de son épaisseur : ouverture pleine
    assert pick.jaw_gap(TARGET, 270.0, line(0.020), ARGS) == ARGS.gap_default


def test_neighbour_under_fixed_jaw_blocks():
    # voisine collée côté -y : le mors fixe (y de -3 à -9 mm, + jeu) tomberait dessus
    assert pick.jaw_gap(TARGET, 90.0, line(-0.007), ARGS) is None


def test_neighbour_outside_jaw_band_ignored():
    # voisine proche mais loin le long de la vis (au-delà de la largeur des mors) : pas d'effet
    far = line(0.010, x0=0.03, x1=0.06)
    assert pick.jaw_gap(TARGET, 90.0, far, ARGS) == ARGS.gap_default


def test_target_itself_ignored():
    own = np.vstack([line(0.003), line(-0.003)])  # contour de la vis visée
    assert pick.jaw_gap(TARGET, 90.0, own, ARGS) == ARGS.gap_default
