# Tri de vis SO-101 par vision stéréo

Bras SO-101 (LeRobot) avec une paire stéréo eye-in-hand : repérer une vis sur la table, la
mesurer en millimètres et la saisir.

## Organisation

```
config.yaml            toute la configuration (caméras, mire, vision, main-oeil, robot)
calib/                 fichiers produits par les étapes 2 à 4
lib/                   fonctions partagées, sans classes
  cam.py               caméras USB ou dossier de paires
  board.py             mires (damier, ChArUco)            -> BOARDS
  calib.py             intrinsèque, stéréo, main-oeil      -> MODELS, HAND_EYE
  stereo.py            disparité, nuage de points          -> MATCHERS
  segment.py           segmentation des vis                -> SEGMENTERS
  measure.py           plan de table, longueur, largeurs, point de saisie
  kin.py               FK / IK, caméra -> base, look_at
  robot.py             bras LeRobot ou simulé, mouvements, pince, garde-fous
  geom.py, files.py, ui.py
0_make_board.py ... 6_pick.py   un script par étape, dans l'ordre d'utilisation
tools/                 check_fk.py, report_figures.py
yolo/                  auto_label.py, train.py
tests/                 python -m pytest
```

## Étapes

| Script | Rôle |
|---|---|
| `0_make_board.py` | mire à imprimer (`--type charuco` ou `chessboard`) |
| `1_capture.py` | paires stéréo immobiles (`--robot` : caméras sur le bras) |
| `2_calib_intrinsics.py --cam left` | intrinsèques d'une caméra |
| `3_calib_stereo.py` | stéréo + rectification -> `calib/stereo.npz` |
| `4_hand_eye.py teach / collect / solve / touch` | main-oeil -> `calib/hand_eye.npz` |
| `5_measure.py --pairs DOSSIER` | longueur, tige, tête des vis |
| `6_pick.py` | démo complète : observation, vue large, vue rapprochée, saisie |

Chaque script a `--help`. `--fake` simule le bras, `--images DOSSIER` remplace les caméras
par des paires enregistrées (`DOSSIER/left`, `DOSSIER/right`).

## Ajouter une méthode

Chaque choix de méthode est un dictionnaire de fonctions de même signature, choisi par son
nom dans `config.yaml` :

| Choix | Clé de config | Dictionnaire |
|---|---|---|
| mire | `board.type` | `lib/board.py` `BOARDS` |
| modèle de caméra | `camera.model` | `lib/calib.py` `MODELS` |
| méthode main-oeil | `hand_eye.method` | `lib/calib.py` `HAND_EYE` |
| segmentation | `vision.segment` | `lib/segment.py` `SEGMENTERS` |
| appariement stéréo | `vision.matcher` | `lib/stereo.py` `MATCHERS` |

Écrire la fonction, l'ajouter au dictionnaire, changer la clé dans la config.

## Installation

```
python -m venv .venv && source .venv/bin/activate
pip install -e ".[robot,yolo,dev]"
```
