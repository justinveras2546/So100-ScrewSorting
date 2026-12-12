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

## Démo sans robot ni caméras

Le pipeline complet (vision stéréo, mesure, choix de la vis, IK, saisie, dépose) tourne sur un
PC seul : `--fake` remplace le bras par un bras simulé (il va exactement à chaque consigne, la
vis est supposée saisie), `--images data/demo` remplace les caméras par une paire enregistrée,
et `--viz` ouvre le visualiseur Rerun (bras en 3D, caméra, masques, stéréo, cibles).

Windows (PowerShell), depuis le dossier du projet (celui qui contient `6_pick.py`) :
```
cd chemin\vers\So100-ScrewSorting
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[viz,dev]"
python tools/get_meshes.py          # pièces 3D du bras (16 Mo), sinon bras en squelette
python 6_pick.py --fake --images data/demo --seg classical --drop-at-obs --viz
```
Si PowerShell refuse `activate` (stratégie d'exécution), lancer `.venv\Scripts\python.exe` à la place
de `python` dans les lignes suivantes. Linux / macOS : `source .venv/bin/activate`.

- `--seg classical` : segmentation sans réseau, évite d'installer PyTorch ; pour YOLO (poids dans
  `outputs/YOLO/weights/best.pt`) : `pip install -e ".[yolo]"` puis `--seg yolo` ;
- `--drop-at-obs` : la paire de démo ne montre pas de marqueur ArUco de bac, la vis est donc
  lâchée à la pose d'observation ;
- `--viz demo.rrd` enregistre aussi l'essai (à rejouer avec `rerun demo.rrd`) ;
- si le visualiseur se ferme tout seul (pilote graphique), forcer un autre rendu :
  `$env:WGPU_BACKEND="gl"` (PowerShell) avant de relancer — sous Windows le script utilise
  DirectX 12 par défaut ;
- journal des essais simulés : `data/picks_sim/` (séparé de `data/picks/`).

Essais réels enregistrés sur le vrai bras (tri multi-bacs du 12/12), à rejouer sans rien brancher :
```
$env:WGPU_BACKEND="dx12"     # Windows uniquement
.venv\Scripts\rerun.exe runs/tri_final_20261212_1854.rrd
```

Le bras affiché est celui « tel que le programme le croit » : les angles commandés, sans
physique (pas de gravité ni de contact). Les tests unitaires se lancent avec `python -m pytest`.
