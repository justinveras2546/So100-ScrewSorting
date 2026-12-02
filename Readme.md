# Tri de vis SO-101 par vision stéréo

Bras SO-101 (LeRobot) avec une paire stéréo eye-in-hand : repérer une vis sur la table, la
mesurer en millimètres et la saisir.

## Organisation

```
config.yaml            toute la configuration (caméras, mire, vision, bacs, objets, main-oeil, robot)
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
  pick.py              saisie verticale, dépose dans un bac, vérification des trajets (6 et 7)
  objects.py           objets appris par photos : DINOv2, scène vide, position stéréo
  geom.py, files.py, ui.py
0_make_board.py ... 6_pick.py   un script par étape, dans l'ordre d'utilisation
7_sort_objects.py      objets quelconques appris par photos (voir plus bas)
tools/                 check_fk.py, report_figures.py, phone_recognition.py, demo_object_sorting.py
data/phone_objects/    photos de téléphone (gourde, manette, pièce) pour régler la reconnaissance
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
| `7_sort_objects.py teach / bin / scan / live` | objets appris par photos, une prise supervisée |

Chaque script a `--help`. `--fake` simule le bras, `--images DOSSIER` remplace les caméras
par des paires enregistrées (`DOSSIER/left`, `DOSSIER/right`).

## Objets appris par photos (teach and sort)

`7_sort_objects.py` range des objets quelconques (pas seulement des vis) : on photographie
chaque objet, on lui donne un nom et un bac ; ensuite les objets vus par la stéréo sont
reconnus par comparaison avec ces photos (DINOv2 pré-entraîné, aucun entraînement) et situés
dans le repère base. Les objets sont séparés de la table par différence avec une photo de la
scène vide prise de la même pose. Détails, choix et limites : `docs/OBJECT_SORTING_REPORT.md`.

```
pip install -e ".[recognition]"
python tools/download_object_encoder.py      # une fois : DINOv2 en cache local
python tests/test_objects.py                 # reconnaissance et position, sans modèle ni matériel
python tests/test_pick.py                    # prise et dépose, bras simulé
python tools/phone_recognition.py            # DINOv2 sur data/phone_objects + contrôle de la règle
python tools/demo_object_sorting.py          # chaîne stéréo complète sur une paire de synthèse
```

Réglages dans la section `objects` de `config.yaml`. Un objet n'est nommé que si son score
atteint 0,45 et dépasse le deuxième objet de 0,35 (`objects.threshold` / `objects.margin`,
`--threshold` / `--margin`). `scan` et `live` sans `--execute` ne bougent jamais le bras.
`live --execute --target NOM` fait une seule prise : confirmations CONNECT et PICK, trajet entier
vérifié avant le premier mouvement, scène reprise avant d'exécuter. Bac : pose apprise avec `bin`,
sinon le marqueur ArUco du bac de même nom dans `bins.boxes` et la même dépose que `6_pick.py`
(`lib/pick.py`).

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
pip install -e ".[robot,yolo,dev]"      # + recognition pour 7_sort_objects.py
```
