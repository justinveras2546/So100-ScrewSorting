# so100-sorting

Tri d'objets dans des bacs avec un bras **SO-100** (servos Feetech STS3215) et une
caméra **eye-in-hand**. Vision classique uniquement (OpenCV : SIFT/ORB, géométrie
épipolaire, RANSAC), cinématique **ikpy**, contrôle via **LeRobot**.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[robot,dev]"      # avec le bras (lerobot[feetech])
# pip install -e ".[dev]"          # sans matériel : tests et FakeDriver uniquement
pytest
```

> **Conflit OpenCV** : lerobot dépend de `opencv-python-headless`, ce projet de
> `opencv-contrib-python`. Les deux fournissent le module `cv2` ; si `cv2` devient
> incohérent après l'installation de l'extra `robot` :
> `pip uninstall -y opencv-python-headless opencv-contrib-python && pip install "opencv-contrib-python<4.14"`

Récupérer ensuite le URDF du SO-100 : voir [urdf/README.md](urdf/README.md).

## Architecture

```
src/sorting/
├── types.py        Detection(cls, T_base_obj, score), JointState
├── config.py       chargement YAML
├── geometry/       transforms (4x4), kinematics (ikpy)
├── vision/         camera, calibration, mapping, recognition   → geometry
├── robot/          driver (LeRobot / Fake), controller          → geometry
└── app/            pipeline, setup                              → vision + robot
```

Règles :

- Dépendances à sens unique : `app → robot`, `app → vision`, `vision → geometry`,
  `robot → geometry`. `vision` et `robot` ne s'importent jamais (vérifié par
  `tests/test_architecture.py`). L'interface entre eux est `Detection`, pose dans le repère base.
- `robot/driver.py` est le **seul** module qui importe `lerobot` (import paresseux).
- Matrices homogènes 4x4 numpy nommées `T_<dest>_<source>` (`p_dest = T_dest_src @ p_src`),
  distances en mètres, angles en degrés côté driver.

### Hypothèses LeRobot (vérifiées sur lerobot 0.6.1)

`SOFollower` + `SOFollowerRobotConfig` (type `so100_follower`), `use_degrees=True` par
défaut : les 5 joints du bras sont en **degrés, 0° au milieu de la plage calibrée** par
LeRobot, et la pince en **0..100**. Le passage aux angles URDF se fait par
`q_urdf = sign * (q_driver - offset)` (section `kinematics` de `config/robot.yaml`).

### Pipeline

1. `go_scan_pose(i)` pour chaque pose de scan ;
2. `ReferenceDB.detect` : SIFT + FLANN + ratio test de Lowe + `findHomography` → centre et lacet en pixels ;
3. `Localizer` : rayon caméra (`T_base_cam = FK(q) @ T_gripper_cam`) ∩ plan de table → `Detection` en repère base ;
4. fusion des détections redondantes entre poses ;
5. `pick` (pré-approche +5 cm, descente, fermeture, remontée) puis `place(classe)`.

Garde-fous du contrôleur : `z_min` et portée max vérifiés par FK à chaque pas
d'interpolation, vitesse articulaire bornée (`motion.max_speed_deg_s`), interpolation à ~30 Hz.

## Workflow de calibration

Tous les scripts acceptent `--fake` (FakeDriver) pour tester sans bras.

1. **Calibration LeRobot** du bras (`lerobot-calibrate --robot.type=so100_follower ...`),
   avec le même `id` que `config/robot.yaml`.
2. **Correspondance driver ↔ URDF** : `python scripts/teleop_check_fk.py` (bras libre).
   Placer le bras dans la pose zéro du URDF, relever les angles → `offsets_deg` ;
   bouger chaque joint et vérifier le sens → `signs`. Mesurer `tcp_offset`, vérifier `approach_axis`.
3. **Intrinsèques** : `python scripts/calibrate_intrinsics.py` (damier de `camera.yaml`, ~20 vues)
   → `config/calib/intrinsics.npz` (K, dist).
4. **Hand-eye** : damier fixe sur la table, `python scripts/calibrate_hand_eye.py`,
   ≥ 10 poses variées → `config/calib/hand_eye.npz` (`T_gripper_cam`, méthode PARK).
   Le script affiche la dispersion de la mire dans le repère base (doit être de quelques mm).
5. **Poses** : relever avec `teleop_check_fk.py` les `scan_poses`, les `bins` et `table_z`.
6. **Références** : `python scripts/build_references.py <classe> -n 5`, puis `--check`.
7. **Tri** : `python scripts/run_sorting.py --dry-run`, puis sans `--dry-run`.

## TODO (mesures physiques)

- `config/robot.yaml` : port, noms de joints URDF, offsets/signs, `tcp_offset`, `approach_axis`,
  poses de scan, poses des bacs, `table_z`, consignes de pince.
- `config/camera.yaml` : index caméra, taille des cases du damier.
- Estimation du plan de table par `fit_plane_ransac` sur des points triangulés entre deux
  poses de scan (`vision.mapping.triangulate_from_poses`) au lieu de `table_z`.
