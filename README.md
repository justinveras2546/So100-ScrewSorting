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
> `opencv-contrib-python`. Les deux écrivent le module `cv2` ; installé en dernier, le
> headless désactive les fenêtres (`cv2.imshow` : « function is not implemented »), utilisées
> par les scripts de calibration et de carte. Après l'installation de l'extra `robot` :
> `pip install --force-reinstall --no-deps "opencv-contrib-python==4.13.0.92"`
>
> **ROS 2 / `PYTHONPATH`** : si le shell ajoute `/usr/lib/python3/dist-packages` au
> `PYTHONPATH`, ces paquets passent **avant** ceux du venv : numpy 1.26,
> OpenCV 4.6 d'apt… au lieu des versions du venv, et pip saute des dépendances qu'il croit
> déjà installées (ex. `pyserial`, requis par le bus Feetech). Installer et lancer le projet
> avec `env -u PYTHONPATH` (ou retirer cet ajout du `~/.bashrc`) :
> `env -u PYTHONPATH pip install -e ".[robot,dev]"`, `env -u PYTHONPATH python scripts/...`
>
> Avec ROS 2 sourcé, ses plugins pytest (`launch_testing`, `ament_*`) sont désactivés dans
> `pyproject.toml` : ils ne fonctionnent pas hors du Python système.
>
> Le message `ERROR: pip's dependency resolver...` qui cite `tables`, `dask` ou `colcon-core`
> concerne des paquets système, pas ce projet.

Récupérer ensuite le URDF du SO-100 : voir [urdf/README.md](urdf/README.md).

## Architecture

```
src/sorting/
├── types.py        Detection(cls, T_base_obj, score), JointState
├── config.py       chargement YAML
├── geometry/       transforms (4x4), kinematics (ikpy)
├── vision/         camera, calibration, mapping, recognition   → geometry
│   └── slam/       SLAM visuel ORB : map, slam, ba (bundle adjustment)
├── robot/          driver (LeRobot / Fake), controller          → geometry
└── app/            pipeline, explore, setup                     → vision + robot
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

### SLAM visuel : carte du bureau

Le bras a une base fixe : le SLAM ne sert pas à déplacer le robot dans la pièce, mais à
**cartographier le bureau** avec la caméra eye-in-hand et à **estimer visuellement la pose de
la caméra** (plus précise que FK + hand-eye seuls). Pipeline classique, sans deep learning :

1. **Exploration** (`app/explore.py`) : le bras parcourt une grille de points de vue en serpentin,
   sur une ou plusieurs hauteurs (`config/slam.yaml`, section `exploration`) ;
2. **Features** : ORB sur chaque image (points non distordus avec K, dist) ;
3. **Initialisation à deux vues** : candidats matrice essentielle **et** décomposition
   d'homographie (le bureau est quasi plan, E seule est ambiguë), on garde celui qui triangule
   le plus de points ; la FK ne donne que l'échelle ;
4. **Suivi** : appariement guidé (projection de la carte avec la pose a priori) + `solvePnPRansac`
   + raffinement LM ; repli sur la FK si la vue n'est pas localisée ;
5. **Keyframes** (déplacement > 3 cm ou 8°) : triangulation de nouveaux points avec la keyframe
   précédente, filtrés par profondeur, parallaxe et reprojection ;
6. **Bundle adjustment** (`slam/ba.py`) : Levenberg-Marquardt avec jacobiennes analytiques et
   complément de Schur, perte de Huber, a priori de pose FK pondérés (`prior_sigma_*`) ;
7. **Recalage sur la FK** (similitude) : rotation par positions + orientations, échelle par
   régression *inverse* (la pose réelle = FK + erreur ; la régression directe sous-estimerait
   l'échelle, et donc la hauteur de la table).

Sorties de `scripts/build_map.py` (dans `data/maps/`) : carte `.npz` (points, descripteurs,
keyframes), nuage coloré `.ply` (MeshLab / CloudCompare), vue de dessus `.png`.

Précision (bureau synthétique rendu, `tests/test_slam.py`, `tests/test_explore.py`) : avec une
erreur FK aléatoire de 3-4 mm / 0,5-1° par vue, plan de table à quelques mm près, pose caméra
visuelle ~2× plus précise que la FK. L'échelle métrique ne vient que de la FK : son incertitude
≈ bruit FK / étendue de l'exploration, d'où l'intérêt d'une grille large et de deux hauteurs.
Sans bras (`--handheld`), le SLAM est purement visuel, à une échelle arbitraire.

### Pipeline de tri

1. `go_scan_pose(i)` pour chaque pose de scan ;
2. `ReferenceDB.detect` : SIFT + FLANN + ratio test de Lowe + `findHomography` → centre et lacet en pixels ;
3. pose caméra : SLAM (localisation sur la carte, FK en a priori) si `data/maps/desk_map.npz`
   existe, sinon `T_base_cam = FK(q) @ T_gripper_cam` ;
4. `Localizer` : rayon caméra ∩ plan de table (RANSAC sur la carte, ou `table_z`) → `Detection` en repère base ;
5. fusion des détections redondantes entre poses ;
6. `pick` (pré-approche +5 cm, descente, fermeture, remontée) puis `place(classe)`.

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
6. **Carte du bureau** : `python scripts/build_map.py` (bureau dégagé ou non, bien texturé ;
   une nappe imprimée aide sur une table unie). Le script affiche l'écart médian FK/vision :
   au-delà d'1 cm, revoir `offsets_deg` et le hand-eye. Pour régler le SLAM sans le bras :
   `python scripts/build_map.py --handheld`.
7. **Références** : `python scripts/build_references.py <classe> -n 5`, puis `--check`.
8. **Tri** : `python scripts/run_sorting.py --dry-run`, puis sans `--dry-run`
   (`--no-map` pour ignorer la carte).

## TODO (mesures physiques)

- `config/robot.yaml` : port, noms de joints URDF, offsets/signs, `tcp_offset`, `approach_axis`,
  poses de scan, poses des bacs, `table_z`, consignes de pince.
- `config/camera.yaml` : index caméra, taille des cases du damier.
- `config/slam.yaml` : zone et hauteurs d'exploration atteignables, `prior_sigma_*` selon la
  précision réelle FK + hand-eye.
- SLAM : les objets posés entrent dans la carte ; refaire la carte quand la scène change
  beaucoup (ou filtrer les points au-dessus du plan de table). Pas de fermeture de boucle
  (inutile à l'échelle d'un bureau couvert par le bras).
