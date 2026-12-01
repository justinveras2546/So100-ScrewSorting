# URDF du SO-100

Le fichier `so100.urdf` (et ses meshes) n'est pas versionné ici.

1. Cloner https://github.com/TheRobotStudio/SO-ARM100
2. Copier le dossier URDF du SO-100 (`Simulation/SO100/` : `so100.urdf` + `assets/`)
   dans ce dossier, pour obtenir `urdf/so100.urdf`.
3. Ouvrir le fichier et vérifier les noms de liens/joints, puis reporter dans
   `config.yaml` (section `robot.kinematics`) :
   - `base_link` : nom du lien racine,
   - `joints` : correspondance moteur LeRobot -> joint URDF,
   - `last_joint` : dernier joint du poignet (le joint de pince est ignoré).

Seule la chaîne cinématique est utilisée (ikpy), les meshes ne sont pas lus.
