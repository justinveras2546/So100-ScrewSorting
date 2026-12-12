"""Étape 7 — tri continu : chaque vis va dans le bac de sa longueur, jusqu'à ce que la table soit vide.

Reprend le pipeline de 6_pick.py (vue large, vue rapprochée, saisie, dépose) en boucle, avec
plusieurs bacs. Les bacs sont décrits dans config.yaml (bins.boxes), un par marqueur ArUco :
la clé est l'id du marqueur, avec la taille du marqueur et la position de l'ouverture. Pour
changer d'installation : coller les marqueurs, les décrire dans la config, vérifier la croix de
dépose avec tools/check_bin.py, puis lancer ce script.

  --bins     ids ArUco des bacs utilisés                    ex. --bins 1 2 3
  --lengths  longueur (mm) des vis de chaque bac, même ordre ex. --lengths 40 15 20
  --tol      tolérance sur les longueurs (mm)               ex. --tol 3

Une vis dont la longueur ne tombe dans aucune classe reste sur la table. Le visualiseur Rerun
est ouvert par défaut (bras 3D, caméra, masques, ArUco) ; --viz tri.rrd enregistre aussi l'essai,
--no-viz revient aux fenêtres OpenCV.

Exemples :
  python 7_sort.py --bins 1 2 3 --lengths 40 15 20 --tol 3
  python 7_sort.py --bins 1 2 3 --lengths 40 15 20 --tol 3 --viz tri.rrd
  python 7_sort.py --bins 1 2 3 --lengths 40 15 20 --watch 10   attend de nouvelles vis (Ctrl+C)
  python 7_sort.py --bins 1 2 3 --lengths 40 15 20 --dry-run     vérifie saisie et dépose sans saisir

Toutes les options de 6_pick.py restent disponibles (--seg, --speed, --confirm, --fake...).
Journal : data/picks/pick_log.jsonl (bac visé dans « bin_id »).
"""

import importlib

pick = importlib.import_module("6_pick")  # nom de module commençant par un chiffre : import par importlib


def main() -> None:
    ap = pick.build_parser(__doc__)
    ap.add_argument("--no-viz", action="store_true", help="sans Rerun : fenêtres OpenCV de 6_pick.py")
    # tri : toutes les vis, Rerun ouvert, pas de limite pratique au nombre de prises
    ap.set_defaults(all=True, viz="live", max_picks=1000)
    args = ap.parse_args()
    if args.bins is None or args.lengths is None:
        ap.error("--bins et --lengths sont obligatoires, ex. --bins 1 2 3 --lengths 40 15 20")
    if args.no_viz:
        args.viz = None
    pick.run(args)


if __name__ == "__main__":
    main()
