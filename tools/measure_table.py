"""Tableau de précision des mesures, vue large et vue rapprochée, à partir du journal de 6_pick.py.

Protocole : poser une vis de dimensions connues, lancer
  python 6_pick.py --dry-run --drop-at-obs --close-view always
(mêmes vues que le pipeline final, arrêt à la pré-approche sans saisir), déplacer ou tourner la
vis, relancer ; puis :
  python tools/measure_table.py --since 20261212_190000 --truth 34.2 5.9 9.7

Lit data/picks/pick_log.jsonl (essais avec une mesure « wide » à partir de --since) et affiche,
pour chaque vue, chaque essai, puis l'erreur moyenne et l'écart-type ; --latex ajoute les lignes
à coller dans le rapport. --tol écarte les autres vis de la table (longueur trop loin de la vraie).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lance depuis tools/ : rend lib/ importable

import numpy as np  # noqa: E402

from lib import files  # noqa: E402

VIEWS = (("wide", "vue large"), ("close", "vue rapprochée"))
DIMS = ("length_mm", "shank_mm", "head_mm")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--truth", type=float, nargs=3, required=True, metavar=("L", "TIGE", "TETE"),
                    help="dimensions vraies au pied à coulisse (mm)")
    ap.add_argument("--since", default="", help="horodatage du premier essai à prendre (ex. 20261212_190000)")
    ap.add_argument("--tol", type=float, default=5.0,
                    help="garde les mesures à moins de TOL mm de la longueur vraie (autres vis sur la table)")
    ap.add_argument("--log", default="data/picks/pick_log.jsonl")
    ap.add_argument("--latex", action="store_true", help="affiche aussi les lignes LaTeX")
    args = ap.parse_args()

    runs = [json.loads(line) for line in open(files.resolve(args.log), encoding="utf-8") if line.strip()]
    runs = [r for r in runs if r.get("t", "") >= args.since and "wide" in r]
    if not runs:
        raise SystemExit(f"Aucun essai mesuré depuis « {args.since} » dans {args.log}")
    truth = np.array(args.truth)

    for key, name in VIEWS:
        rows = [(r["t"], r[key]) for r in runs if key in r and abs(r[key]["length_mm"] - truth[0]) <= args.tol]
        if not rows:
            print(f"\n{name} : aucune mesure")
            continue
        vals = np.array([[m[d] for d in DIMS] for _, m in rows])
        depth = np.array([m.get("depth_mm", np.nan) for _, m in rows])
        err = vals - truth
        print(f"\n{name} : {len(rows)} essai(s)")
        print(f"  {'essai':16s} {'Z (mm)':>7s} {'L':>7s} {'tige':>6s} {'tête':>6s} {'err L':>7s} {'err tige':>8s} {'err tête':>8s}")
        for (t, _), v, e, z in zip(rows, vals, err, depth):
            print(f"  {t:16s} {z:7.0f} {v[0]:7.2f} {v[1]:6.2f} {v[2]:6.2f} {e[0]:+7.2f} {e[1]:+8.2f} {e[2]:+8.2f}")
        mean, std, mae = err.mean(axis=0), err.std(axis=0), np.abs(err).mean(axis=0)
        print(f"  erreur moyenne (biais)  L {mean[0]:+.2f}  tige {mean[1]:+.2f}  tête {mean[2]:+.2f} mm")
        print(f"  écart-type              L {std[0]:.2f}  tige {std[1]:.2f}  tête {std[2]:.2f} mm")
        print(f"  erreur absolue moyenne  L {mae[0]:.2f}  tige {mae[1]:.2f}  tête {mae[2]:.2f} mm")
        if args.latex:
            print(f"  % LaTeX : vue, n, Z moyen, L, tige, tête (moyenne +- écart-type), erreur absolue moyenne sur L")
            m, s = vals.mean(axis=0), vals.std(axis=0)
            print(f"  {name} & {len(rows)} & {np.nanmean(depth):.0f} & ${m[0]:.2f} \\pm {s[0]:.2f}$ & "
                  f"${m[1]:.2f} \\pm {s[1]:.2f}$ & ${m[2]:.2f} \\pm {s[2]:.2f}$ & {mae[0]:.2f} \\\\")


if __name__ == "__main__":
    main()
