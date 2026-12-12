"""Mesure de l'ouverture réelle de la pince : écart entre les bouts des mors pour quelques consignes.

La pince prend chaque consigne ; on mesure l'écart entre les bouts des mors au pied à coulisse
et on le tape. À la fin, la ligne à recopier dans config.yaml (robot.gripper.gap_mm), utilisée
par 6_pick.py pour adapter l'ouverture aux vis voisines.

  python tools/gripper_gap.py
  python tools/gripper_gap.py --values 0 5 10 20 30 40
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lance depuis tools/ : rend lib/ importable

from lib import files, robot  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--values", type=float, nargs="+", default=[0, 10, 20, 30, 40, 60], help="consignes 0..100")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = files.load_config(args.config)
    table = {}
    with robot.session(cfg["robot"], False) as bot:
        robot.hold(bot)  # le bras garde sa position
        try:
            for v in args.values:
                robot.gripper(bot, v)
                lu = robot.read_gripper(bot)
                txt = input(f"Consigne {v:.0f} (lue {lu:.1f}) : écart entre les bouts des mors en mm "
                            f"(Entrée = passer) : ").strip().replace(",", ".")
                if txt:
                    table[v] = float(txt)
        finally:
            robot.gripper(bot, bot["grip_closed"])
    if table:
        print("\nÀ recopier dans config.yaml, section robot.gripper :")
        print("    gap_mm: {" + ", ".join(f"{k:g}: {mm:g}" for k, mm in sorted(table.items())) + "}")
    input("TENEZ LE BRAS : le couple va être coupé. Entrée pour terminer...")


if __name__ == "__main__":
    main()
