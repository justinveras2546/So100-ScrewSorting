"""Affiche en boucle les angles courants et la FK (TCP dans le repère base).

Sert à relever des poses et à mesurer robot.kinematics.offsets_deg / signs de la config.

  python tools/check_fk.py            bras libre (couple coupé)
  python tools/check_fk.py --torque   bras tenu
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lance depuis tools/ : rend lib/ importable

import numpy as np  # noqa: E402

from lib import files, kin, robot  # noqa: E402
from lib.geom import yaw_deg  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="bras simulé")
    ap.add_argument("--hz", type=float, default=5.0)
    ap.add_argument("--torque", action="store_true", help="garder le couple (sinon bras libre)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    with robot.session(files.load_config(args.config)["robot"], args.fake) as bot:
        robot.set_torque(bot, args.torque)
        try:
            while True:
                q = robot.read_q(bot)
                T = kin.fk(bot["kin"], q)
                arm = ", ".join(f"{v:7.2f}" for v in q)
                print(f"q=[{arm}] grip={robot.read_gripper(bot)}  xyz={np.round(T[:3, 3], 4)} yaw={yaw_deg(T):6.1f}°  "
                      f"z_axis={np.round(T[:3, 2], 2)}", flush=True)
                time.sleep(1.0 / args.hz)
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
