"""Contrôle des bacs de dépose : marqueurs ArUco vus, leur pose et le point de dépose.

Affiche en continu l'image gauche avec les marqueurs (axes x rouge, y vert), le point de
dépose de chaque bac projeté (croix magenta, hauteur de dépose en jaune), son emprise (rectangle
vert : les vis dedans ne sont jamais prises) et ses coordonnées dans le repère base. Sert à régler
bins.boxes.<id>.offset_mm : la croix doit tomber au centre de l'ouverture du bac.

  python tools/check_bin.py                       bras réel tenu sur place, caméras réelles
  python tools/check_bin.py --free                couple coupé : on promène la caméra à la main au-dessus
                                                  des bacs ; [espace] donne leur view_xy pour la config
  python tools/check_bin.py --fake --q 19 -40 -6 100 102 --images DOSSIER   simulation
  [q] quitte, [espace] affiche les coordonnées dans le terminal
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lance depuis tools/ : rend lib/ importable

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lib import calib, cam, files, kin, markers, robot, ui  # noqa: E402
from lib.geom import make_T  # noqa: E402


def bins_overlay(img_l, img_r, q, cal, k_, X, offset, bcfg, table_z, pan_xy):
    """Paire annotée (gauche | droite) et liste des bacs trouvés (dicts de markers.find_bin)."""
    dico, size = bcfg.get("dictionary", "DICT_4X4_50"), 0.04  # size : longueur des axes dessinés
    found_l, found_r = markers.detect(img_l, dico), markers.detect(img_r, dico)
    poses = {}  # axes dessinés à gauche : pose stéréo si le marqueur est vu des deux côtés
    for i, c in found_l.items():
        size_i = markers.marker_size(bcfg, i)
        if size_i is None:  # marqueur d'aucun bac
            continue
        T, err = (markers.pose_stereo(c, found_r[i], size_i, cal) if i in found_r else
                  markers.pose(c, size_i, cal["K1"], cal["D1"], cal["model"]))
        if np.isfinite(err):
            poses[i] = T
    vis_l = markers.draw(img_l, found_l, poses, cal, size)
    vis_r = markers.draw(img_r, found_r)
    T_cb = np.linalg.inv(kin.fk(k_, q) @ X)  # base -> caméra gauche
    T_rl = make_T(cal["R"], cal["T"])  # caméra gauche -> caméra droite
    bins = []
    for kind in bcfg.get("boxes", {}):
        b = markers.find_bin(img_l, q, cal, k_, X, offset, bcfg, kind, verbose=False, img_r=img_r)
        if b is None:
            continue
        b["r_pan"] = float(np.linalg.norm(b["drop"][:2] - pan_xy))  # distance à l'axe de la base
        bins.append(b)
        z = b["drop_z"] if b["drop_height"] is None else table_z + b["drop_height"]
        # emprise du bac (vis jamais prises dedans), au niveau du dessus du bac : vert
        zone = [np.r_[c, b["marker"][2]] for c in markers.zone_corners(b, bcfg)]
        for vis, T, K, D in ((vis_l, np.eye(4), cal["K1"], cal["D1"]), (vis_r, T_rl, cal["K2"], cal["D2"])):
            pc = np.array([T[:3, :3] @ (T_cb[:3, :3] @ (p - offset) + T_cb[:3, 3]) + T[:3, 3] for p in zone])
            if np.all(pc[:, 2] > 0.02):
                uv = calib.project_points(pc, np.zeros(3), np.zeros(3), K, D, cal["model"])
                if np.all(np.isfinite(uv)):
                    cv2.polylines(vis, [np.clip(uv, -1e4, 1e4).astype(np.int32)], True, (0, 220, 0), 4)
        for p, colour in ((b["drop"], (255, 0, 255)), ([*b["drop"][:2], z], (0, 255, 255))):
            pc = T_cb[:3, :3] @ (np.asarray(p) - offset) + T_cb[:3, 3]
            for vis, T, K, D in ((vis_l, np.eye(4), cal["K1"], cal["D1"]), (vis_r, T_rl, cal["K2"], cal["D2"])):
                pp = T[:3, :3] @ pc + T[:3, 3]
                u, v = calib.project_points(pp.reshape(1, 3), np.zeros(3), np.zeros(3), K, D,
                                            cal["model"])[0].astype(int)
                cv2.drawMarker(vis, (u, v), colour, cv2.MARKER_CROSS, 50, 4)
        cv2.putText(vis_l, f"bac {kind} ({ {'stéréo': 'stereo', 'gauche seule': 'gauche', 'droite seule': 'droite'}[b['method']]}) : "
                    f"depose a {b['r_pan'] * 100:.1f} cm de l'axe", (30, 60 * len(bins)), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                    (255, 0, 255), 3)
    return np.hstack([vis_l, vis_r]), bins


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fake", action="store_true", help="bras simulé")
    ap.add_argument("--q", type=float, nargs=5, default=None, help="angles du bras simulé (deg)")
    ap.add_argument("--images", default=None, help="dossier de paires (left/, right/) à la place des caméras")
    ap.add_argument("--free", action="store_true",
                    help="couple coupé, bras déplacé à la main (repère les bacs hors de la vue d'observation)")
    ap.add_argument("--once", action="store_true", help="une seule image, enregistrée dans outputs/check_bin.png")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    cfg = files.load_config(args.config)
    cal, bcfg = calib.load(cfg), cfg["bins"]
    if cal["T_gripper_camL"] is None:
        raise SystemExit("Pas de calibration main-oeil : lancer 4_hand_eye.py solve --save")
    X = cal["T_gripper_camL"]
    offset = np.asarray(cfg["robot"].get("vision_offset_mm", (0, 0, 0)), float) / 1000
    table_z = float(cfg["robot"].get("table_z", 0.046))
    pan_xy = np.asarray(cfg["robot"]["workspace"]["r_center"], float)[:2]
    with robot.session(cfg["robot"], args.fake) as bot, cam.source(cfg["camera"], args.images) as grab:
        if args.free and not args.fake:
            input("TENEZ LE BRAS : le couple va être coupé. Entrée...")
            robot.release(bot)
        else:
            robot.hold(bot)
        if args.q is not None:
            if args.fake:
                robot.write_q(bot, args.q)
            elif ui.confirm(f"Aller à {np.round(args.q, 1)} ?"):
                robot.move_q(bot, args.q, check=False)
        try:
            while True:
                img_l, img_r = grab()
                q = robot.read_q(bot)
                vis, bins = bins_overlay(img_l, img_r, q, cal, bot["kin"], X, offset, bcfg, table_z, pan_xy)
                if args.once:
                    out = files.resolve("outputs/check_bin.png")
                    cv2.imwrite(str(out), vis)
                    for b in bins:
                        print(f"{b['kind']} (marqueur {b['id']}) : centre {np.round(b['marker'] * 1000, 1)} mm, "
                              f"dépose {np.round(b['drop'] * 1000, 1)} mm ({b['method']}), à {b['r_pan'] * 100:.1f} cm de l'axe, "
                              f"dessus du bac à {(b['drop'][2] - table_z) * 1000:.0f} mm de la table, lacet {b['yaw']:.1f}°, reproj {b['reproj_px']:.2f} px")
                    print(f"{len(bins)} bac(s) trouvé(s) -> {out}")
                    return
                cv2.imshow("bacs (gauche | droite)", cv2.resize(vis, (vis.shape[1] // 3, vis.shape[0] // 3)))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    for b in bins:
                        print(f"{b['kind']} : dépose {np.round(b['drop'] * 1000, 1)} mm (base, {b['method']}), "
                              f"à {b['r_pan'] * 100:.1f} cm de l'axe (atteignable jusqu'à ~22 cm), "
                              f"dessus du bac à {(b['drop'][2] - table_z) * 1000:.0f} mm de la table ; "
                              f"config bins.boxes.{b['kind']}.view_xy: {np.round(b['marker'][:2], 3).tolist()}")
        finally:
            cv2.destroyAllWindows()
            if not args.fake:
                input("TENEZ LE BRAS : le couple va être coupé. Entrée pour terminer...")


if __name__ == "__main__":
    main()
