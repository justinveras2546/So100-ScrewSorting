"""Étape 5 — segmentation + stéréo : profondeur, longueur et largeur des vis.

Chaîne (repère caméra gauche rectifiée) :
  1. rectification de la paire (calibration stéréo)               [lib : OpenCV remap]
  2. segmentation d'instances sur l'image gauche rectifiée         [YOLO-seg ou classique]
  3. disparité dense -> nuage de points (Q)                         [lib : OpenCV]
  4. plan de table par RANSAC                                       [from scratch]
  5. relevé du masque sur le plan, ACP -> longueur, largeurs        [from scratch]

Exemples :
  python 5_measure.py --pairs data/screws/essai1_lr
  python 5_measure.py --pairs data/screws/essai1_lr --seg classical
  python 5_measure.py --live

Sorties dans outputs/measure/ : image annotée, disparité, mesures (JSON).
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from lib import calib, cam, files, measure, segment, stereo


def annotate(img: np.ndarray, results: list[dict]) -> np.ndarray:
    vis = img.copy()
    for r in results:
        colour = (0, 200, 0) if r["ok"] else (0, 0, 255)
        cnts, _ = cv2.findContours(r["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnts, -1, colour, 2)
        if "axis_px" in r:
            a, b = (tuple(int(v) for v in p) for p in r["axis_px"])
            cv2.line(vis, a, b, (255, 0, 255), 2)
        x, y = (int(v) for v in r["centroid_px"])
        lines = [f"#{r['id']} {r.get('kind', r['label'])} {r['score']:.2f}"]
        if "length_mm" in r:
            lines += [f"L {r['length_mm']:.1f} mm  tige {r['shank_mm']:.1f}  tete {r['head_mm']:.1f}",
                      f"Z {r['depth_plane_mm']:.0f} mm (plan)" +
                      (f" / {r['depth_stereo_mm']:.0f} (stereo)" if r["depth_stereo_mm"] is not None else "")]
        else:
            lines.append(r.get("error", ""))
        for i, t in enumerate(lines):
            cv2.putText(vis, t, (x + 15, y - 10 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 5)
            cv2.putText(vis, t, (x + 15, y - 10 + 28 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    return vis


def process(name: str, img_l, img_r, depth: dict, seg, args) -> list[dict]:
    cal = depth["cal"]
    scene = measure.analyse_pair(depth, seg, img_l, img_r, args.gripper_box)
    disp = scene["disparity"]
    if scene["plane"] is not None:
        n, d = scene["plane"]
        print(f"\n[{name}] table : distance {d * 1000:.0f} mm, inclinaison {np.degrees(np.arccos(-n[2])):.1f}°, "
              f"{scene['plane_inliers'] * 100:.0f} % d'inliers à 2 mm")
    else:
        print(f"\n[{name}] table non estimée : plan local par pièce")
    results = []
    for k, part in enumerate(scene["parts"], start=1):
        m = part["measure"]
        r = {"id": k, "label": part["label"], "score": part["score"], "mask": part["mask"],
             "centroid_px": measure.centroid(part["mask"]).tolist(), "area_px": int(part["mask"].sum()),
             "ok": measure.is_ok(part)}
        if m is None:
            r["error"] = part["error"]
        else:
            r.update(kind=part["kind"], length_mm=m["length"] * 1000, shank_mm=m["shank"] * 1000,
                     head_mm=m["head"] * 1000, depth_plane_mm=m["depth_plane"] * 1000,
                     depth_stereo_mm=None if m["depth_stereo"] is None else m["depth_stereo"] * 1000,
                     center_camL_mm=(stereo.rect_to_cam(cal, m["center"]) * 1000).round(1).tolist(),
                     axis_camL=stereo.rect_to_cam(cal, m["axis"]).round(4).tolist(),
                     axis_px=[p.tolist() for p in m["axis_px"]],
                     plane_inliers=scene["plane_inliers"] if scene["plane_inliers"] is not None else m["plane_inliers"],
                     stereo_coverage=m["coverage"])
        results.append(r)

    out = files.resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{name}_mesures.png"), annotate(scene["rect_l"], results))
    cv2.imwrite(str(out / f"{name}_disparite.png"), stereo.disparity_image(disp))
    (out / f"{name}_mesures.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if k != "mask"} for r in results], indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"[{name}] {len(results)} instance(s), disparité valide sur {np.isfinite(disp).mean() * 100:.0f} % de l'image")
    for r in results:
        if "length_mm" in r:
            zs = "" if r["depth_stereo_mm"] is None else f", stéréo {r['depth_stereo_mm']:.0f} mm"
            print(f"  #{r['id']} {r['kind']:7s} ({r['score']:.2f}) : longueur {r['length_mm']:.1f} mm, "
                  f"tige {r['shank_mm']:.1f} mm, tête {r['head_mm']:.1f} mm | Z plan {r['depth_plane_mm']:.0f} mm{zs} "
                  f"| disparité sur la pièce {r['stereo_coverage'] * 100:.0f} %, inliers plan {r['plane_inliers'] * 100:.0f} %")
        else:
            print(f"  #{r['id']} {r['label']} : ignorée ({r['error']})")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pairs", help="dossier contenant left/ et right/")
    src.add_argument("--live", action="store_true", help="une paire prise avec les caméras")
    ap.add_argument("--seg", choices=list(segment.SEGMENTERS), default=None, help="défaut : vision.segment")
    ap.add_argument("--weights", default=None, help="défaut : vision.weights")
    ap.add_argument("--conf", type=float, default=None, help="défaut : vision.conf")
    ap.add_argument("--zmin", type=float, default=None, help="profondeur min attendue (m), défaut : vision.z_min")
    ap.add_argument("--zmax", type=float, default=None, help="défaut : vision.z_max")
    ap.add_argument("--gripper-box", type=float, nargs=4, default=None,
                    help="zone de la pince dans l'image gauche rectifiée (fractions x0 y0 x1 y1), ignorée")
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="outputs/measure")
    args = ap.parse_args()

    cfg = files.load_config(args.config)
    vis = dict(cfg["vision"])
    for key, val in (("weights", args.weights), ("conf", args.conf)):
        if val is not None:
            vis[key] = val
    args.gripper_box = args.gripper_box or vis["gripper_box"]
    cal = calib.load(cfg, hand_eye=False)
    depth = stereo.make_depth(cal, args.zmin or vis["z_min"], args.zmax or vis["z_max"], method=vis.get("matcher", "sgbm"))
    seg = segment.get(vis, args.seg)

    if args.live:
        with cam.source(cfg["camera"]) as grab:
            img_l, img_r = grab(3)
        process("live", img_l, img_r, depth, seg, args)
        return
    left, _ = files.list_pairs(args.pairs)
    with cam.source(cfg["camera"], args.pairs) as grab:
        for k in range(len(left)):
            img_l, img_r = grab()
            process(f"{Path(args.pairs).name}_{k + 1:04d}", img_l, img_r, depth, seg, args)


if __name__ == "__main__":
    main()
