#!/usr/bin/env python
"""Segmentation YOLO + stéréo : profondeur, longueur et largeur des vis.

Chaîne (repère caméra gauche rectifiée) :
  1. rectification de la paire (calibration stéréo)               [lib : OpenCV remap]
  2. segmentation d'instances sur l'image gauche rectifiée         [lib : Ultralytics YOLO-seg]
  3. disparité dense SGBM -> nuage de points (Q)                    [lib : OpenCV]
  4. plan de table par RANSAC autour de chaque pièce               [from scratch]
  5. relevé du masque sur le plan, ACP -> longueur, largeurs        [from scratch]

Exemples :
  python scripts/measure_screws.py --pairs data/screws/essai1_lr
  python scripts/measure_screws.py --pairs data/screws/essai1_lr --seg classical
  python scripts/measure_screws.py --live --weights runs/screw_segmentation/weights/best.pt

Sorties dans outputs/measure/ : image annotée, disparité, mesures (JSON).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from sorting.config import PROJECT_ROOT, load_camera_config, resolve
from sorting.vision.calibration import Calibration
from sorting.vision.camera import FolderStereoCamera, OpenCVStereoCamera
from sorting.vision.screws import analyse_pair
from sorting.vision.segmentation import YoloSegmenter, classical_masks
from sorting.vision.stereo import StereoDepth, disparity_image

DEFAULT_WEIGHTS = PROJECT_ROOT / "runs" / "screw_segmentation" / "weights" / "best.pt"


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


def process(name: str, img_l, img_r, depth: StereoDepth, segment, args) -> list[dict]:
    scene = analyse_pair(depth, segment, img_l, img_r, args.gripper_box)
    disp = scene.disparity
    if scene.plane is not None:
        n, d = scene.plane
        print(f"\n[{name}] table : distance {d * 1000:.0f} mm, inclinaison {np.degrees(np.arccos(-n[2])):.1f}°, "
              f"{scene.plane_inliers * 100:.0f} % d'inliers à 2 mm")
    else:
        print(f"\n[{name}] table non estimée : plan local par pièce")
    results = []
    for k, part in enumerate(scene.parts, start=1):
        inst, m = part.instance, part.measure
        r = {"id": k, "label": inst.label, "score": inst.score, "mask": inst.mask,
             "centroid_px": part.centroid_px.tolist(), "area_px": int(inst.mask.sum()), "ok": part.ok}
        if m is None:
            r["error"] = part.error
        else:
            r.update(kind=part.kind, length_mm=m.length * 1000, shank_mm=m.shank_width * 1000,
                     head_mm=m.head_width * 1000, depth_plane_mm=m.depth_plane * 1000,
                     depth_stereo_mm=None if m.depth_stereo is None else m.depth_stereo * 1000,
                     center_camL_mm=(depth.rect_to_cam(m.center) * 1000).round(1).tolist(),
                     axis_camL=depth.rect_to_cam(m.axis).round(4).tolist(),
                     axis_px=[p.tolist() for p in m.axis_px],
                     plane_inliers=scene.plane_inliers if scene.plane_inliers is not None else m.plane_inliers,
                     stereo_coverage=m.stereo_coverage)
        results.append(r)
    rl = scene.rect_l
    instances = scene.parts

    out = resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / f"{name}_mesures.png"), annotate(rl, results))
    cv2.imwrite(str(out / f"{name}_disparite.png"), disparity_image(disp))
    (out / f"{name}_mesures.json").write_text(json.dumps(
        [{k: v for k, v in r.items() if k != "mask"} for r in results], indent=2, ensure_ascii=False), encoding="utf-8")

    valid = np.isfinite(disp)
    print(f"[{name}] {len(instances)} instance(s), disparité valide sur {valid.mean() * 100:.0f} % de l'image")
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
    src.add_argument("--live", action="store_true", help="une paire prise avec les caméras (camera.yaml)")
    ap.add_argument("--seg", choices=["yolo", "classical"], default="yolo")
    ap.add_argument("--weights", default=str(DEFAULT_WEIGHTS))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--zmin", type=float, default=0.12, help="profondeur min attendue (m), règle la plage de disparité")
    ap.add_argument("--zmax", type=float, default=0.45)
    ap.add_argument("--gripper-box", type=float, nargs=4, default=(0.6, 0.55, 1.0, 1.0),
                    help="zone de la pince dans l'image gauche rectifiée (fractions x0 y0 x1 y1), ignorée")
    ap.add_argument("--camera-config", default=None)
    ap.add_argument("--out", default="outputs/measure")
    args = ap.parse_args()

    ccfg = load_camera_config(args.camera_config)
    calib = Calibration.load(resolve(ccfg["calibration"]))
    depth = StereoDepth(calib, args.zmin, args.zmax)
    segment = YoloSegmenter(args.weights, conf=args.conf) if args.seg == "yolo" else classical_masks

    if args.live:
        with OpenCVStereoCamera.from_config(ccfg) as cam:
            img_l, img_r = cam.grab_pair(flush=3)
        process("live", img_l, img_r, depth, segment, args)
        return
    cam = FolderStereoCamera(resolve(args.pairs))
    for k in range(len(cam.left)):
        img_l, img_r = cam.grab_pair()
        process(f"{Path(args.pairs).name}_{k + 1:04d}", img_l, img_r, depth, segment, args)


if __name__ == "__main__":
    main()
