"""Démo stéréo de synthèse reproductible (ne prouve rien sur la précision réelle).

Colle la gourde (bottle) et la pièce (coin) des photos de téléphone dans une paire stéréo de
synthèse (profondeur connue 0,4 m), les apprend, puis les reconnaît et les situe avec le vrai
code (rectification, SGBM, lib/objects.py). Demande le modèle DINOv2 en cache local.

  python tools/demo_object_sorting.py
Ensuite, la même paire par la commande publique :
  python 7_sort_objects.py --library outputs/object_demo/library.json scan --calibration outputs/object_demo/calibration.npz
      --left outputs/object_demo/left.png --right outputs/object_demo/right.png
      --background outputs/object_demo/background.png --transform outputs/object_demo/transform.json
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lance depuis tools/ : rend lib/ importable

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from lib import calib, files, objects, stereo  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="outputs/object_demo")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    ocfg = files.load_config(args.config).get("objects") or {}
    out = files.resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    h, w, f, baseline = 480, 640, 400., .05
    gray = rng.integers(70, 120, (h, w), dtype=np.uint8)
    bg = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    left = bg.copy()
    right = np.roll(bg, -40, axis=1)  # table : disparité 40 px (0,5 m)
    # apparence réelle (photos de téléphone), géométrie stéréo de synthèse
    data = files.resolve("data/phone_objects")
    manifest = json.loads((data / "reference_manifest.json").read_text())
    photos = {r["object"]: r for r in manifest["references"] if r["original"]}
    masks = []
    for name, box, (cx, cy), size in [("bottle", "A", (270, 185), 110), ("coin", "B", (465, 285), 90)]:
        x, y, ww, hh = photos[name]["rect"]
        cut = objects.image(data / photos[name]["file"])[y:y + hh, x:x + ww]
        scale = size / max(cut.shape[:2])
        cut = cv2.resize(cut, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ch, cw = cut.shape[:2]
        mask = np.zeros((h, w), bool)
        mask[cy - ch // 2:cy - ch // 2 + ch, cx - cw // 2:cx - cw // 2 + cw] = True
        left[mask] = cut.reshape(-1, 3)
        right[np.roll(mask, -50, axis=1)] = cut.reshape(-1, 3)  # disparité 50 px : Z = fB/d = 0,4 m
        masks.append((name, box, mask))
    cal = objects.pinhole_pair(w, h, f, baseline)
    calib.save_stereo(out / "calibration.npz", cal)
    # bibliothèque propre à la démo : repart de zéro à chaque lancement
    (out / "library.json").unlink(missing_ok=True)
    lib = objects.load_library(out / "library.json", objects.load_encoder(ocfg.get("model", "facebook/dinov2-small")))
    for name, box, mask in masks:
        ref = bg.copy()
        ref[mask] = left[mask]
        objects.teach(lib, name, box, ref, mask)
        cv2.imwrite(str(out / f"{name}.png"), ref)
        cv2.imwrite(str(out / f"{name}_mask.png"), mask.astype(np.uint8) * 255)
    for name, im in [("left", left), ("right", right), ("background", bg)]:
        cv2.imwrite(str(out / f"{name}.png"), im)
    T = np.eye(4)
    (out / "transform.json").write_text(json.dumps(T.tolist()))
    rows, annotated = objects.analyse_objects(stereo.make_depth(cal, .1, .6), lib, left, right, bg, T)
    cv2.imwrite(str(out / "objects.png"), annotated)
    (out / "objects.json").write_text(json.dumps(rows, indent=2))
    assert {r["name"] for r in rows} == {"bottle", "coin"}, rows
    assert all(r["localization"] and abs(r["localization"]["camera_xyz_m"][2] - .4) < .01 for r in rows), rows
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
