#!/usr/bin/env python
"""Figures du rapport pour une paire stéréo : rectification, appariements SIFT, disparité, mesure.

Le SIFT ne sert pas à la mesure (qui repose sur la disparité dense SGBM) : il vérifie que la
rectification aligne bien les deux images (un même point doit tomber sur la même ligne).

Exemple :
  python scripts/stereo_figures.py --pairs data/screws/essai1_lr --index 2 --truth 44 5.7 9.77

Sorties dans outputs/figures/<nom>/ :
  1_paire_brute.png            images d'origine gauche | droite
  2_rectifiee_epipolaires.png  paire rectifiée + lignes horizontales (zoom sur la pièce)
  3_appariements_sift.png      appariements SIFT sur la paire rectifiée, couleur = |dy|
  4_disparite.png              carte de disparité (+ échelle en profondeur)
  5_mesure.png                 masque, axe, largeurs ; valeurs mesurées et vraies
  6_profil_largeur.png         largeur le long de l'axe (tige / tête)
  stats.json                   chiffres repris dans le rapport
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import _bootstrap  # noqa: F401
import cv2
import numpy as np

from sorting.config import load_camera_config, resolve
from sorting.vision.calibration import Calibration
from sorting.vision.camera import FolderStereoCamera
from sorting.vision.measure import measure_part, table_plane
from sorting.vision.segmentation import classical_masks
from sorting.vision.stereo import StereoDepth, disparity_image

FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(img, text, org, scale=1.0, colour=(255, 255, 255)):
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), max(3, int(5 * scale)), cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, colour, max(1, int(2 * scale)), cv2.LINE_AA)


def side_by_side(a, b, titles, width=1800):
    pair = np.hstack([a, b])
    pair = cv2.resize(pair, (width, int(pair.shape[0] * width / pair.shape[1])))
    for i, t in enumerate(titles):
        label(pair, t, (20 + i * width // 2, 45), 1.1)
    return pair


def sift_matches(rl, rr, ratio=0.7):
    # bois peu contrasté : égalisation locale (CLAHE) + seuil de contraste SIFT abaissé
    sift = cv2.SIFT_create(8000, contrastThreshold=0.01)
    clahe = cv2.createCLAHE(3.0, (8, 8))
    gl, gr = (clahe.apply(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY)) for x in (rl, rr))
    k1, d1 = sift.detectAndCompute(gl, None)
    k2, d2 = sift.detectAndCompute(gr, None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(d1, d2, k=2) if m.distance < ratio * n.distance]
    p1 = np.array([k1[m.queryIdx].pt for m in good])
    p2 = np.array([k2[m.trainIdx].pt for m in good])
    return p1, p2


def draw_matches(rl, rr, p1, p2, max_lines=300):
    w = rl.shape[1]
    canvas = np.hstack([rl, rr]).copy()
    dy = p1[:, 1] - p2[:, 1]
    order = np.argsort(np.abs(dy))[::-1][:max_lines]  # les pires d'abord, toutes visibles si peu nombreuses
    for i in order:
        e = min(abs(dy[i]) / 2.0, 1.0)  # vert = |dy| 0 px, rouge >= 2 px
        colour = (0, int(255 * (1 - e)), int(255 * e))
        a = tuple(int(v) for v in p1[i])
        b = (int(p2[i][0]) + w, int(p2[i][1]))
        cv2.line(canvas, a, b, colour, 2, cv2.LINE_AA)
        cv2.circle(canvas, a, 6, colour, 2)
        cv2.circle(canvas, b, 6, colour, 2)
    return canvas


def depth_colourbar(disp, f_b, height, width=140):
    """Barre d'échelle : couleurs de la carte de disparité -> profondeur Z = f*B/d (mm)."""
    valid = disp[np.isfinite(disp)]
    lo, hi = np.percentile(valid, (2, 98))
    bar = np.zeros((height, width, 3), np.uint8)
    ramp = cv2.applyColorMap(np.linspace(255, 0, height).astype(np.uint8)[:, None], cv2.COLORMAP_TURBO)
    bar[:, :40] = ramp
    for k in range(6):
        y = int(k * (height - 1) / 5)
        d = hi - (hi - lo) * k / 5
        label(bar, f"{f_b / d * 1000:.0f}", (46, max(25, min(height - 8, y + 10))), 0.7)
    label(bar, "Z mm", (46, height // 2), 0.6, (200, 200, 200))
    return bar


def crop_box(mask, pad=80):
    v, u = np.nonzero(mask)
    return max(0, v.min() - pad), v.max() + pad, max(0, u.min() - pad), u.max() + pad


def profile_plot(centres, widths, truth=None, size=(900, 420)):
    W, H = size
    img = np.full((H, W, 3), 255, np.uint8)
    x0, y0, x1, y1 = 80, 30, W - 30, H - 60
    s = (centres - centres.min()) * 1000
    w = widths * 1000
    ymax = max(12.0, w.max() * 1.15)
    X = lambda v: int(x0 + v / max(s.max(), 1e-6) * (x1 - x0))
    Y = lambda v: int(y1 - v / ymax * (y1 - y0))
    cv2.rectangle(img, (x0, y0), (x1, y1), (180, 180, 180), 1)
    for g in range(0, int(ymax) + 1, 2):
        cv2.line(img, (x0, Y(g)), (x1, Y(g)), (235, 235, 235), 1)
        cv2.putText(img, str(g), (x0 - 35, Y(g) + 5), FONT, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
    if truth is not None:
        for val, name in ((truth[1], "tige vraie"), (truth[2], "tete vraie")):
            cv2.line(img, (x0, Y(val)), (x1, Y(val)), (0, 140, 255), 1, cv2.LINE_AA)
            cv2.putText(img, f"{name} {val:.2f}", (x0 + 8, Y(val) - 8), FONT, 0.5, (0, 110, 220), 1, cv2.LINE_AA)
    pts = np.array([[X(a), Y(b)] for a, b in zip(s, w)], np.int32)
    cv2.polylines(img, [pts], False, (180, 90, 20), 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, tuple(p), 3, (180, 90, 20), -1)
    cv2.putText(img, "position le long de l'axe (mm)", (x0 + 220, H - 20), FONT, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
    cv2.putText(img, "largeur (mm)", (5, y0 - 10), FONT, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
    for v in np.linspace(0, s.max(), 6):
        cv2.putText(img, f"{v:.0f}", (X(v) - 10, y1 + 22), FONT, 0.5, (90, 90, 90), 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", required=True)
    ap.add_argument("--index", type=int, default=1, help="numéro de la paire (1 = première)")
    ap.add_argument("--truth", type=float, nargs=3, default=None, metavar=("L", "TIGE", "TETE"),
                    help="dimensions vraies en mm (pied à coulisse)")
    ap.add_argument("--gripper-box", type=float, nargs=4, default=(0.6, 0.55, 1.0, 1.0))
    ap.add_argument("--out", default="outputs/figures")
    args = ap.parse_args()

    calib = Calibration.load(resolve(load_camera_config()["calibration"]))
    depth = StereoDepth(calib, 0.12, 0.45)
    cam = FolderStereoCamera(resolve(args.pairs))
    for _ in range(args.index):
        img_l, img_r = cam.grab_pair()
    name = f"{Path(args.pairs).name}_{args.index:04d}"
    out = resolve(args.out) / name
    out.mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(out / "1_paire_brute.png"), side_by_side(img_l, img_r, ["gauche (brute)", "droite (brute)"]))

    rl, rr = depth.rectify(img_l, img_r)
    h, w = rl.shape[:2]
    gripper = np.zeros((h, w), bool)
    x0, y0, x1, y1 = args.gripper_box
    gripper[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)] = True
    parts = [i for i in classical_masks(rl) if not (i.mask & gripper).any()]
    part = max(parts, key=lambda i: i.mask.sum()) if parts else None

    # 2. paire rectifiée + lignes épipolaires (horizontales), zoom autour de la pièce
    epi = np.hstack([rl, rr]).copy()
    for y in range(0, h, 40):
        cv2.line(epi, (0, y), (2 * w, y), (0, 255, 255), 1)
    if part is not None:
        a, b, _, _ = crop_box(part.mask, pad=160)
        epi = epi[a:b]
    epi = cv2.resize(epi, (1800, int(epi.shape[0] * 1800 / epi.shape[1])))
    label(epi, "gauche rectifiee", (20, 40), 1.0)
    label(epi, "droite rectifiee", (920, 40), 1.0)
    cv2.imwrite(str(out / "2_rectifiee_epipolaires.png"), epi)

    # 3. appariements SIFT : contrôle de la rectification
    p1, p2 = sift_matches(rl, rr)
    dy = p1[:, 1] - p2[:, 1]
    dx = p1[:, 0] - p2[:, 0]
    inl = np.abs(dy) < 5  # écarte les faux appariements évidents pour les statistiques
    stats = {"sift_matches": int(len(dy)), "sift_dy_median_px": float(np.median(dy[inl])),
             "sift_abs_dy_p90_px": float(np.percentile(np.abs(dy[inl]), 90)),
             "sift_disparity_median_px": float(np.median(dx[inl])),
             "sift_depth_median_mm": float(calib.f_rect * calib.baseline / np.median(dx[inl]) * 1000)}
    m_img = cv2.resize(draw_matches(rl, rr, p1, p2), (1800, int(h * 1800 / (2 * w))))
    label(m_img, f"SIFT : {len(dy)} appariements, |dy| median {np.median(np.abs(dy[inl])):.2f} px, "
                 f"p90 {stats['sift_abs_dy_p90_px']:.2f} px  (vert = meme ligne, rouge >= 2 px)", (20, 40), 0.8)
    cv2.imwrite(str(out / "3_appariements_sift.png"), m_img)

    # 4. disparité dense SGBM + échelle en profondeur
    disp = depth.disparity(rl, rr)
    d_img = disparity_image(disp)
    d_img = np.hstack([d_img, depth_colourbar(disp, calib.f_rect * calib.baseline, h, 200)])
    d_img = cv2.resize(d_img, (1400, int(d_img.shape[0] * 1400 / d_img.shape[1])))
    label(d_img, f"disparite SGBM (valide sur {np.isfinite(disp).mean() * 100:.0f} % des pixels)", (20, 40), 0.9)
    cv2.imwrite(str(out / "4_disparite.png"), d_img)
    stats["disparity_valid_fraction"] = float(np.isfinite(disp).mean())

    if part is None:
        print("Aucune pièce détectée : figures 5 et 6 non produites")
    else:
        pts = depth.points(disp)
        busy = gripper | (cv2.dilate(part.mask.astype(np.uint8), np.ones((31, 31), np.uint8)) > 0)
        n, d, frac = table_plane(pts, exclude=busy)
        m = measure_part(part.mask, pts, depth.K_rect, plane=(n, d))
        stats.update(table_distance_mm=d * 1000, table_inliers=frac, length_mm=m.length * 1000,
                     shank_mm=m.shank_width * 1000, head_mm=m.head_width * 1000,
                     depth_plane_mm=m.depth_plane * 1000,
                     depth_stereo_mm=None if m.depth_stereo is None else m.depth_stereo * 1000)
        if args.truth:
            stats["truth_mm"] = dict(zip(("length", "shank", "head"), args.truth))
            stats["error_mm"] = {"length": stats["length_mm"] - args.truth[0],
                                 "shank": stats["shank_mm"] - args.truth[1], "head": stats["head_mm"] - args.truth[2]}

        # 5. mesure : contour, axe, quelques largeurs projetées dans l'image
        a, b, c0, c1 = crop_box(part.mask, pad=70)
        vis = rl.copy()
        cnts, _ = cv2.findContours(part.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnts, -1, (0, 220, 0), 1)
        e0, e1 = (tuple(int(v) for v in p) for p in m.axis_px)
        cv2.line(vis, e0, e1, (255, 0, 255), 1, cv2.LINE_AA)
        K = depth.K_rect
        centres, widths = m.extra["profile"]
        perp = m.extra["perp"]
        for sc, wd in list(zip(centres, widths))[::4]:
            p = m.center + sc * m.axis
            q = np.array([p - perp * wd / 2, p + perp * wd / 2]) @ K.T
            q = (q[:, :2] / q[:, 2:]).astype(int)
            cv2.line(vis, tuple(q[0]), tuple(q[1]), (0, 200, 255), 1, cv2.LINE_AA)
        zoom = cv2.resize(vis[a:b, c0:c1], None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
        lines = [f"longueur {stats['length_mm']:.2f} mm", f"tige {stats['shank_mm']:.2f} mm",
                 f"tete {stats['head_mm']:.2f} mm", f"Z {stats['depth_plane_mm']:.0f} mm"]
        if args.truth:
            lines = [f"{t}  (vrai {v:.2f}, ecart {e:+.2f})" for t, v, e in
                     zip(lines[:3], args.truth, stats["error_mm"].values())] + lines[3:]
        panel = np.full((zoom.shape[0], 760, 3), 255, np.uint8)
        for i, t in enumerate(lines):
            cv2.putText(panel, t, (20, 60 + 50 * i), FONT, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
        cv2.imwrite(str(out / "5_mesure.png"), np.hstack([zoom, panel]))
        cv2.imwrite(str(out / "6_profil_largeur.png"), profile_plot(centres, widths, args.truth))

    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"-> figures dans {out}")


if __name__ == "__main__":
    main()
