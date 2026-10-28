#!/usr/bin/env python
"""Calibration intrinsèque : damier, depuis des images existantes ou capturées en direct."""

from __future__ import annotations

import argparse
import glob

import cv2

from sorting.config import load_camera_config, resolve
from sorting.vision.calibration import Board, calibrate_intrinsics, find_corners, save_intrinsics
from sorting.vision.camera import Camera


def capture(cam: Camera, board: Board, n: int) -> list:
    """Capture interactive : ESPACE pour garder une image (si damier vu), q pour finir."""
    images = []
    while len(images) < n:
        img = cam.grab(flush=0)
        corners = find_corners(img, board)
        vis = img.copy()
        if corners is not None:
            cv2.drawChessboardCorners(vis, (board.cols, board.rows), corners, True)
        cv2.putText(vis, f"{len(images)}/{n}  [espace]=garder [q]=fin", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("intrinsics", vis)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and corners is not None:
            images.append(img)
    cv2.destroyAllWindows()
    return images


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--images", help="glob d'images (sinon capture caméra)")
    ap.add_argument("-n", type=int, default=20, help="nombre d'images à capturer")
    ap.add_argument("--camera-config", default=None)
    ap.add_argument("--out", default=None, help="défaut : chemin 'intrinsics' de camera.yaml")
    args = ap.parse_args()

    cfg = load_camera_config(args.camera_config)
    board = Board(**cfg.get("board", {}))
    if args.images:
        images = [cv2.imread(p) for p in sorted(glob.glob(args.images))]
    else:
        with Camera.from_config(cfg) as cam:
            images = capture(cam, board, args.n)

    K, dist, rms = calibrate_intrinsics(images, board)
    out = resolve(args.out or cfg["intrinsics"])
    save_intrinsics(out, K, dist)
    print(f"RMS = {rms:.3f} px\nK =\n{K}\ndist = {dist}\n-> {out}")


if __name__ == "__main__":
    main()
