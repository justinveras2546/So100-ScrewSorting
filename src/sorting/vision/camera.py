"""Acquisition d'images depuis la caméra eye-in-hand."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np


class Camera:
    """Caméra OpenCV (cv2.VideoCapture). Utilisable comme context manager."""

    def __init__(self, index: int | str = 0, width: int | None = None, height: int | None = None,
                 fps: int | None = None, fourcc: str | None = None):
        """`index` : numéro /dev/videoN ou chemin stable (/dev/v4l/by-id/...)."""
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        self._cap: cv2.VideoCapture | None = None

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "Camera":
        """Construit depuis camera.yaml."""
        return cls(cfg.get("index", 0), cfg.get("width"), cfg.get("height"), cfg.get("fps"), cfg.get("fourcc"))

    def open(self) -> None:
        """Ouvre le périphérique et applique la résolution demandée."""
        self._cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        if not self._cap.isOpened():
            raise RuntimeError(f"Impossible d'ouvrir la caméra {self.index}")
        if self.fourcc:  # avant la résolution : MJPG requis en USB 2 pour 1080p à 30 i/s
            self._cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
        if self.width:
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.fps:
            self._cap.set(cv2.CAP_PROP_FPS, self.fps)

    def grab(self, flush: int = 2) -> np.ndarray:
        """Renvoie une image BGR. `flush` images sont jetées pour vider le tampon."""
        if self._cap is None:
            self.open()
        for _ in range(flush):
            self._cap.grab()
        ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("Lecture caméra échouée")
        return frame

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def __enter__(self) -> "Camera":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()
