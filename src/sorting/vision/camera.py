"""Acquisition stéréo. Interface `StereoCamera` + implémentation réelle (OpenCV) et simulée (dossier).

Toutes les prises se font bras immobile (look-then-move) : `grab_pair()` vide le
tampon puis prend les deux images au plus près du même instant (grab, grab, retrieve).
"""

from __future__ import annotations

import platform
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import cv2
import numpy as np

# Noms utilisables dans camera.yaml (section controls) -> propriété OpenCV
_CONTROLS = {
    "auto_exposure": cv2.CAP_PROP_AUTO_EXPOSURE,
    "exposure": cv2.CAP_PROP_EXPOSURE,
    "gain": cv2.CAP_PROP_GAIN,
    "auto_wb": cv2.CAP_PROP_AUTO_WB,
    "wb_temperature": cv2.CAP_PROP_WB_TEMPERATURE,
    "autofocus": cv2.CAP_PROP_AUTOFOCUS,
    "focus": cv2.CAP_PROP_FOCUS,
    "brightness": cv2.CAP_PROP_BRIGHTNESS,
    "contrast": cv2.CAP_PROP_CONTRAST,
}


class StereoCamera(ABC):
    """Paire de caméras gauche/droite. Utilisable comme context manager."""

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def grab_pair(self, flush: int = 2) -> tuple[np.ndarray, np.ndarray]:
        """Renvoie (gauche, droite) en BGR."""

    def __enter__(self) -> "StereoCamera":
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def _open_capture(index: int | str, width: int, height: int, fps: int, fourcc: str | None,
                  controls: dict[str, float] | None) -> cv2.VideoCapture:
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)  # repli sur le backend par défaut
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la caméra {index}")
    if fourcc:  # avant la résolution : MJPG requis pour deux flux 1080p sur l'USB 2
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for name, value in (controls or {}).items():
        if value is None:
            continue
        if name not in _CONTROLS:
            raise KeyError(f"Contrôle caméra inconnu : {name} (connus : {sorted(_CONTROLS)})")
        if not cap.set(_CONTROLS[name], float(value)):
            print(f"[caméra {index}] avertissement : {name}={value} refusé par le pilote")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (w, h) != (width, height):
        raise RuntimeError(f"Caméra {index} : {w}x{h} obtenu au lieu de {width}x{height}. "
                           "La calibration n'est valable qu'à une seule résolution.")
    return cap


class OpenCVStereoCamera(StereoCamera):
    """Deux webcams USB (InnoMaker U20CAM) via cv2.VideoCapture."""

    def __init__(self, left: int | str, right: int | str, width: int = 1920, height: int = 1080,
                 fps: int = 30, fourcc: str | None = "MJPG", controls: dict[str, float] | None = None):
        self.indices = (left, right)
        self.width, self.height, self.fps, self.fourcc = width, height, fps, fourcc
        self.controls = controls or {}
        self._caps: list[cv2.VideoCapture] = []

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> "OpenCVStereoCamera":
        """Construit depuis camera.yaml."""
        return cls(cfg["left"], cfg["right"], cfg.get("width", 1920), cfg.get("height", 1080),
                   cfg.get("fps", 30), cfg.get("fourcc", "MJPG"), cfg.get("controls"))

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height

    def open(self) -> None:
        self._caps = [_open_capture(i, self.width, self.height, self.fps, self.fourcc, self.controls)
                      for i in self.indices]

    def close(self) -> None:
        for c in self._caps:
            c.release()
        self._caps = []

    def grab_pair(self, flush: int = 2) -> tuple[np.ndarray, np.ndarray]:
        if not self._caps:
            self.open()
        for _ in range(flush):  # vide le tampon (images prises pendant le mouvement)
            for c in self._caps:
                c.grab()
        ok = [c.grab() for c in self._caps]
        if not all(ok):
            raise RuntimeError("Lecture impossible sur une des caméras")
        frames = []
        for c in self._caps:
            ok, f = c.retrieve()
            if not ok:
                raise RuntimeError("Décodage impossible sur une des caméras")
            frames.append(f)
        return frames[0], frames[1]


class FolderStereoCamera(StereoCamera):
    """Caméra simulée : renvoie en boucle les paires <dossier>/left/*.png, <dossier>/right/*.png."""

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        self.left = sorted((folder / "left").glob("*.png")) + sorted((folder / "left").glob("*.jpg"))
        self.right = sorted((folder / "right").glob("*.png")) + sorted((folder / "right").glob("*.jpg"))
        if not self.left or len(self.left) != len(self.right):
            raise FileNotFoundError(f"Paires introuvables ou incomplètes dans {folder}")
        self.i = 0

    def open(self) -> None:
        pass

    def close(self) -> None:
        pass

    def grab_pair(self, flush: int = 2) -> tuple[np.ndarray, np.ndarray]:
        k = self.i % len(self.left)
        self.i += 1
        return cv2.imread(str(self.left[k])), cv2.imread(str(self.right[k]))
