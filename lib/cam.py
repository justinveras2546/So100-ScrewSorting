"""Acquisition stéréo : deux webcams USB (InnoMaker U20CAM) ou un dossier de paires.

Toutes les prises se font bras immobile (look-then-move) : `grab_pair` vide le tampon puis
prend les deux images au plus près du même instant (grab, grab, retrieve).

    with cam.source(cfg["camera"], dossier) as grab:   # dossier=None : caméras réelles
        img_l, img_r = grab()
"""

import platform
from contextlib import contextmanager

import cv2
import numpy as np

from lib import files

# Noms utilisables dans config.yaml (camera.controls) -> propriété OpenCV
CONTROLS = {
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


def open_cam(src, width=1920, height=1080, fps=30, fourcc="MJPG", controls=None) -> cv2.VideoCapture:
    """Ouvre une caméra (index OpenCV ou chemin /dev/v4l/...) à la résolution exacte demandée."""
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_V4L2
    cap = cv2.VideoCapture(src, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(src)  # repli sur le backend par défaut
    if not cap.isOpened():
        raise RuntimeError(f"Impossible d'ouvrir la caméra {src}")
    if fourcc:  # avant la résolution : MJPG requis pour deux flux 1080p sur l'USB 2
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    for name, value in (controls or {}).items():
        if value is None:
            continue
        if name not in CONTROLS:
            raise KeyError(f"Contrôle caméra inconnu : {name} (connus : {sorted(CONTROLS)})")
        if not cap.set(CONTROLS[name], float(value)):
            print(f"[caméra {src}] avertissement : {name}={value} refusé par le pilote")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if (w, h) != (width, height):
        raise RuntimeError(f"Caméra {src} : {w}x{h} obtenu au lieu de {width}x{height}. "
                           "La calibration n'est valable qu'à une seule résolution.")
    return cap


def open_cams(ccfg: dict, left=None, right=None) -> list[cv2.VideoCapture]:
    """Caméras gauche et droite de la section `camera` (left / right remplacent les sources)."""
    opts = dict(width=ccfg.get("width", 1920), height=ccfg.get("height", 1080), fps=ccfg.get("fps", 30),
                fourcc=ccfg.get("fourcc", "MJPG"), controls=ccfg.get("controls"))
    return [open_cam(ccfg["left"] if left is None else left, **opts),
            open_cam(ccfg["right"] if right is None else right, **opts)]


def grab_pair(caps, flush: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """(gauche, droite) en BGR, après avoir vidé `flush` images du tampon."""
    for _ in range(flush):  # images prises pendant le mouvement
        for c in caps:
            c.grab()
    if not all([c.grab() for c in caps]):
        raise RuntimeError("Lecture impossible sur une des caméras")
    frames = []
    for c in caps:
        ok, f = c.retrieve()
        if not ok:
            raise RuntimeError("Décodage impossible sur une des caméras")
        frames.append(f)
    return frames[0], frames[1]


def close_cams(caps) -> None:
    for c in caps:
        c.release()


@contextmanager
def source(ccfg: dict, folder=None):
    """Fonction grab(flush=2) -> (gauche, droite) : caméras réelles, ou paires d'un dossier
    (<dossier>/left, <dossier>/right) renvoyées en boucle."""
    if folder:
        left, right = files.list_pairs(folder)
        i = [0]

        def grab_folder(flush: int = 2):
            k = i[0] % len(left)
            i[0] += 1
            return cv2.imread(str(left[k])), cv2.imread(str(right[k]))

        yield grab_folder
        return
    caps = open_cams(ccfg)
    try:
        yield lambda flush=2: grab_pair(caps, flush)
    finally:
        close_cams(caps)


def motion(a: np.ndarray, b: np.ndarray) -> float:
    """Différence moyenne (niveaux de gris, image réduite) entre deux images."""
    ga = cv2.cvtColor(cv2.resize(a, (480, 270)), cv2.COLOR_BGR2GRAY)
    gb = cv2.cvtColor(cv2.resize(b, (480, 270)), cv2.COLOR_BGR2GRAY)
    return float(np.mean(cv2.absdiff(ga, gb)))


def grab_still(grab, flush: int, motion_thr: float):
    """Paire fraîche prise deux fois de suite : (None, raison) si la scène bouge."""
    first = grab(flush)
    second = grab(0)
    m = max(motion(first[0], second[0]), motion(first[1], second[1]))
    if m > motion_thr:
        return None, f"mouvement détecté ({m:.1f} > {motion_thr})"
    return second, ""
