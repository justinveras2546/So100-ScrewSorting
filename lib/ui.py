"""Affichage et interaction : questions au clavier, dessins sur les images, retour vidéo continu."""

import threading
import time

import cv2
import numpy as np

from lib import calib as calib_
from lib import kin as kin_
from lib import measure


def confirm(msg: str) -> bool:
    return input(f"{msg} [o/N] ").strip().lower() in ("o", "oui", "y", "yes")


def ask_float(prompt: str) -> float | None:
    """Nombre lu au clavier (virgule acceptée) ; vide ou invalide -> None."""
    try:
        return float(input(prompt).strip().replace(",", "."))
    except ValueError:
        return None


def put_lines(img: np.ndarray, lines: list[str], org=(10, 28), step: int = 26, scale: float = 0.7,
              colour=(0, 255, 255)) -> None:
    for i, t in enumerate(lines):
        cv2.putText(img, t, (org[0], org[1] + step * i), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 2)


def board_overlay(img: np.ndarray, view: dict | None, cal: dict | None, text: list[str]) -> np.ndarray:
    """Coins détectés, axes de la mire (si cal est donné), état ; image réduite de moitié."""
    vis = img.copy()
    if view is not None:
        for x, y in view["img_pts"]:
            cv2.circle(vis, (int(x), int(y)), 5, (0, 255, 0), -1)
        if cal is not None:
            T, err = calib_.board_pose(view, cal["K1"], cal["D1"], cal["model"])
            if np.isfinite(err):
                axes = np.array([[0, 0, 0], [0.05, 0, 0], [0, 0.05, 0], [0, 0, 0.05]], float)
                p = calib_.project_points(axes, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], cal["K1"], cal["D1"], cal["model"])
                if np.all(np.isfinite(p)):
                    p = np.clip(p, -1e4, 1e4).astype(int)
                    for i, c in zip((1, 2, 3), ((0, 0, 255), (0, 255, 0), (255, 0, 0))):
                        cv2.line(vis, tuple(map(int, p[0])), tuple(map(int, p[i])), c, 4)
                text = text + [f"mire a {T[2, 3] * 1000:.0f} mm, reproj {err:.2f} px"]
            else:
                text = text + ["POSE INSTABLE (trop peu de coins / coins alignes) : ne pas capturer"]
    else:
        text = text + ["MIRE NON DETECTEE"]
    vis = cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2))
    put_lines(vis, text)
    return vis


def analysis_panel(scene: dict, target: dict | None, title: str) -> np.ndarray:
    """Image gauche rectifiée avec les pièces (vert = mesurable) et la vis visée."""
    vis = scene["rect_l"].copy()
    for part in scene["parts"]:
        cnts, _ = cv2.findContours(part["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, cnts, -1, (0, 200, 0) if measure.is_ok(part) else (0, 0, 255), 2)
    if target is not None:
        a, b = (tuple(int(v) for v in p) for p in target["axis_px"])
        cv2.line(vis, a, b, (255, 0, 255), 3)
        cv2.putText(vis, f"L {target['length_mm']:.1f}  tige {target['shank_mm']:.1f}  tete {target['head_mm']:.1f} mm",
                    (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 0, 255), 3)
    cv2.putText(vis, title, (30, vis.shape[0] - 30), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
    return vis


# ======================================================================
# Retour vidéo continu (6_pick.py)
# ======================================================================
def start_preview(grab, cal: dict, bot: dict, T_gc: np.ndarray, display: bool = True) -> dict:
    """Lance un fil qui lit les caméras en continu. Ce fil est le SEUL à lire les caméras et à
    toucher aux fenêtres OpenCV : il affiche la caméra gauche (cible reprojetée avec les derniers
    angles commandés bot["q_cmd"], étape en cours) et garde la dernière paire pour les mesures.

    Renvoie l'état partagé : on y écrit "status", "target" (point base) et "panel" (image).
    """
    pv = {"grab": grab, "cal": cal, "bot": bot, "T_gc": T_gc, "display": display, "lock": threading.Lock(),
          "pair": None, "t_pair": 0.0, "target": None, "status": "", "panel": None, "key": -1, "running": True}
    pv["thread"] = threading.Thread(target=_preview_loop, args=(pv,), daemon=True)
    pv["thread"].start()
    return pv


def _preview_loop(pv: dict) -> None:
    t_fail, n_fail = 0.0, 0
    while pv["running"]:
        try:
            l, r = pv["grab"](0)
        except Exception as e:  # une image perdue ne doit pas arrêter le retour vidéo
            if n_fail == 0 or time.time() - t_fail > 5.0:  # un message toutes les 5 s, pas à chaque image
                print(f"(caméra : {e} ; câble USB débranché ou tiré par le bras ?)")
                t_fail = time.time()
            n_fail += 1
            time.sleep(0.1)
            continue
        if n_fail:
            print(f"(caméra : de nouveau lue après {n_fail} échecs)")
            n_fail = 0
        with pv["lock"]:
            pv["pair"], pv["t_pair"] = (l, r), time.time()
        if pv["display"]:
            try:
                _preview_show(pv, l)
            except Exception as e:
                print(f"(retour vidéo désactivé : {e})")
                pv["display"] = False
        time.sleep(0.005)
    if pv["display"]:
        cv2.destroyAllWindows()


def _preview_show(pv: dict, img: np.ndarray) -> None:
    vis, cal, bot = img.copy(), pv["cal"], pv["bot"]
    if pv["target"] is not None and bot["q_cmd"] is not None:
        T_cb = np.linalg.inv(kin_.fk(bot["kin"], bot["q_cmd"]) @ pv["T_gc"])  # base -> caméra gauche
        p = T_cb[:3, :3] @ pv["target"] + T_cb[:3, 3]
        if p[2] > 0.01:
            u, v = calib_.project_points(p.reshape(1, 3), np.zeros(3), np.zeros(3), cal["K1"], cal["D1"],
                                         cal["model"])[0].astype(int)
            cv2.drawMarker(vis, (u, v), (0, 0, 255), cv2.MARKER_CROSS, 60, 4)
            cv2.circle(vis, (u, v), 30, (0, 0, 255), 3)
            cv2.putText(vis, f"cible a {p[2] * 1000:.0f} mm", (u + 40, v - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (0, 0, 255), 3)
    cv2.putText(vis, pv["status"], (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (0, 255, 255), 4)
    cv2.imshow("prise : retour camera", cv2.resize(vis, (vis.shape[1] // 2, vis.shape[0] // 2)))
    if pv["panel"] is not None:
        panel, pv["panel"] = pv["panel"], None
        cv2.imshow("prise : analyse", cv2.resize(panel, (panel.shape[1] // 2, panel.shape[0] // 2)))
    k = cv2.waitKey(1)
    if k != -1:
        pv["key"] = k & 0xFF


def pair_after(pv: dict, t: float, timeout: float = 5.0):
    """Première paire saisie après l'instant t (bras déjà immobile)."""
    t_end = time.time() + timeout
    while time.time() < t_end:
        with pv["lock"]:
            if pv["pair"] is not None and pv["t_pair"] > t:
                return pv["pair"][0].copy(), pv["pair"][1].copy()
        time.sleep(0.01)
    raise RuntimeError("pas d'image des caméras depuis 5 s")


def wait_key(pv: dict, keys: str) -> str:
    """Attend une des touches `keys` dans la fenêtre du retour vidéo."""
    pv["key"] = -1
    while pv["key"] == -1 or chr(pv["key"]) not in keys:
        time.sleep(0.03)
    return chr(pv["key"])


def stop_preview(pv: dict) -> None:
    pv["running"] = False
    pv["thread"].join(timeout=2)
