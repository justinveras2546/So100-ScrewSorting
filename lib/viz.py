"""Visualisation Rerun de la prise (6_pick.py --viz) : pour filmer une démo et rejouer un essai.

Une fenêtre Rerun avec :
  - monde 3D (repère base, z vers le haut) : table, bras tel que le programme le croit (FK des
    angles commandés), trajectoire de la pince, caméra avec son image, puis au fil de la prise
    le nuage stéréo, la vis (axe, point de saisie), les poses visées et le bac ArUco ;
  - caméra gauche en direct (rectifiée), où les éléments 3D se projettent ;
  - analyse de chaque vue : masques de segmentation, mesures, marqueurs ArUco avec leurs axes ;
  - stéréo : paire rectifiée, lignes épipolaires et appariements réellement utilisés sur la vis
    (pixel gauche -> pixel droit décalé de la disparité), carte de profondeur ;
  - journal des étapes.

  python 6_pick.py --viz ...            ouvre le visualiseur en direct
  python 6_pick.py --viz essai.rrd ...  ouvre le visualiseur et enregistre (à rejouer : rerun essai.rrd)

Toutes les fonctions acceptent v = None (pas de --viz) et ne font alors rien.
"""

import functools
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from lib import calib, kin as kin_, markers, measure, stereo
from lib.geom import make_T

# classes des masques (SegmentationImage) : couleur et nom affichés ; 0 = fond transparent
CLASSES = {0: ("", (0, 0, 0, 0)), 1: ("vis visée", (255, 0, 255)), 2: ("mesurable", (0, 220, 0)),
           3: ("écartée", (255, 60, 60)), 4: ("sur un marqueur", (255, 200, 0))}


def _safe(f):
    """Une erreur de visualisation est affichée mais n'interrompt jamais la prise."""
    @functools.wraps(f)
    def g(v, *a, **k):
        if v is None:
            return None
        try:
            return f(v, *a, **k)
        except Exception as e:
            print(f"(viz {f.__name__} : {e})")
    return g


def _rpy(rpy) -> np.ndarray:
    """Rotation URDF (roll, pitch, yaw autour des axes fixes x, y, z)."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_euler("xyz", rpy).as_matrix()


def _origin(el) -> np.ndarray:
    o = el.find("origin")
    xyz = [float(a) for a in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
    rpy = [float(a) for a in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
    return make_T(_rpy(rpy), xyz)


def load_meshes(urdf) -> dict | None:
    """Pièces 3D du URDF : {lien: [(T_lien_pièce, fichier STL)]} et le joint de la pince
    (mors mobile, hors de la chaîne ikpy). None si les STL manquent (urdf/assets, voir README)."""
    import xml.etree.ElementTree as ET
    urdf = Path(urdf)
    root = ET.parse(urdf).getroot()
    links = {}
    for link in root.findall("link"):
        for vis in link.findall("visual"):
            mesh = vis.find("geometry/mesh")
            if mesh is not None:
                links.setdefault(link.get("name"), []).append((_origin(vis), urdf.parent / mesh.get("filename")))
    if not links or not all(f.exists() for parts in links.values() for _, f in parts):
        return None
    joints = {j.get("name"): j for j in root.findall("joint")}
    jaw = joints.get("Jaw")
    lim = jaw.find("limit") if jaw is not None else None
    return {"links": links,
            # lien porté par chaque joint de la chaîne (repère du lien = repère après le joint)
            "child": {name: j.find("child").get("link") for name, j in joints.items()},
            "jaw": None if jaw is None else {"T": _origin(jaw), "link": jaw.find("child").get("link"),
                                             "range": (float(lim.get("lower")), float(lim.get("upper")))}}


def start(dest: str, cal: dict, k_: dict, X: np.ndarray, table_z: float, offset, urdf=None) -> dict:
    """Ouvre le visualiseur (dest = "live") ou un enregistrement .rrd ; objets fixes de la scène.
    Avec urdf (et ses STL dans urdf/assets), le bras est affiché pièce par pièce, sinon en squelette."""
    import rerun as rr
    import rerun.blueprint as rrb

    rr.init("so101_tri_vis")
    blueprint = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial3DView(name="Le bras tel qu'il pense être", origin="monde"),
                rrb.TextLogView(name="Étapes", origin="etapes"),
                row_shares=[4, 1]),
            rrb.Vertical(
                # éléments 3D (marqueurs, dépose, cibles, vis) projetés dans la caméra en direct
                rrb.Spatial2DView(name="Caméra gauche (direct)", origin="monde/pince/camera/rect",
                                  contents=["$origin/**", "/monde/marqueurs/**", "/monde/bac/**",
                                            "/monde/cibles/**", "/monde/vis_vue_large/**"]),
                rrb.Tabs(rrb.Spatial2DView(name="Vue large", origin="analyse/vue_large"),
                         rrb.Spatial2DView(name="Vue rapprochée", origin="analyse/vue_rapprochee"),
                         rrb.Spatial2DView(name="Bac ArUco", origin="analyse/bac")),
                rrb.Tabs(rrb.Spatial2DView(name="Appariement stéréo", origin="stereo/paire"),
                         rrb.Spatial2DView(name="Profondeur", origin="stereo/profondeur")),
                row_shares=[3, 3, 2]),
            column_shares=[3, 2]),
        collapse_panels=True)
    # visualiseur en direct (installé avec rerun-sdk dans le venv, même si le venv n'est pas
    # activé) ; avec un fichier .rrd, l'essai est en plus enregistré pour être rejoué
    # (rerun.exe sous Windows, à côté de python.exe dans .venv/Scripts). Sous Windows, le rendu
    # Vulkan par défaut fait planter le visualiseur sur certains pilotes : DirectX 12 à la place.
    if sys.platform == "win32":
        os.environ.setdefault("WGPU_BACKEND", "dx12")
    exe = next((e for e in (Path(sys.executable).with_name(n) for n in ("rerun", "rerun.exe")) if e.exists()), None)
    rr.spawn(default_blueprint=blueprint, executable_path=str(exe) if exe else shutil.which("rerun"),
             connect=dest == "live")
    if dest != "live":
        rr.set_sinks(rr.GrpcSink(), rr.FileSink(dest), default_blueprint=blueprint)

    rr.log("monde", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log("monde/base", rr.TransformAxes3D(axis_length=0.08), static=True)
    rr.log("monde/table", rr.Boxes3D(centers=[[-0.05, -0.17, table_z - 0.002]], half_sizes=[[0.30, 0.25, 0.002]],
                                     colors=[(150, 110, 70, 90)], fill_mode="solid"), static=True)
    # caméra gauche : repère pince -> caméra (main-oeil) -> caméra rectifiée (R1), sténopé rectifié
    w, h = cal["size"]
    rr.log("monde/pince/camera", rr.Transform3D(translation=X[:3, 3], mat3x3=X[:3, :3]), static=True)
    rr.log("monde/pince/camera/rect", rr.Transform3D(mat3x3=cal["R1"].T), static=True)
    rr.log("monde/pince/camera/rect", rr.Pinhole(image_from_camera=stereo.K_rect(cal), resolution=[w, h],
                                                 camera_xyz=rr.ViewCoordinates.RDF, image_plane_distance=0.08),
           static=True)
    for name in ("analyse/vue_large", "analyse/vue_rapprochee"):
        rr.log(name, rr.AnnotationContext([rr.AnnotationInfo(id=i, label=l, color=c) for i, (l, c) in CLASSES.items()]),
               static=True)
    meshes = load_meshes(urdf) if urdf is not None else None
    if meshes is None and urdf is not None:
        print("(viz : STL du bras absents de urdf/assets, bras affiché en squelette)")
    for link, parts in (meshes or {}).get("links", {}).items():
        for i, (T, f) in enumerate(parts):
            # pièces imprimées en orange, servos en gris foncé
            colour = (45, 45, 50) if f.name.startswith("sts3215") else (245, 130, 30)
            rr.log(f"monde/robot/{link}/piece{i}", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]), static=True)
            rr.log(f"monde/robot/{link}/piece{i}", rr.Asset3D(path=f, albedo_factor=colour), static=True)
    return {"rr": rr, "cal": cal, "kin": k_, "X": X, "offset": np.asarray(offset, float), "t0": time.time(),
            "meshes": meshes, "status": None, "trail": [], "running": False}


def _time(v) -> None:
    v["rr"].set_time("temps", duration=time.time() - v["t0"])


@_safe
def note(v, text: str, level: str = "INFO") -> None:
    _time(v)
    v["rr"].log("etapes", v["rr"].TextLog(text, level=level))


@_safe
def new_pick(v) -> None:
    """Efface ce qui vient de la prise précédente (vis, marqueurs, poses visées, nuages,
    analyses) : tout ce qui s'affiche ensuite vient de la nouvelle vue."""
    _time(v)
    for path in ("monde/marqueurs", "monde/bac", "monde/cibles", "monde/vis_vue_large", "monde/vis_vue_rapprochee",
                 "monde/nuage_vue_large", "monde/nuage_vue_rapprochee", "analyse", "stereo"):
        v["rr"].log(path, v["rr"].Clear(recursive=True))


@_safe
def arm(v, q, grip: float | None = None) -> None:
    """Bras (pièces 3D placées par FK, sinon squelette des articulations), pince et sa trace.
    grip = consigne de pince LeRobot (0-100), répartie linéairement sur la course du mors du URDF."""
    rr, k_ = v["rr"], v["kin"]
    full = np.zeros(len(k_["chain"].links))
    full[k_["idx"]] = np.deg2rad(k_["signs"] * (np.asarray(q, float) - k_["offsets"]))
    frames = k_["chain"].forward_kinematics(full, full_kinematics=True)
    joints = np.array([T[:3, 3] for T in frames[1:]])  # depuis l'axe shoulder_pan jusqu'au TCP
    T = frames[-1]
    m = v["meshes"]
    if m is None:
        rr.log("monde/bras/segments", rr.LineStrips3D([joints], radii=0.012, colors=[(240, 140, 40)]))
        rr.log("monde/bras/articulations", rr.Points3D(joints[:-1], radii=0.018, colors=[(60, 60, 70)]))
    else:
        # repère du socle = base de la chaîne ; puis lien porté par chaque joint (le dernier maillon
        # ikpy, le TCP, ne porte pas de pièce)
        poses = {"base": frames[0]}
        for link, Tl in zip(k_["chain"].links[1:], frames[1:]):
            if link.name in m["child"]:
                poses[m["child"][link.name]] = Tl
        if m["jaw"] is not None and "gripper" in poses:
            lo, hi = m["jaw"]["range"]
            a = lo + (hi - lo) * np.clip((grip if grip is not None else 0.0) / 100.0, 0, 1)
            poses[m["jaw"]["link"]] = poses["gripper"] @ m["jaw"]["T"] @ make_T(_rpy([0, 0, a]), [0, 0, 0])
        for link, Tl in poses.items():
            if link in m["links"]:
                rr.log(f"monde/robot/{link}", rr.Transform3D(translation=Tl[:3, 3], mat3x3=Tl[:3, :3]))
    rr.log("monde/pince", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))
    rr.log("monde/pince/axes", rr.TransformAxes3D(axis_length=0.04))
    if not v["trail"] or np.linalg.norm(v["trail"][-1] - T[:3, 3]) > 0.002:
        v["trail"] = (v["trail"] + [T[:3, 3]])[-600:]
        rr.log("monde/trace_pince", rr.LineStrips3D([np.array(v["trail"])], radii=0.002, colors=[(0, 200, 255)]))


@_safe
def follow(v, pv: dict, bot: dict, hz: float = 10.0) -> None:
    """Fil qui envoie à hz le bras (angles commandés : on ne lit pas le bus servo depuis ce
    fil), l'image gauche en direct (rectifiée) et l'étape en cours (pv["status"])."""

    def loop():
        while v["running"]:
            try:
                _time(v)
                if bot["q_cmd"] is not None:
                    arm(v, bot["q_cmd"], bot.get("grip_cmd"))
                with pv["lock"]:
                    pair = pv["pair"]
                if pair is not None:
                    rect_l, _ = calib.rectify(v["cal"], *pair)
                    v["rr"].log("monde/pince/camera/rect/image",
                                v["rr"].Image(rect_l, color_model="BGR").compress(jpeg_quality=75))
                if pv["status"] != v["status"]:
                    v["status"] = pv["status"]
                    if v["status"]:
                        v["rr"].log("etapes", v["rr"].TextLog(f"▶ {v['status']}", level="DEBUG"))
            except Exception as e:
                print(f"(viz direct : {e})")
            time.sleep(1.0 / hz)

    v["running"] = True
    v["thread"] = threading.Thread(target=loop, daemon=True)
    v["thread"].start()


@_safe
def stop(v) -> None:
    v["running"] = False
    if "thread" in v:
        v["thread"].join(timeout=2)
    v["rr"].disconnect()


def _rect_to_base(v, pts, q):
    return kin_.cam_to_base(v["kin"], stereo.rect_to_cam(v["cal"], pts), q, v["X"], v["offset"])


@_safe
def scene(v, scene_: dict, target: dict | None, img_l: np.ndarray, img_r: np.ndarray, q, name: str) -> None:
    """Analyse d'une vue (name = vue_large | vue_rapprochee) : masques, mesures, stéréo, nuage 3D."""
    rr, cal = v["rr"], v["cal"]
    _time(v)
    rl = scene_["rect_l"]
    h, w = rl.shape[:2]
    base = f"analyse/{name}"
    rr.log(f"{base}/image", rr.Image(rl, color_model="BGR").compress(jpeg_quality=85))
    # masques : vis visée, mesurables, écartées (dont celles sur un marqueur)
    seg_ids = np.zeros((h, w), np.uint8)
    labels, centres = [], []
    for part in scene_["parts"]:
        m = part["measure"]
        cls = (1 if target is not None and part["mask"] is target["mask"] else 2 if measure.is_ok(part)
               else 4 if part["error"] == "sur un marqueur ArUco" else 3)
        seg_ids[part["mask"] & (seg_ids == 0)] = cls
        txt = (f"{part['kind']} L {m['length'] * 1000:.1f} mm" if m is not None else part["error"])
        if "score" in part:
            txt += f" ({part.get('label', '')} {part['score']:.2f})"
        labels.append(txt)
        centres.append(measure.centroid(part["mask"]))
    rr.log(f"{base}/masques", rr.SegmentationImage(seg_ids, opacity=0.45))
    if centres:
        rr.log(f"{base}/etiquettes", rr.Points2D(centres, radii=-4, labels=labels, colors=[(255, 255, 255)]))
    if target is not None:
        rr.log(f"{base}/axe_vis", rr.LineStrips2D([np.asarray(target["axis_px"], float)], radii=-2.5,
                                                  colors=[(255, 0, 255)],
                                                  labels=[f"L {target['length_mm']:.1f}  tige {target['shank_mm']:.1f}  "
                                                          f"tête {target['head_mm']:.1f} mm"]))

    # stéréo : paire rectifiée côte à côte, épipolaires, appariements sur la vis visée
    disp = scene_["disparity"]
    pair = np.hstack([rl, calib.rectify(cal, img_l, img_r)[1]])
    rr.log("stereo/paire/image", rr.Image(pair, color_model="BGR").compress(jpeg_quality=80))
    rows = np.arange(40, h, 60)
    rr.log("stereo/paire/epipolaires", rr.LineStrips2D([[[0, y], [pair.shape[1], y]] for y in rows],
                                                       radii=-0.6, colors=[(0, 255, 255, 110)]))
    # appariements sur la vis visée, sinon sur toutes les pièces détectées
    src = target["mask"] if target is not None else np.any([p["mask"] for p in scene_["parts"]] or
                                                          [np.isfinite(disp)], axis=0)
    pts = stereo.points(cal, disp)
    vv, uu = np.nonzero(src & np.isfinite(pts[..., 2]))
    if len(uu):
        pick = np.random.default_rng(0).choice(len(uu), min(70, len(uu)), replace=False)
        u, vy, d = uu[pick].astype(float), vv[pick].astype(float), disp[vv[pick], uu[pick]]
        order = np.argsort(np.argsort(u + vy))  # arc-en-ciel le long de la pièce : chaque trait se distingue
        cols = cv2.applyColorMap((order * 255 // max(len(u) - 1, 1)).astype(np.uint8),
                                 cv2.COLORMAP_TURBO).reshape(-1, 3)[:, ::-1]
        rr.log("stereo/paire/appariements",
               rr.LineStrips2D(np.stack([np.column_stack([u, vy]), np.column_stack([u - d + w, vy])], axis=1),
                               radii=-1.2, colors=cols))
        rr.log("stereo/paire/points", rr.Points2D(np.vstack([np.column_stack([u, vy]), np.column_stack([u - d + w, vy])]),
                                                  radii=-2.5, colors=np.vstack([cols, cols])))
    rr.log("stereo/profondeur", rr.DepthImage(np.nan_to_num(pts[..., 2], nan=0.0).astype(np.float32), meter=1.0,
                                              colormap="turbo"))

    # nuage 3D dans le repère base (couleurs de l'image), vis visée en magenta
    step = 4
    sub = pts[::step, ::step].reshape(-1, 3)
    col = rl[::step, ::step, ::-1].reshape(-1, 3)
    ok = np.isfinite(sub).all(axis=1) & (sub[:, 2] > 0.05) & (sub[:, 2] < 0.6)
    rr.log(f"monde/nuage_{name}", rr.Points3D(_rect_to_base(v, sub[ok], q), colors=col[ok], radii=0.0012))
    if target is not None:
        vs, us = np.nonzero(target["mask"] & np.isfinite(pts[..., 2]))
        rr.log(f"monde/vis_{name}/points", rr.Points3D(_rect_to_base(v, pts[vs, us], q), colors=[(255, 0, 255)],
                                                       radii=0.0015))
        L = target["length_mm"] / 1000
        rr.log(f"monde/vis_{name}/axe", rr.Arrows3D(origins=[target["center"] - target["axis"] * L / 2],
                                                    vectors=[target["axis"] * L], radii=0.002, colors=[(255, 0, 255)],
                                                    labels=[f"vis {target['length_mm']:.1f} mm"]))
        rr.log(f"monde/vis_{name}/saisie", rr.Points3D([target["grasp"]], radii=0.005, colors=[(255, 255, 0)],
                                                       labels=["saisie"]))


@_safe
def bin_(v, b: dict | None, img_l: np.ndarray, q, bcfg: dict, view: str | None = "vue_large") -> None:
    """Marqueurs ArUco vus (contours, axes x rouge / y vert) : image du bac, analyse de la vue
    `view` (image gauche rectifiée) et monde 3D (donc aussi projetés dans la caméra en direct)."""
    rr, cal = v["rr"], v["cal"]
    _time(v)
    size = 0.04  # longueur des axes dessinés
    found = markers.detect(img_l, bcfg.get("dictionary", "DICT_4X4_50"))
    poses, sizes = {}, {}
    for i, c in found.items():
        sizes[i] = markers.marker_size(bcfg, i)
        if sizes[i] is None:  # marqueur d'aucun bac : contour seul
            continue
        T, err = markers.pose(c, sizes[i], cal["K1"], cal["D1"], cal["model"])
        if np.isfinite(err):
            poses[i] = T
    vis = markers.draw(img_l, found, poses, cal, size)
    rr.log("analyse/bac/image", rr.Image(vis, color_model="BGR").compress(jpeg_quality=85))
    if view is not None:  # sur l'image rectifiée de l'analyse : coins rectifiés, axes par K rectifiée
        K, R1 = stereo.K_rect(cal), cal["R1"]
        boxes, axes, labels = [], [], []
        for i, c in found.items():
            r = calib.rectify_points(cal, c, "left")
            boxes.append(np.vstack([r, r[:1]]))
            labels.append(f"ArUco {i}")
            if i in poses:
                p3 = (R1 @ (poses[i][:3, :3] @ (np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]) * size * 1.5).T
                            + poses[i][:3, 3:4])).T
                uv = (K @ p3.T).T
                uv = uv[:, :2] / uv[:, 2:]
                axes += [uv[[0, 1]], uv[[0, 2]]]
        rr.log(f"analyse/{view}/aruco", rr.LineStrips2D(boxes, radii=-2, colors=[(255, 220, 0)], labels=labels))
        rr.log(f"analyse/{view}/aruco_axes", rr.LineStrips2D(axes, radii=-3, colors=[(255, 40, 40), (40, 220, 40)] * (len(axes) // 2)))
    T_bc = kin_.fk(v["kin"], q) @ v["X"]
    for i, T in poses.items():
        T_bm = T_bc @ T
        rr.log(f"monde/marqueurs/id{i}", rr.Transform3D(translation=T_bm[:3, 3] + v["offset"], mat3x3=T_bm[:3, :3]))
        rr.log(f"monde/marqueurs/id{i}/axes", rr.TransformAxes3D(axis_length=size * 1.5))
        a = size * 1.5  # mêmes axes en lignes : projetées aussi dans la caméra en direct
        rr.log(f"monde/marqueurs/id{i}/axes_lignes", rr.LineStrips3D([[[0, 0, 0], [a, 0, 0]], [[0, 0, 0], [0, a, 0]]],
                                                                    colors=[(255, 40, 40), (40, 220, 40)], radii=-3))
        rr.log(f"monde/marqueurs/id{i}/carre", rr.Boxes3D(half_sizes=[[sizes[i] / 2, sizes[i] / 2, 0.0005]],
                                                          colors=[(20, 20, 20)], fill_mode="solid",
                                                          labels=[f"ArUco {i}"]))
    if b is not None:
        p = b["drop"]
        rr.log("monde/bac/depose", rr.Points3D([[p[0], p[1], b["drop_z"]]], radii=0.006, colors=[(255, 0, 255)],
                                               labels=[f"dépose « {b['kind']} »"]))
        rr.log("monde/bac/verticale", rr.LineStrips3D([[p, [p[0], p[1], b["drop_z"]]]], radii=0.0015,
                                                      colors=[(255, 0, 255)]))


@_safe
def pose(v, name: str, T: np.ndarray, label: str = "") -> None:
    """Pose visée de la pince (repère base), affichée en axes."""
    _time(v)
    rr = v["rr"]
    rr.log(f"monde/cibles/{name}", rr.Transform3D(translation=T[:3, 3], mat3x3=T[:3, :3]))
    rr.log(f"monde/cibles/{name}/axes", rr.TransformAxes3D(axis_length=0.025))
    if label:
        rr.log(f"monde/cibles/{name}/nom", rr.Points3D([[0, 0, 0]], radii=0.003, labels=[label],
                                                       colors=[(255, 255, 0)]))
