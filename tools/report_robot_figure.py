"""Figures 3D du robot pour le rapport, calculées depuis le URDF et la calibration main-oeil.

Même pose (pose d'observation automatique) et même point de vue pour les deux vues :
  - robot_3d_cinematique.pdf : schéma cinématique 3D (solides colorés et numérotés, pivots en cylindres
    le long de leur axe réel, angles q1..q5, repères B, G, C, empreinte du champ de la caméra) ;
  - robot_3d_modele.png : pièces STL du URDF placées par FK + paire stéréo placée par T_gripper_camL.

  python tools/report_robot_figure.py --out report/figures
"""

import argparse
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # lance depuis tools/ : rend lib/ importable

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection  # noqa: E402

from lib import calib, files, kin, viz  # noqa: E402
from lib.geom import make_T  # noqa: E402

Q_OBS = (26.7, -38.6, 0.8, 92.0, 100.1)  # pose d'observation automatique (6_pick.py)
JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
COLORS = ["#5a5a5a", "#2a56c6", "#c0392b", "#2e8b3a", "#e08a1e", "#7d3c98"]  # solides 0..5
LINK_SOLID = {"base": 0, "shoulder": 1, "upper_arm": 2, "lower_arm": 3, "wrist": 4, "gripper": 5,
              "moving_jaw_so101_v1": 5}
VIEW = dict(elev=18, azim=-58)


def read_stl(path: Path) -> np.ndarray:
    """Triangles (N, 3, 3) d'un STL binaire, en mètres."""
    data = path.read_bytes()
    n = struct.unpack("<I", data[80:84])[0]
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    return rec["v"].astype(float)


def decimate(tris: np.ndarray, cell: float) -> np.ndarray:
    """Simplification par regroupement des sommets sur une grille : triangles dégénérés retirés."""
    v = tris.reshape(-1, 3)
    key = np.round(v / cell).astype(np.int64)
    uniq, inv = np.unique(key, axis=0, return_inverse=True)
    centers = np.zeros((len(uniq), 3))
    np.add.at(centers, inv, v)
    centers /= np.bincount(inv)[:, None]
    f = inv.reshape(-1, 3)
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f = np.unique(np.sort(f[ok], axis=1), axis=0)
    return centers[f]


def link_poses(k_: dict, meshes: dict, q) -> tuple[dict, list]:
    """Poses (base robot) de chaque lien et repères de chaque joint de la chaîne (comme viz.arm)."""
    full = np.zeros(len(k_["chain"].links))
    full[k_["idx"]] = np.deg2rad(k_["signs"] * (np.asarray(q, float) - k_["offsets"]))
    frames = k_["chain"].forward_kinematics(full, full_kinematics=True)
    poses, jframes = {"base": frames[0]}, {}
    for link, Tl in zip(k_["chain"].links[1:], frames[1:]):
        if link.name in meshes["child"]:
            poses[meshes["child"][link.name]] = Tl
        if link.name in JOINTS:
            jframes[link.name] = Tl
    lo, hi = meshes["jaw"]["range"]
    poses[meshes["jaw"]["link"]] = poses["gripper"] @ meshes["jaw"]["T"] @ make_T(viz._rpy([0, 0, lo + 0.25 * (hi - lo)]), [0, 0, 0])
    return poses, [jframes[j] for j in JOINTS]


def box(center, size, R):
    """Faces (6, 4, 3) d'un pavé de taille size (repère R, centré en center)."""
    s = np.array(size) / 2
    c = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * s
    c = c @ R.T + center
    idx = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]]
    return c[idx]


def cylinder(p, axis, r, h, n=24):
    """Faces latérales + disques d'un cylindre d'axe `axis` centré en p."""
    a = axis / np.linalg.norm(axis)
    u = np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]); u /= np.linalg.norm(u)
    w = np.cross(a, u)
    t = np.linspace(0, 2 * np.pi, n + 1)
    ring = [p + r * (np.cos(x) * u + np.sin(x) * w) for x in t]
    top = [q + a * h / 2 for q in ring]
    bot = [q - a * h / 2 for q in ring]
    side = [[bot[i], bot[i + 1], top[i + 1], top[i]] for i in range(n)]
    return side, [top[:-1], bot[:-1]]


def stereo_pair(T_bc: np.ndarray, baseline: float):
    """Plaque, deux cartes et deux objectifs de la paire stéréo (repère caméra gauche : z optique)."""
    R, t = T_bc[:3, :3], T_bc[:3, 3]
    faces, colors = [], []
    plate_c = t + R @ np.array([baseline / 2, 0, -0.012])
    faces += list(box(plate_c, (baseline + 0.045, 0.034, 0.004), R)); colors += ["#222222"] * 6
    for dx in (0.0, baseline):
        faces += list(box(t + R @ np.array([dx, 0, -0.007]), (0.032, 0.032, 0.006), R)); colors += ["#1d1d1d"] * 6
        side, caps = cylinder(t + R @ np.array([dx, 0, 0.004]), R[:, 2], 0.007, 0.014, 16)
        faces += side + caps; colors += ["#444444"] * (len(side) + 2)
    return faces, colors


def shade(faces, base_rgb, light=np.array([0.4, -0.6, 0.7])):
    light = light / np.linalg.norm(light)
    out = []
    for f in faces:
        f = np.asarray(f)
        n = np.cross(f[1] - f[0], f[2] - f[0])
        n = n / (np.linalg.norm(n) + 1e-12)
        k = 0.45 + 0.55 * abs(n @ light)
        out.append(np.clip(np.array(base_rgb) * k, 0, 1))
    return out


def setup(ax, lim):
    ax.view_init(**VIEW)
    (x0, x1), (y0, y1), (z0, z1) = lim
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_zlim(z0, z1)
    ax.set_box_aspect((x1 - x0, y1 - y0, z1 - z0), zoom=1.35)
    ax.set_axis_off()


def triad(ax, T, L, name, lw=1.6, off=(-0.4, -0.4, 0.2)):
    for i, c in enumerate(("#d62728", "#2ca02c", "#1f4fd6")):
        p, d = T[:3, 3], T[:3, i] * L
        ax.quiver(*p, *d, color=c, linewidth=lw, arrow_length_ratio=0.25)
    ax.text(*(T[:3, 3] + T[:3, :3] @ np.array(off) * L), name, fontsize=18, fontweight="bold")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="report/figures")
    ap.add_argument("--cell", type=float, default=0.0015, help="taille de la grille de simplification des STL (m)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = files.load_config(args.config)
    rcfg = cfg["robot"]
    k_ = kin.load(rcfg["kinematics"])
    urdf = files.resolve(rcfg["kinematics"]["urdf"])
    meshes = viz.load_meshes(urdf)
    if meshes is None:
        raise SystemExit("Pièces STL absentes de urdf/assets : python tools/get_meshes.py")
    cal = calib.load(cfg)
    X = cal["T_gripper_camL"]
    baseline = float(np.linalg.norm(cal["T"]))
    table_z = float(rcfg.get("table_z", 0.041))
    poses, jf = link_poses(k_, meshes, Q_OBS)
    T_bg = kin.fk(k_, Q_OBS)
    T_bc = T_bg @ X
    out = files.resolve(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # empreinte sur la table du champ rectifié (celui de la mesure) : rayons des coins de l'image
    # gauche rectifiée, ramenés dans le repère caméra gauche (R1) puis base
    w, h = (int(v) for v in cal["size"])
    K_r = cal["P1"][:3, :3]
    o = T_bc[:3, 3]
    foot = []
    for u, v in ((0, 0), (w, 0), (w, h), (0, h)):
        d = T_bc[:3, :3] @ cal["R1"].T @ np.linalg.inv(K_r) @ np.array([u, v, 1.0])
        foot.append(o + (table_z - o[2]) / d[2] * d)
    foot = np.array(foot)

    # emprise commune aux deux vues : robot + zone de travail
    pts = np.vstack([[T[:3, 3] for T in jf], [T_bg[:3, 3], T_bc[:3, 3]], foot,
                     [jf[0][:3, 3] - [0.06, 0.06, 0], jf[0][:3, 3] + [0, 0.06, 0]]])
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    c = (lo + hi) / 2
    half = max(hi[0] - lo[0], hi[1] - lo[1]) / 2 + 0.01
    lim = ((c[0] - half, c[0] + half), (c[1] - half, c[1] + half), (table_z - 0.005, max(hi[2], table_z + 0.25) + 0.02))
    # table : devant le socle (ne cache pas sa partie basse)
    x_t = jf[0][0, 3] + 0.06

    # ------------------------------------------------------------------ (b) modèle 3D
    fig = plt.figure(figsize=(6, 6.4))
    ax = fig.add_subplot(projection="3d")
    setup(ax, lim)
    tx = np.array([[x_t, lim[1][0], table_z], [lim[0][1], lim[1][0], table_z],
                   [lim[0][1], lim[1][1], table_z], [x_t, lim[1][1], table_z]])
    ax.add_collection3d(Poly3DCollection([tx], facecolors="#efe3cf", edgecolors="none", alpha=0.9))
    allf, allc = [], []
    palette = {0: (0.95, 0.95, 0.95), 1: (0.93, 0.93, 0.93), 2: (0.95, 0.95, 0.95), 3: (0.95, 0.95, 0.95),
               4: (0.93, 0.93, 0.93), 5: (0.95, 0.95, 0.95)}
    for link, parts in meshes["links"].items():
        if link not in poses:
            continue
        for T_lp, f in parts:
            tris = decimate(read_stl(f), args.cell)
            T = poses[link] @ T_lp
            tris = tris @ T[:3, :3].T + T[:3, 3]
            base = (0.12, 0.12, 0.13) if "sts3215" in f.name else (0.94, 0.55, 0.2) if "base_so101" in f.name \
                else palette[LINK_SOLID.get(link, 0)]
            allf += list(tris); allc += shade(tris, base)
    sf, sc = stereo_pair(T_bc, baseline)
    allf += sf; allc += [np.array(matplotlib.colors.to_rgb(x)) for x in sc]
    ax.add_collection3d(Poly3DCollection(allf, facecolors=allc, edgecolors="none", linewidths=0))
    ax.add_collection3d(Line3DCollection([[o, p] for p in foot], colors="#3060d0", linestyles="dashed", linewidths=0.8))
    ax.add_collection3d(Poly3DCollection([foot], facecolors="#3060d0", alpha=0.08, edgecolors="#3060d0", linewidths=0.6))
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out / "robot_3d_modele.png", dpi=260, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)

    # ------------------------------------------------------------------ (a) schéma cinématique 3D
    fig = plt.figure(figsize=(6, 6.4))
    ax = fig.add_subplot(projection="3d")
    setup(ax, lim)
    ax.add_collection3d(Poly3DCollection([tx], facecolors="#f4ede0", edgecolors="#b9a98a", alpha=0.8))
    # liens : du repère d'un joint au suivant, par segments le long des axes du repère parent
    # (montre les décalages en L du URDF)
    chain_pts = [jf[0][:3, 3] - np.array([0, 0, jf[0][2, 3] - table_z])] + [T[:3, 3] for T in jf] + [T_bg[:3, 3]]
    parents = [np.eye(4)] + jf
    for i in range(len(chain_pts) - 1):
        a, b = chain_pts[i], chain_pts[i + 1]
        Rp = parents[i][:3, :3] if i > 0 else np.eye(3)
        d = Rp.T @ (b - a)
        path = [a]
        for ax_i in np.argsort(-np.abs(d)):
            step = np.zeros(3); step[ax_i] = d[ax_i]
            path.append(path[-1] + Rp @ step)
        path = np.array(path)
        ax.plot(*path.T, color=COLORS[i], linewidth=4.2, solid_capstyle="round")
        mid = path[len(path) // 2]
        ax.text(*(mid + [-0.01, -0.03, 0.012]), str(i), color=COLORS[i], fontsize=17, fontweight="bold",
                bbox=dict(boxstyle="circle,pad=0.15", fc="white", ec=COLORS[i]))
    # pivots : cylindres le long de l'axe z de chaque repère de joint
    for i, T in enumerate(jf):
        side, caps = cylinder(T[:3, 3], T[:3, 2], 0.011, 0.034)
        ax.add_collection3d(Poly3DCollection(side + caps, facecolors="#f6c9c1", edgecolors="#8e2b20", linewidths=0.3))
        ax.text(*(T[:3, 3] + [0.0, 0.025, 0.02]), f"$q_{i + 1}$", fontsize=19)
    # pince : mors fixe et mors mobile (pivot)
    g = T_bg[:3, 3]
    ax.plot(*np.array([jf[4][:3, 3], g]).T, color=COLORS[5], linewidth=3.2)
    # paire stéréo (plaque) et repères
    sf, _ = stereo_pair(T_bc, baseline)
    ax.add_collection3d(Poly3DCollection(sf[:6], facecolors="#d9c3e6", edgecolors=COLORS[5], linewidths=0.8))
    ax.plot(*np.array([jf[4][:3, 3], T_bc[:3, 3]]).T, color=COLORS[5], linewidth=1.5, linestyle=":")
    triad(ax, make_T(np.eye(3), chain_pts[0] + [-0.09, -0.05, 0]), 0.05, r"$\mathcal{B}$")
    triad(ax, T_bg, 0.04, r"$\mathcal{G}$", off=(0.6, 0.6, 0.3))
    triad(ax, T_bc, 0.04, r"$\mathcal{C}$")
    ax.add_collection3d(Line3DCollection([[o, p] for p in foot], colors="#3060d0", linestyles="dashed", linewidths=0.8))
    ax.add_collection3d(Poly3DCollection([foot], facecolors="#3060d0", alpha=0.07, edgecolors="#3060d0", linewidths=0.6))
    ax.text(*(foot[1] + [0, 0.02, 0.04]), "rectified field of view", color="#3060d0", fontsize=14, zorder=10)
    fig.subplots_adjust(0, 0, 1, 1)
    fig.savefig(out / "robot_3d_cinematique.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out / "robot_3d_cinematique.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"-> {out / 'robot_3d_cinematique.pdf'}, {out / 'robot_3d_modele.png'}")


if __name__ == "__main__":
    main()
