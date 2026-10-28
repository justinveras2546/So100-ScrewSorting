"""Bureau synthétique : texture plane (z=0, repère base) rendue en perspective par homographie."""

from __future__ import annotations

import cv2
import numpy as np

from sorting.geometry.transforms import invert_T, make_T, rot_x, rot_z

K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
SIZE = (640, 480)
# texture couvrant x∈[0, 0.5], y∈[-0.25, 0.25] m à 2 px/mm
X0, Y0, PX_PER_M = 0.0, -0.25, 2000.0


def make_texture(seed: int = 0) -> np.ndarray:
    """Bureau encombré : rectangles, cercles et texte de niveaux de gris aléatoires."""
    rng = np.random.default_rng(seed)
    tex = np.full((1000, 1000), 90, np.uint8)
    for _ in range(900):
        x, y = rng.integers(0, 1000, 2)
        g = int(rng.integers(0, 255))
        if rng.random() < 0.5:
            w, h = rng.integers(8, 60, 2)
            cv2.rectangle(tex, (int(x), int(y)), (int(x + w), int(y + h)), g, -1)
        else:
            cv2.circle(tex, (int(x), int(y)), int(rng.integers(4, 30)), g, -1)
    return cv2.GaussianBlur(tex, (3, 3), 0)


def render(tex: np.ndarray, T_base_cam: np.ndarray) -> np.ndarray:
    """Image BGR vue par une caméra de pose T_base_cam."""
    T_cam_base = invert_T(T_base_cam)
    H_plane = K @ np.column_stack([T_cam_base[:3, 0], T_cam_base[:3, 1], T_cam_base[:3, 3]])
    A = np.array([[1 / PX_PER_M, 0, X0], [0, 1 / PX_PER_M, Y0], [0, 0, 1]])
    img = cv2.warpPerspective(tex, H_plane @ A, SIZE, flags=cv2.INTER_LINEAR, borderValue=40)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def camera_looking_down(x: float, y: float, z: float, yaw: float = 0.0) -> np.ndarray:
    """Pose caméra au-dessus de la table, axe optique vers -z base."""
    return make_T(rot_z(yaw) @ rot_x(180), [x, y, z])


def lawnmower(nx: int = 4, ny: int = 3, z: float = 0.3) -> list[np.ndarray]:
    """Trajectoire en serpentin au-dessus du bureau, avec quelques variations de lacet."""
    poses = []
    for j, y in enumerate(np.linspace(-0.06, 0.06, ny)):
        xs = np.linspace(0.18, 0.32, nx)
        for i, x in enumerate(xs if j % 2 == 0 else xs[::-1]):
            poses.append(camera_looking_down(x, y, z, yaw=5.0 * ((i + j) % 3 - 1)))
    return poses


def perturb(T: np.ndarray, rng: np.random.Generator, sigma_t: float, sigma_r_deg: float) -> np.ndarray:
    """Ajoute un bruit gaussien de pose (simule l'erreur FK + hand-eye)."""
    rvec = rng.normal(0, np.radians(sigma_r_deg), 3)
    return make_T(cv2.Rodrigues(rvec)[0] @ T[:3, :3], T[:3, 3] + rng.normal(0, sigma_t, 3))
