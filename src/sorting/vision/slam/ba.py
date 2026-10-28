"""Bundle adjustment : Levenberg-Marquardt, jacobiennes analytiques, complément de Schur.

Paramétrage : poses T_cam_world (R, t) mises à jour par R <- exp(δθ) R, t <- t + δt ;
points 3D additifs. Perte de Huber (IRLS) sur la reprojection. Les a priori de pose
(T_world_cam, p. ex. FK + hand-eye) ajoutent des résidus position/orientation pondérés.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import sparse

from sorting.geometry.transforms import invert_T, make_T


@dataclass
class BAResult:
    T_world_cams: list[np.ndarray]
    points: np.ndarray
    rms_before: float
    rms_after: float
    residuals_px: np.ndarray  # erreur de reprojection par observation
    iterations: int = 0


def _skew(v: np.ndarray) -> np.ndarray:
    """Matrices antisymétriques (N,3,3) de vecteurs (N,3)."""
    S = np.zeros(v.shape[:-1] + (3, 3))
    S[..., 0, 1], S[..., 0, 2] = -v[..., 2], v[..., 1]
    S[..., 1, 0], S[..., 1, 2] = v[..., 2], -v[..., 0]
    S[..., 2, 0], S[..., 2, 1] = -v[..., 1], v[..., 0]
    return S


def _block_diag_csr(blocks: np.ndarray) -> sparse.csr_matrix:
    """Matrice creuse bloc-diagonale à partir de blocs (N,k,k)."""
    n, k, _ = blocks.shape
    base = (np.arange(n) * k)[:, None, None]
    rows = base + np.arange(k)[None, :, None] + np.zeros((1, 1, k), int)
    cols = base + np.zeros((1, k, 1), int) + np.arange(k)[None, None, :]
    return sparse.csr_matrix((blocks.ravel(), (rows.ravel(), cols.ravel())), shape=(n * k, n * k))


def _exp(w: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.asarray(w, float).reshape(3, 1))[0]


def _log(R: np.ndarray) -> np.ndarray:
    return cv2.Rodrigues(np.ascontiguousarray(R))[0].ravel()


def _huber_weights(s: np.ndarray, k: float) -> np.ndarray:
    return np.where(s <= k, 1.0, k / np.maximum(s, 1e-12))


def _huber_cost(s: np.ndarray, k: float) -> float:
    return float(np.sum(np.where(s <= k, s**2, 2 * k * s - k**2)))


def bundle_adjust(
    K: np.ndarray,
    T_world_cams: list[np.ndarray],
    points: np.ndarray,
    cam_idx: np.ndarray,
    pt_idx: np.ndarray,
    uv: np.ndarray,
    fixed: set[int] | None = None,
    priors: list[np.ndarray | None] | None = None,
    sigma_px: float = 1.0,
    prior_sigma_t: float = 0.01,
    prior_sigma_r_deg: float = 2.0,
    huber_k: float = 2.0,
    max_iter: int = 30,
) -> BAResult:
    """Optimise les poses non fixées et les points pour minimiser la reprojection (+ a priori)."""
    fixed = fixed or set()
    priors = priors or [None] * len(T_world_cams)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    n_cams, n_pts, n_obs = len(T_world_cams), len(points), len(uv)
    cam_idx, pt_idx = np.asarray(cam_idx), np.asarray(pt_idx)
    var_cams = [c for c in range(n_cams) if c not in fixed]
    col = np.full(n_cams, -1)
    col[var_cams] = np.arange(len(var_cams))
    nv = len(var_cams)
    w_t, w_r = 1.0 / prior_sigma_t, 1.0 / np.radians(prior_sigma_r_deg)
    prior_cams = [c for c in var_cams if priors[c] is not None]

    Tcw = [invert_T(T) for T in T_world_cams]
    Rs = np.array([T[:3, :3] for T in Tcw])
    ts = np.array([T[:3, 3] for T in Tcw])
    X = np.asarray(points, float).copy()

    def reproj(Rs, ts, X):
        Xw = X[pt_idx]
        RX = np.einsum("nij,nj->ni", Rs[cam_idx], Xw)
        Xc = RX + ts[cam_idx]
        z = np.where(np.abs(Xc[:, 2]) > 1e-9, Xc[:, 2], 1e-9)
        proj = np.column_stack([fx * Xc[:, 0] / z + cx, fy * Xc[:, 1] / z + cy])
        return proj - uv, RX, Xc, z

    def prior_res(R, t, c):
        R_wc, Tp = R.T, priors[c]
        return np.r_[w_t * (-R_wc @ t - Tp[:3, 3]), w_r * _log(R_wc @ Tp[:3, :3].T)]

    def total_cost(Rs, ts, X):
        r = reproj(Rs, ts, X)[0]
        cost = _huber_cost(np.linalg.norm(r, axis=1) / sigma_px, huber_k)
        return cost + sum(float(np.sum(prior_res(Rs[c], ts[c], c) ** 2)) for c in prior_cams)

    def apply(Rs, ts, X, dc, dp):
        Rs2, ts2 = Rs.copy(), ts.copy()
        for k, c in enumerate(var_cams):
            Rs2[c] = _exp(dc[6 * k:6 * k + 3]) @ Rs[c]
            ts2[c] = ts[c] + dc[6 * k + 3:6 * k + 6]
        return Rs2, ts2, X + dp.reshape(-1, 3)

    r0 = reproj(Rs, ts, X)[0]
    rms_before = float(np.sqrt(np.mean(np.sum(r0**2, axis=1))))
    cost = total_cost(Rs, ts, X)
    lam = 1e-4
    it = 0
    for it in range(1, max_iter + 1):
        r, RX, Xc, z = reproj(Rs, ts, X)
        w = _huber_weights(np.linalg.norm(r, axis=1) / sigma_px, huber_k) / sigma_px**2
        Jproj = np.zeros((n_obs, 2, 3))
        Jproj[:, 0, 0] = fx / z
        Jproj[:, 0, 2] = -fx * Xc[:, 0] / z**2
        Jproj[:, 1, 1] = fy / z
        Jproj[:, 1, 2] = -fy * Xc[:, 1] / z**2
        Jp = Jproj @ Rs[cam_idx]  # (n,2,3)
        Jc = np.concatenate([Jproj @ -_skew(RX), Jproj], axis=2)  # (n,2,6)

        # Blocs points
        Hpp = np.zeros((n_pts, 3, 3))
        gp = np.zeros((n_pts, 3))
        np.add.at(Hpp, pt_idx, w[:, None, None] * np.einsum("nki,nkj->nij", Jp, Jp))
        np.add.at(gp, pt_idx, w[:, None] * np.einsum("nki,nk->ni", Jp, r))
        # Blocs caméras et couplage
        Hcc = np.zeros((6 * nv, 6 * nv))
        gc = np.zeros(6 * nv)
        ov = col[cam_idx] >= 0
        if nv:
            Hc_o = w[ov, None, None] * np.einsum("nki,nkj->nij", Jc[ov], Jc[ov])
            gc_o = w[ov, None] * np.einsum("nki,nk->ni", Jc[ov], r[ov])
            Hcc_b = np.zeros((nv, 6, 6))
            np.add.at(Hcc_b, col[cam_idx[ov]], Hc_o)
            gcb = np.zeros((nv, 6))
            np.add.at(gcb, col[cam_idx[ov]], gc_o)
            for c in prior_cams:
                k = col[c]
                rp = prior_res(Rs[c], ts[c], c)
                Jpr = np.zeros((6, 6))
                for j in range(6):
                    d = np.zeros(6)
                    d[j] = 1e-6
                    Jpr[:, j] = (prior_res(_exp(d[:3]) @ Rs[c], ts[c] + d[3:], c) - rp) / 1e-6
                Hcc_b[k] += Jpr.T @ Jpr
                gcb[k] += Jpr.T @ rp
            Hcc = _block_diag_csr(Hcc_b).toarray()
            gc = gcb.ravel()
            Ecp = w[ov, None, None] * np.einsum("nki,nkj->nij", Jc[ov], Jp[ov])  # (m,6,3)
            rows = (6 * col[cam_idx[ov]])[:, None, None] + np.arange(6)[None, :, None] + np.zeros((1, 1, 3), int)
            cols = (3 * pt_idx[ov])[:, None, None] + np.zeros((1, 6, 1), int) + np.arange(3)[None, None, :]
            E = sparse.csr_matrix((Ecp.ravel(), (rows.ravel(), cols.ravel())), shape=(6 * nv, 3 * n_pts))

        # Itérations LM (on augmente lambda jusqu'à baisse du coût)
        improved = False
        while lam < 1e10:
            Hpp_d = Hpp + lam * (np.eye(3) * np.trace(Hpp, axis1=1, axis2=2)[:, None, None] / 3 + 1e-9 * np.eye(3))
            Hpp_inv = np.linalg.inv(Hpp_d)
            if nv:
                Hpp_inv_sp = _block_diag_csr(Hpp_inv)
                EHinv = E @ Hpp_inv_sp
                S = Hcc + lam * np.diag(np.diag(Hcc) + 1e-9) - (EHinv @ E.T).toarray()
                b = gc - EHinv @ gp.ravel()
                dc = np.linalg.solve(S, -b)
                dp = -np.einsum("nij,nj->ni", Hpp_inv, gp + (E.T @ dc).reshape(-1, 3))
            else:
                dc = np.zeros(0)
                dp = -np.einsum("nij,nj->ni", Hpp_inv, gp)
            cand = apply(Rs, ts, X, dc, dp)
            new_cost = total_cost(*cand)
            if new_cost < cost:
                improved = True
                Rs, ts, X = cand
                rel = (cost - new_cost) / max(cost, 1e-12)
                cost = new_cost
                lam = max(lam / 10, 1e-9)
                break
            lam *= 10
        if not improved or rel < 1e-8:
            break

    r1 = reproj(Rs, ts, X)[0]
    T_out = [invert_T(make_T(Rs[c], ts[c])) for c in range(n_cams)]
    err = np.linalg.norm(r1, axis=1)
    return BAResult(T_out, X, rms_before, float(np.sqrt(np.mean(err**2))), err, it)
