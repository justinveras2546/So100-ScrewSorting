"""SLAM visuel monoculaire : ORB, initialisation à deux vues, suivi PnP, keyframes, BA.

Les poses a priori (T_prior, typiquement FK @ T_gripper_cam) sont optionnelles :
- avec a priori : initialisation par triangulation entre poses connues (échelle métrique,
  repère base), recherche guidée des correspondances, ancrage du BA ;
- sans a priori : initialisation par matrice essentielle (échelle arbitraire).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, fields
from typing import Any

import cv2
import numpy as np

from sorting.geometry.transforms import T_to_rvec_tvec, invert_T, make_T, rvec_tvec_to_T
from sorting.vision.mapping import projection_matrix, triangulate
from sorting.vision.slam.ba import bundle_adjust
from sorting.vision.slam.map import Keyframe, VisualMap

log = logging.getLogger(__name__)


@dataclass
class SlamConfig:
    """Paramètres du SLAM (voir config/slam.yaml)."""

    n_features: int = 2000
    n_levels: int = 4  # niveaux de pyramide ORB : peu de niveaux = points mieux localisés
    ratio: float = 0.8
    search_radius_px: float = 60.0
    pnp_reproj_px: float = 3.0
    min_tracked: int = 30
    min_init_matches: int = 80
    kf_min_translation: float = 0.03  # m (ou unités carte sans a priori)
    kf_min_rotation_deg: float = 8.0
    kf_min_tracked_ratio: float = 0.5
    min_parallax_deg: float = 1.0
    max_reproj_px: float = 2.0
    ba_every: int = 5  # BA local toutes les N keyframes (0 = jamais)
    ba_window: int = 6
    prior_sigma_t: float = 0.01
    prior_sigma_r_deg: float = 2.0

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "SlamConfig":
        names = {f.name for f in fields(cls)}
        unknown = set(d or {}) - names
        if unknown:
            raise KeyError(f"Paramètres SLAM inconnus : {unknown}")
        return cls(**(d or {}))


@dataclass
class TrackResult:
    """Résultat du traitement d'une image."""

    T_world_cam: np.ndarray | None
    source: str  # "visual", "prior", "init", "lost"
    n_inliers: int = 0
    is_keyframe: bool = False
    # inliers PnP : (indices features image, indices points carte)
    matches: tuple[np.ndarray, np.ndarray] | None = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        return self.source in ("visual", "init")


@dataclass
class _Frame:
    pts: np.ndarray  # Nx2 non distordus
    des: np.ndarray
    colors: np.ndarray
    size: tuple[int, int]


def _rotation_deg(Ta: np.ndarray, Tb: np.ndarray) -> float:
    R = Ta[:3, :3].T @ Tb[:3, :3]
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


class VisualSlam:
    """SLAM visuel sur la carte `vmap` (nouvelle carte si None)."""

    def __init__(self, K: np.ndarray, dist: np.ndarray | None = None, cfg: SlamConfig | None = None, vmap: VisualMap | None = None):
        self.K = np.asarray(K, float)
        self.dist = None if dist is None or not np.any(dist) else np.asarray(dist, float)
        self.cfg = cfg or SlamConfig()
        self.map = vmap or VisualMap(self.K)
        self.orb = cv2.ORB_create(self.cfg.n_features, nlevels=self.cfg.n_levels)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.last_pose: np.ndarray | None = self.map.keyframes[-1].T_world_cam if self.map.keyframes else None
        self._last_kf_tracked = 0

    @property
    def initialized(self) -> bool:
        return len(self.map) > 0

    # --- entrée principale ---
    def process(self, img: np.ndarray, T_prior: np.ndarray | None = None, mapping: bool = True) -> TrackResult:
        """Traite une image : renvoie la pose caméra dans le repère monde.

        mapping=False : localisation seule (la carte n'est pas modifiée).
        """
        frame = self._extract(img)
        if not self.initialized:
            if not mapping:
                return TrackResult(T_prior, "prior" if T_prior is not None else "lost")
            return self._initialize(frame, T_prior)

        res = self._track(frame, T_prior)
        if mapping and res.T_world_cam is not None and self._need_keyframe(res):
            self._add_keyframe(frame, res, T_prior)
            res.is_keyframe = True
            if self.cfg.ba_every and len(self.map.keyframes) % self.cfg.ba_every == 0:
                self.optimize(window=self.cfg.ba_window)
                res.T_world_cam = self.map.keyframes[-1].T_world_cam.copy()
        if res.T_world_cam is not None:
            self.last_pose = res.T_world_cam
        return res

    def optimize(self, window: int | None = None, max_iter: int = 30) -> float:
        """Bundle adjustment sur les `window` dernières keyframes (toutes si None). Renvoie le RMS (px)."""
        kfs = self.map.keyframes
        if len(kfs) < 2 or len(self.map) == 0:
            return 0.0
        self.align_to_priors()
        var = set(range(max(0, len(kfs) - window) if window else 0, len(kfs)))
        pts_in = np.zeros(len(self.map), bool)
        for i in var:
            ids = kfs[i].point_ids
            pts_in[ids[ids >= 0]] = True
        # keyframes concernées : variables + fixes observant les mêmes points
        used = [i for i, kf in enumerate(kfs) if i in var or np.any(pts_in[kf.point_ids[kf.point_ids >= 0]])]
        fixed = {k for k, i in enumerate(used) if i not in var}
        if not self.map.has_priors and not fixed:
            fixed = {0}  # jauge : première keyframe fixe
        pt_ids = np.flatnonzero(pts_in)
        remap = np.full(len(self.map), -1)
        remap[pt_ids] = np.arange(len(pt_ids))
        cam_idx, pt_idx, uv, kf_feat = [], [], [], []
        for k, i in enumerate(used):
            kf = kfs[i]
            sel = np.flatnonzero((kf.point_ids >= 0) & pts_in[np.maximum(kf.point_ids, 0)])
            cam_idx.append(np.full(len(sel), k))
            pt_idx.append(remap[kf.point_ids[sel]])
            uv.append(kf.pts[sel])
            kf_feat += [(i, j) for j in sel]
        res = bundle_adjust(
            self.K, [kfs[i].T_world_cam for i in used], self.map.points[pt_ids],
            np.concatenate(cam_idx), np.concatenate(pt_idx), np.vstack(uv), fixed=fixed,
            priors=[kfs[i].T_prior for i in used], prior_sigma_t=self.cfg.prior_sigma_t,
            prior_sigma_r_deg=self.cfg.prior_sigma_r_deg, max_iter=max_iter,
        )
        for k, i in enumerate(used):
            kfs[i].T_world_cam = res.T_world_cams[k]
        self.map.points[pt_ids] = res.points
        # rejet des observations aberrantes puis des points orphelins
        for (i, j), err in zip(kf_feat, res.residuals_px):
            if err > 3 * self.cfg.max_reproj_px:
                kfs[i].point_ids[j] = -1
        self.map.remove_points(self.map.n_observations() == 0)
        self.align_to_priors()  # le BA (a priori = mesures) réintroduit la dilution d'échelle
        log.debug("BA %d kf, %d pts : %.2f -> %.2f px", len(used), len(pt_ids), res.rms_before, res.rms_after)
        return res.rms_after

    def align_to_priors(self) -> bool:
        """Recale toute la carte (similitude : échelle, rotation, translation) sur les poses a priori.

        Umeyama entre centres visuels et centres a priori des keyframes ; nécessite >= 3 centres
        non alignés. Corrige l'échelle mal fixée par la première paire de vues, ce que le BA
        (solveur creux) ne rattrape que très lentement.
        """
        kfs = [kf for kf in self.map.keyframes if kf.T_prior is not None]
        if len(kfs) < 3:
            return False
        src = np.array([kf.T_world_cam[:3, 3] for kf in kfs])
        dst = np.array([kf.T_prior[:3, 3] for kf in kfs])
        mu_s, mu_d = src.mean(0), dst.mean(0)
        S, D = src - mu_s, dst - mu_d
        if np.sum(S**2) < 1e-18 or np.sum(D**2) < 1e-12:
            return False
        s0 = float(np.sqrt(np.sum(D**2) / np.sum(S**2)))  # ordre de grandeur, pour pondérer
        # Rotation : termes positions (1/σt²) + orientations a priori (1/σr²), résolus par SVD
        w_t = s0 / self.cfg.prior_sigma_t**2
        w_r = 1.0 / np.radians(self.cfg.prior_sigma_r_deg) ** 2
        M = w_t * D.T @ S + w_r * sum(kf.T_prior[:3, :3] @ kf.T_world_cam[:3, :3].T for kf in kfs)
        U, _, Vt = np.linalg.svd(M)
        R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        # Échelle par régression inverse (visuel ~ a * R^T * FK) : la pose réelle vaut FK + erreur
        # indépendante de la FK, donc régresser FK sur le visuel sous-estimerait l'échelle (dilution).
        a = float(np.sum(S * (D @ R)) / np.sum(D**2))
        if a <= 0:
            return False
        s = 1.0 / a
        t = mu_d - s * R @ mu_s
        for kf in self.map.keyframes:
            kf.T_world_cam = make_T(R @ kf.T_world_cam[:3, :3], s * R @ kf.T_world_cam[:3, 3] + t)
        self.map.points = s * self.map.points @ R.T + t
        if self.last_pose is not None:
            self.last_pose = make_T(R @ self.last_pose[:3, :3], s * R @ self.last_pose[:3, 3] + t)
        return True

    # --- étapes internes ---
    def _extract(self, img: np.ndarray) -> _Frame:
        gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        kps, des = self.orb.detectAndCompute(gray, None)
        if des is None:
            return _Frame(np.empty((0, 2)), np.empty((0, 32), np.uint8), np.empty((0, 3), np.uint8), gray.shape[::-1])
        raw = np.float64([k.pt for k in kps])
        pts = raw if self.dist is None else cv2.undistortPoints(raw.reshape(-1, 1, 2), self.K, self.dist, P=self.K).reshape(-1, 2)
        color_img = img if img.ndim == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        ij = np.clip(raw.astype(int), 0, [gray.shape[1] - 1, gray.shape[0] - 1])
        return _Frame(pts, des, color_img[ij[:, 1], ij[:, 0]], gray.shape[::-1])

    def _match(self, des_a: np.ndarray, des_b: np.ndarray) -> list[tuple[int, int]]:
        """Correspondances a->b par ratio test, uniques côté b."""
        if len(des_a) < 2 or len(des_b) < 2:
            return []
        best: dict[int, tuple[int, float]] = {}
        for p in self.matcher.knnMatch(des_a, des_b, k=2):
            if len(p) == 2 and p[0].distance < self.cfg.ratio * p[1].distance:
                m = p[0]
                if m.trainIdx not in best or m.distance < best[m.trainIdx][1]:
                    best[m.trainIdx] = (m.queryIdx, m.distance)
        return [(q, t) for t, (q, _) in best.items()]

    def _new_keyframe(self, frame: _Frame, T: np.ndarray, T_prior) -> Keyframe:
        kf = Keyframe(len(self.map.keyframes), T.copy(), frame.pts, frame.des, np.full(len(frame.pts), -1),
                      None if T_prior is None else np.asarray(T_prior, float).copy())
        self.map.keyframes.append(kf)
        return kf

    def _initialize(self, frame: _Frame, T_prior) -> TrackResult:
        if not self.map.keyframes:
            T0 = np.eye(4) if T_prior is None else np.asarray(T_prior, float)
            self._new_keyframe(frame, T0, T_prior)
            self.last_pose = T0
            return TrackResult(T0, "init", is_keyframe=True)
        kf0 = self.map.keyframes[0]
        matches = self._match(kf0.des, frame.des)
        if len(matches) < self.cfg.min_init_matches:
            log.debug("init : %d correspondances", len(matches))
            return TrackResult(T_prior, "prior" if T_prior is not None else "lost")
        i0, i1 = np.array(matches).T
        p0, p1 = kf0.pts[i0], frame.pts[i1]
        # Pose relative purement visuelle ; les a priori ne donnent que l'échelle (et le repère via kf0)
        scale = 1.0
        if T_prior is not None and kf0.T_prior is not None:
            scale = float(np.linalg.norm(np.asarray(T_prior)[:3, 3] - kf0.T_prior[:3, 3]))
            if scale < self.cfg.kf_min_translation:
                return TrackResult(np.asarray(T_prior, float), "prior")
        T_c1_c0 = self._two_view_pose(p0, p1)
        if T_c1_c0 is None:
            return TrackResult(T_prior, "prior" if T_prior is not None else "lost")
        T_c1_c0[:3, 3] *= scale
        T1 = kf0.T_world_cam @ invert_T(T_c1_c0)
        X, good = self._triangulate(kf0.T_world_cam, T1, p0, p1)
        if good.sum() < self.cfg.min_tracked:
            log.debug("init : %d points triangulés valides", good.sum())
            return TrackResult(T_prior, "prior" if T_prior is not None else "lost")
        kf1 = self._new_keyframe(frame, T1, T_prior)
        ids = self.map.add_points(X[good], frame.des[i1[good]], frame.colors[i1[good]])
        kf0.point_ids[i0[good]] = ids
        kf1.point_ids[i1[good]] = ids
        self._last_kf_tracked = int(good.sum())
        if self.map.has_priors:
            self.optimize()
        log.info("SLAM initialisé : %d points", len(self.map))
        return TrackResult(self.map.keyframes[-1].T_world_cam.copy(), "init", int(good.sum()), True)

    def _two_view_pose(self, p0: np.ndarray, p1: np.ndarray) -> np.ndarray | None:
        """T_cam1_cam0 (baseline unitaire) : meilleur candidat entre matrice essentielle et homographie.

        Le bureau étant quasi plan, E seule est ambiguë ; comme ORB-SLAM, on teste aussi les
        solutions de décomposition de H et on garde celle qui triangule le plus de points valides.
        """
        cands = []
        E, mask = cv2.findEssentialMat(p0, p1, self.K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        if E is not None:
            for k in range(0, E.shape[0] - 2, 3):
                _, R, t, _ = cv2.recoverPose(E[k:k + 3], p0, p1, self.K, mask=mask.copy())
                cands.append((R, t.ravel()))
        H, _ = cv2.findHomography(p0, p1, cv2.RANSAC, 2.0)
        if H is not None:
            _, Rs, ts, _ = cv2.decomposeHomographyMat(H, self.K)
            cands += [(R, t.ravel()) for R, t in zip(Rs, ts)]
        best, best_n = None, 0
        for R, t in cands:
            if np.linalg.norm(t) < 1e-9:
                continue
            T = make_T(R, t / np.linalg.norm(t))
            n = int(self._triangulate(np.eye(4), invert_T(T), p0, p1)[1].sum())
            if n > best_n:
                best, best_n = T, n
        if best_n < self.cfg.min_tracked:
            log.debug("init : %d points triangulés valides", best_n)
            return None
        return best

    def _track(self, frame: _Frame, T_prior) -> TrackResult:
        guess = np.asarray(T_prior, float) if T_prior is not None else self.last_pose
        matches = self._match_map(frame, guess) if guess is not None else []
        if len(matches) < self.cfg.min_tracked:
            matches = self._match_map(frame, None)
        if len(matches) >= self.cfg.min_tracked:
            fi, pi = np.array(matches).T
            obj = self.map.points[pi].astype(np.float64)
            img = frame.pts[fi].astype(np.float64)
            kw = {}
            if guess is not None:
                rvec, tvec = T_to_rvec_tvec(invert_T(guess))
                kw = dict(rvec=rvec, tvec=tvec, useExtrinsicGuess=True)
            ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, self.K, None, reprojectionError=self.cfg.pnp_reproj_px,
                                                     iterationsCount=200, confidence=0.999, **kw)
            if ok and inl is not None and len(inl) >= self.cfg.min_tracked:
                inl = inl.ravel()
                rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], self.K, None, rvec, tvec)
                T = invert_T(rvec_tvec_to_T(rvec, tvec))
                return TrackResult(T, "visual", len(inl), matches=(fi[inl], pi[inl]))
        if T_prior is not None:
            return TrackResult(np.asarray(T_prior, float), "prior")
        return TrackResult(None, "lost")

    def _match_map(self, frame: _Frame, T_guess: np.ndarray | None) -> list[tuple[int, int]]:
        """Frame -> points carte ; guidé par projection si une pose estimée est donnée."""
        cand = np.arange(len(self.map))
        proj = None
        if T_guess is not None:
            Xc = (self.map.points - T_guess[:3, 3]) @ T_guess[:3, :3]
            front = Xc[:, 2] > 1e-3
            uv = np.full((len(Xc), 2), -1e9)
            uv[front] = (Xc[front, :2] / Xc[front, 2:]) * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2]
            r = self.cfg.search_radius_px
            w, h = frame.size
            inside = front & (uv[:, 0] > -r) & (uv[:, 0] < w + r) & (uv[:, 1] > -r) & (uv[:, 1] < h + r)
            cand, proj = cand[inside], uv[inside]
        pairs = self._match(frame.des, self.map.descriptors[cand])
        if proj is not None:
            pairs = [(f, c) for f, c in pairs if np.linalg.norm(frame.pts[f] - proj[c]) < self.cfg.search_radius_px]
        return [(f, int(cand[c])) for f, c in pairs]

    def _need_keyframe(self, res: TrackResult) -> bool:
        last = self.map.keyframes[-1].T_world_cam
        T = res.T_world_cam
        if np.linalg.norm(T[:3, 3] - last[:3, 3]) > self.cfg.kf_min_translation:
            return True
        if _rotation_deg(last, T) > self.cfg.kf_min_rotation_deg:
            return True
        return res.source == "visual" and res.n_inliers < self.cfg.kf_min_tracked_ratio * self._last_kf_tracked

    def _add_keyframe(self, frame: _Frame, res: TrackResult, T_prior) -> None:
        prev = self.map.keyframes[-1]
        kf = self._new_keyframe(frame, res.T_world_cam, T_prior)
        if res.matches is not None:
            fi, pi = res.matches
            kf.point_ids[fi] = pi
        # nouveaux points : correspondances libres avec la keyframe précédente
        free_prev = np.flatnonzero(prev.point_ids < 0)
        free_cur = np.flatnonzero(kf.point_ids < 0)
        pairs = self._match(prev.des[free_prev], frame.des[free_cur])
        n_new = 0
        if pairs:
            a, b = np.array(pairs).T
            ia, ib = free_prev[a], free_cur[b]
            X, good = self._triangulate(prev.T_world_cam, kf.T_world_cam, prev.pts[ia], kf.pts[ib])
            if good.any():
                ids = self.map.add_points(X[good], frame.des[ib[good]], frame.colors[ib[good]])
                prev.point_ids[ia[good]] = ids
                kf.point_ids[ib[good]] = ids
                n_new = int(good.sum())
        self._last_kf_tracked = int((kf.point_ids >= 0).sum())
        log.debug("keyframe %d : %d suivis, %d nouveaux points", kf.id, self._last_kf_tracked, n_new)

    def _triangulate(self, T_w_c0, T_w_c1, p0, p1) -> tuple[np.ndarray, np.ndarray]:
        """Triangule et filtre (profondeur, parallaxe, reprojection)."""
        T_c0_w, T_c1_w = invert_T(T_w_c0), invert_T(T_w_c1)
        X = triangulate(projection_matrix(self.K, T_c0_w), projection_matrix(self.K, T_c1_w), p0, p1)
        good = np.ones(len(X), bool)
        for T_cw, p in ((T_c0_w, p0), (T_c1_w, p1)):
            Xc = X @ T_cw[:3, :3].T + T_cw[:3, 3]
            good &= Xc[:, 2] > 1e-3
            uv = (Xc[:, :2] / np.where(Xc[:, 2:] > 1e-9, Xc[:, 2:], 1e-9)) * [self.K[0, 0], self.K[1, 1]] + self.K[:2, 2]
            good &= np.linalg.norm(uv - p, axis=1) < self.cfg.max_reproj_px
        r0 = X - T_w_c0[:3, 3]
        r1 = X - T_w_c1[:3, 3]
        cos = np.sum(r0 * r1, axis=1) / (np.linalg.norm(r0, axis=1) * np.linalg.norm(r1, axis=1) + 1e-12)
        good &= np.degrees(np.arccos(np.clip(cos, -1, 1))) > self.cfg.min_parallax_deg
        return X, good


__all__ = ["SlamConfig", "TrackResult", "VisualSlam"]
