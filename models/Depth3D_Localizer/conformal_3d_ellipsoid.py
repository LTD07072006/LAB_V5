from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import numpy as np

try:
    from .anisotropic_3d_filter import ensure_spd, _inv_spd_3x3
except ImportError:
    from anisotropic_3d_filter import ensure_spd, _inv_spd_3x3


def split_conformal_quantile(
    scores: np.ndarray, alpha: float, allow_finite_cap: bool = True
) -> float:
    """Finite-sample split-conformal order statistic."""
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    if values.size < 1:
        raise ValueError("at least one calibration score is required")
    if not np.all(np.isfinite(values)):
        raise ValueError("scores must be finite")
    ordered = np.sort(values)
    n = ordered.size
    k = int(math.ceil((n + 1) * (1.0 - float(alpha))))
    if k > n:
        if not allow_finite_cap:
            return float("inf")
        return float(ordered[-1])
    return float(ordered[k - 1])


def mahalanobis_score(
    err_vec: np.ndarray,
    cov: np.ndarray,
    reg_sigma: float = 0.0,
    min_eig: float = 1e-6,
) -> float:
    e = np.asarray(err_vec, dtype=np.float64).reshape(-1)
    c = np.asarray(cov, dtype=np.float64)
    if c.shape != (e.size, e.size):
        raise ValueError("covariance shape does not match error vector")
    c = ensure_spd(c + float(reg_sigma) ** 2 * np.eye(e.size), min_eig)
    if e.size == 3:
        inv = _inv_spd_3x3(c)
    else:
        inv = np.linalg.inv(c)
    return float(np.sqrt(max(0.0, float(e @ inv @ e))))


def euclidean_score(err_vec: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(err_vec, dtype=np.float64)))


def _spd(cov: np.ndarray, reg_sigma: float = 0.0, min_eig: float = 1e-6) -> np.ndarray:
    a = np.asarray(cov, dtype=np.float64)
    return ensure_spd(a + float(reg_sigma) ** 2 * np.eye(a.shape[0]), min_eig)


def ellipsoid_volume_m3(
    cov_3d: np.ndarray, q_radius: float, reg_sigma: float = 0.0
) -> float:
    c = _spd(cov_3d, reg_sigma)
    return float(
        (4.0 / 3.0)
        * math.pi
        * float(q_radius) ** 3
        * math.sqrt(max(0.0, float(np.linalg.det(c))))
    )


def sphere_volume_m3(radius_m: float) -> float:
    return float((4.0 / 3.0) * math.pi * float(radius_m) ** 3)


def ellipse_area_px2(
    cov_2d: np.ndarray, q_radius: float, reg_sigma: float = 0.0
) -> float:
    c = _spd(cov_2d, reg_sigma)
    return float(
        math.pi * float(q_radius) ** 2 * math.sqrt(max(0.0, float(np.linalg.det(c))))
    )


def disk_area_px2(radius_px: float) -> float:
    return float(math.pi * float(radius_px) ** 2)


@dataclass
class Conformal3DEllipsoid:
    center_m: np.ndarray
    cov_3d_m: np.ndarray
    q_radius: float
    alpha: float
    stratum: str
    semi_axes_m: Tuple[float, float, float]
    volume_m3: float
    anisotropy_ratio: float

    def contains(self, xyz_gt: np.ndarray) -> bool:
        e = np.asarray(xyz_gt, dtype=np.float64).reshape(3) - self.center_m
        return mahalanobis_score(e, self.cov_3d_m) <= self.q_radius

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["center_m"] = self.center_m.tolist()
        d["cov_3d_m"] = self.cov_3d_m.tolist()
        d["semi_axes_m"] = list(self.semi_axes_m)
        return d


def _make_ellipsoid(
    center, cov, q, alpha, stratum, reg_sigma=0.0, min_eig=1e-6
):
    c = _spd(
        np.asarray(cov, dtype=np.float64).reshape(3, 3),
        reg_sigma,
        min_eig,
    )
    vals = np.linalg.eigvalsh(c)[::-1]
    axes = tuple(float(max(0.0, q) * math.sqrt(max(v, min_eig))) for v in vals)
    vol = float(
        (4.0 / 3.0)
        * math.pi
        * q ** 3
        * math.sqrt(max(0.0, float(np.linalg.det(c))))
    )
    return Conformal3DEllipsoid(
        np.asarray(center, dtype=np.float64).reshape(3).copy(),
        c,
        float(q),
        float(alpha),
        str(stratum),
        axes,
        vol,
        float(axes[0] / max(axes[2], 1e-9)),
    )


class SplitConformal3DCalibrator:
    def __init__(self, reg_sigma_m: float = 0.10, min_eig: float = 1e-6):
        self.reg_sigma_m = float(reg_sigma_m)
        self.min_eig = float(min_eig)
        self.alphas = ()
        self.finite_sample_level = {}
        self.q_aniso = {}
        self.q_iso = {}
        self.sorted_aniso = None
        self.sorted_iso = None

    def fit(self, errors_3d, covs_3d, alphas=(0.20, 0.10, 0.05)):
        e = np.asarray(errors_3d, dtype=np.float64)
        c = np.asarray(covs_3d, dtype=np.float64)
        if e.ndim != 2 or e.shape[1] != 3 or c.shape != (e.shape[0], 3, 3):
            raise ValueError("errors_3d must be (n,3), covs_3d must be (n,3,3)")
        self.sorted_aniso = np.sort(
            np.array(
                [
                    mahalanobis_score(x, s, self.reg_sigma_m, self.min_eig)
                    for x, s in zip(e, c)
                ]
            )
        )
        self.sorted_iso = np.sort(np.linalg.norm(e, axis=1))
        self.alphas = tuple(float(a) for a in alphas)
        self.q_aniso = {
            a: split_conformal_quantile(self.sorted_aniso, a) for a in self.alphas
        }
        self.q_iso = {
            a: split_conformal_quantile(self.sorted_iso, a) for a in self.alphas
        }
        n = len(e)
        self.finite_sample_level = {
            a: min(int(math.ceil((n + 1) * (1 - a))), n) / (n + 1)
            for a in self.alphas
        }
        return self

    def _q(self, table, alpha):
        a = float(alpha)
        return float(
            table.get(
                a,
                split_conformal_quantile(
                    self.sorted_aniso if table is self.q_aniso else self.sorted_iso,
                    a,
                ),
            )
        )

    def predict_ellipsoid(self, center_m, cov_3d_m, alpha=0.05):
        return _make_ellipsoid(
            center_m,
            cov_3d_m,
            self._q(self.q_aniso, alpha),
            alpha,
            "global",
            reg_sigma=self.reg_sigma_m,
            min_eig=self.min_eig,
        )

    def predict_isotropic_ball_radius(self, alpha=0.05):
        return self._q(self.q_iso, alpha)

    def evaluate(self, errors_3d, covs_3d, alpha=0.05):
        e, c = np.asarray(errors_3d, float), np.asarray(covs_3d, float)
        qa, qi = self._q(self.q_aniso, alpha), self._q(self.q_iso, alpha)
        av = np.array(
            [ellipsoid_volume_m3(x, qa, self.reg_sigma_m) for x in c]
        )
        iv = sphere_volume_m3(qi)
        sa = np.array(
            [
                mahalanobis_score(x, s, self.reg_sigma_m, self.min_eig)
                for x, s in zip(e, c)
            ]
        )
        si = np.linalg.norm(e, axis=1)
        meanv = float(av.mean())
        medianv = float(np.median(av))

        chi2_radii = {
            0.20: math.sqrt(4.641628),
            0.10: math.sqrt(6.251389),
            0.05: math.sqrt(7.814728),
        }
        parametric_q = chi2_radii.get(float(alpha))
        if parametric_q is None:
            parametric_coverage = None
            parametric_mean_volume = None
            parametric_median_volume = None
        else:
            pv = np.array(
                [
                    ellipsoid_volume_m3(x, parametric_q, self.reg_sigma_m)
                    for x in c
                ]
            )
            parametric_coverage = float(
                100
                * np.mean(
                    [
                        mahalanobis_score(x, s, self.reg_sigma_m, self.min_eig)
                        <= parametric_q
                        for x, s in zip(e, c)
                    ]
                )
            )
            parametric_mean_volume = float(pv.mean())
            parametric_median_volume = float(np.median(pv))

        return {
            "coverage_pct": float(100 * np.mean(sa <= qa)),
            "mean_volume_m3": meanv,
            "median_volume_m3": medianv,
            "iso_coverage_pct": float(100 * np.mean(si <= qi)),
            "iso_volume_m3": iv,
            "volume_reduction_ratio": float(iv / max(meanv, 1e-30)),
            "median_volume_reduction_ratio": float(iv / max(medianv, 1e-30)),
            "q_aniso": qa,
            "q_iso": qi,
            "parametric_q": parametric_q,
            "parametric_coverage_pct": parametric_coverage,
            "parametric_mean_volume_m3": parametric_mean_volume,
            "parametric_median_volume_m3": parametric_median_volume,
        }


class MondrianConformal3DCalibrator(SplitConformal3DCalibrator):
    def __init__(self, reg_sigma_m=0.10, min_eig=1e-6, min_group_size=8):
        super().__init__(reg_sigma_m, min_eig)
        self.min_group_size = int(min_group_size)
        self.group_q = {}
        self.group_counts = {}

    def fit(self, errors_3d, covs_3d, groups, alphas=(0.20, 0.10, 0.05)):
        super().fit(errors_3d, covs_3d, alphas)
        groups = np.asarray(groups).astype(str)
        if len(groups) != len(errors_3d):
            raise ValueError("groups length mismatch")
        scores = np.array(
            [
                mahalanobis_score(x, s, self.reg_sigma_m, self.min_eig)
                for x, s in zip(errors_3d, covs_3d)
            ]
        )
        self.group_q, self.group_counts = {}, {}
        for g in np.unique(groups):
            z = np.sort(scores[groups == g])
            self.group_counts[g] = int(z.size)
            self.group_q[g] = {
                a: (
                    split_conformal_quantile(z, a)
                    if z.size >= self.min_group_size
                    else self.q_aniso[a]
                )
                for a in self.alphas
            }
        return self

    def predict_ellipsoid(self, center_m, cov_3d_m, group, alpha=0.05):
        q = self.group_q.get(str(group), {}).get(
            float(alpha),
            self.q_aniso.get(
                float(alpha), split_conformal_quantile(self.sorted_aniso, alpha)
            ),
        )
        return _make_ellipsoid(
            center_m,
            cov_3d_m,
            q,
            alpha,
            str(group),
            reg_sigma=self.reg_sigma_m,
            min_eig=self.min_eig,
        )

    def evaluate(self, errors_3d, covs_3d, groups, alpha=0.05):
        groups = np.asarray(groups).astype(str)
        e = np.asarray(errors_3d, float)
        c = np.asarray(covs_3d, float)
        out = super().evaluate(e, c, alpha)
        scores = np.array(
            [
                mahalanobis_score(x, s, self.reg_sigma_m, self.min_eig)
                for x, s in zip(e, c)
            ]
        )
        sample_q = np.array(
            [
                self.group_q.get(g, {}).get(float(alpha), out["q_aniso"])
                for g in groups
            ]
        )
        mondrian_volumes = np.array(
            [
                ellipsoid_volume_m3(s, q, self.reg_sigma_m)
                for s, q in zip(c, sample_q)
            ]
        )
        out["mondrian_coverage_pct"] = float(
            100 * np.mean(scores <= sample_q)
        )
        out["mondrian_mean_volume_m3"] = float(mondrian_volumes.mean())
        out["mondrian_median_volume_m3"] = float(np.median(mondrian_volumes))
        out["mondrian_volume_reduction_ratio"] = float(
            out["iso_volume_m3"]
            / max(out["mondrian_mean_volume_m3"], 1e-30)
        )
        out["mondrian_median_volume_reduction_ratio"] = float(
            out["iso_volume_m3"]
            / max(out["mondrian_median_volume_m3"], 1e-30)
        )

        out["per_group"] = {}
        for g in np.unique(groups):
            mask = groups == g
            q = self.group_q.get(g, {}).get(float(alpha), out["q_aniso"])
            vols = np.array(
                [
                    ellipsoid_volume_m3(cov, q, self.reg_sigma_m)
                    for cov in c[mask]
                ]
            )
            out["per_group"][g] = {
                "count": int(np.sum(mask)),
                "coverage_pct": float(100 * np.mean(scores[mask] <= q)),
                "mean_volume_m3": float(vols.mean()),
                "median_volume_m3": float(np.median(vols)),
                "q_aniso": float(q),
            }
        return out

    def save_json(self, path):
        data = {
            "reg_sigma_m": self.reg_sigma_m,
            "min_eig": self.min_eig,
            "min_group_size": self.min_group_size,
            "alphas": list(self.alphas),
            "q_aniso": self.q_aniso,
            "q_iso": self.q_iso,
            "group_q": self.group_q,
            "group_counts": self.group_counts,
            "sorted_aniso": self.sorted_aniso.tolist(),
            "sorted_iso": self.sorted_iso.tolist(),
        }
        Path(path).write_text(json.dumps(data, indent=2))

    @classmethod
    def load_json(cls, path):
        d = json.loads(Path(path).read_text())
        x = cls(d["reg_sigma_m"], d["min_eig"], d["min_group_size"])
        x.alphas = tuple(d["alphas"])
        x.q_aniso = {float(k): v for k, v in d["q_aniso"].items()}
        x.q_iso = {float(k): v for k, v in d["q_iso"].items()}
        x.group_q = {
            k: {float(a): q for a, q in v.items()}
            for k, v in d["group_q"].items()
        }
        x.group_counts = d["group_counts"]
        x.sorted_aniso = np.array(d["sorted_aniso"])
        x.sorted_iso = np.array(d["sorted_iso"])
        return x


class AdaptiveConformal3DController:
    def __init__(
        self,
        cal_scores,
        target_alpha=0.05,
        gamma=0.05,
        alpha_min=0.005,
        alpha_max=0.50,
    ):
        self.cal_scores = np.sort(np.asarray(cal_scores, float).reshape(-1))
        if not self.cal_scores.size:
            raise ValueError("cal_scores must be nonempty")
        self.target_alpha, self.gamma = float(target_alpha), float(gamma)
        self.alpha_min, self.alpha_max = float(alpha_min), float(alpha_max)
        self.alpha_t = self.target_alpha

    def current_q(self):
        return split_conformal_quantile(self.cal_scores, self.alpha_t)

    def step(self, score_t):
        before, q = self.alpha_t, self.current_q()
        covered = bool(float(score_t) <= q)
        self.alpha_t = float(
            np.clip(
                self.alpha_t
                + self.gamma
                * (self.target_alpha - (0.0 if covered else 1.0)),
                self.alpha_min,
                self.alpha_max,
            )
        )
        return {
            "q_t": q,
            "alpha_t": before,
            "alpha_next": self.alpha_t,
            "covered": covered,
            "score_t": float(score_t),
        }


class SplitConformal2DCalibrator:
    def __init__(self, reg_sigma_px=0.0, min_eig=1e-6):
        self.reg_sigma_px, self.min_eig = float(reg_sigma_px), float(min_eig)

    def fit(self, errors_2d, covs_2d, alphas=(0.20, 0.10, 0.05)):
        e, c = np.asarray(errors_2d, float), np.asarray(covs_2d, float)
        self.alphas = tuple(float(a) for a in alphas)
        self.sorted_aniso = np.sort(
            [
                mahalanobis_score(x, s, self.reg_sigma_px, self.min_eig)
                for x, s in zip(e, c)
            ]
        )
        self.sorted_iso = np.sort(np.linalg.norm(e, axis=1))
        self.q_aniso = {
            a: split_conformal_quantile(self.sorted_aniso, a) for a in self.alphas
        }
        self.q_iso = {
            a: split_conformal_quantile(self.sorted_iso, a) for a in self.alphas
        }
        return self

    def predict_ellipse(self, center_px, cov_2d, alpha=0.05):
        c = _spd(cov_2d, self.reg_sigma_px, self.min_eig)
        q = self.q_aniso.get(
            float(alpha), split_conformal_quantile(self.sorted_aniso, alpha)
        )
        vals = np.linalg.eigvalsh(c)[::-1]
        return {
            "center_px": np.asarray(center_px, float).reshape(2),
            "cov_2d": c,
            "q_radius": q,
            "semi_axes_px": tuple(float(q * math.sqrt(v)) for v in vals),
            "area_px2": ellipse_area_px2(c, q),
        }

    def predict_isotropic_disk_radius(self, alpha=0.05):
        return float(
            self.q_iso.get(
                float(alpha), split_conformal_quantile(self.sorted_iso, alpha)
            )
        )

    def evaluate(self, errors_2d, covs_2d, alpha=0.05):
        e, c = np.asarray(errors_2d, float), np.asarray(covs_2d, float)
        qa = self.q_aniso.get(
            float(alpha), split_conformal_quantile(self.sorted_aniso, alpha)
        )
        qi = self.predict_isotropic_disk_radius(alpha)
        av = np.array(
            [ellipse_area_px2(x, qa, self.reg_sigma_px) for x in c]
        )
        mean_area = float(av.mean())
        median_area = float(np.median(av))
        iso_area = disk_area_px2(qi)

        parametric_radii = {
            0.20: math.sqrt(3.218876),
            0.10: math.sqrt(4.605170),
            0.05: math.sqrt(5.991465),
        }
        parametric_q = parametric_radii.get(float(alpha))
        if parametric_q is None:
            parametric_coverage = None
            parametric_mean_area = None
        else:
            pav = np.array(
                [
                    ellipse_area_px2(x, parametric_q, self.reg_sigma_px)
                    for x in c
                ]
            )
            parametric_coverage = float(
                100
                * np.mean(
                    [
                        mahalanobis_score(
                            x, s, self.reg_sigma_px, self.min_eig
                        )
                        <= parametric_q
                        for x, s in zip(e, c)
                    ]
                )
            )
            parametric_mean_area = float(pav.mean())

        return {
            "coverage_pct": float(
                100
                * np.mean(
                    [
                        mahalanobis_score(
                            x, s, self.reg_sigma_px, self.min_eig
                        )
                        <= qa
                        for x, s in zip(e, c)
                    ]
                )
            ),
            "mean_area_px2": mean_area,
            "median_area_px2": median_area,
            "iso_coverage_pct": float(
                100 * np.mean(np.linalg.norm(e, axis=1) <= qi)
            ),
            "iso_area_px2": iso_area,
            "area_reduction_ratio": float(
                iso_area / max(mean_area, 1e-30)
            ),
            "median_area_reduction_ratio": float(
                iso_area / max(median_area, 1e-30)
            ),
            "parametric_chi2_2_radius": math.sqrt(5.991),
            "parametric_coverage_pct": parametric_coverage,
            "parametric_mean_area_px2": parametric_mean_area,
            "q_aniso": float(qa),
            "q_iso": float(qi),
        }