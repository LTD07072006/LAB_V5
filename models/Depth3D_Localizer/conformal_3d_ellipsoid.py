from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    from .anisotropic_3d_filter import _EYE3, ensure_spd, _inv_spd_3x3
except ImportError:
    from anisotropic_3d_filter import _EYE3, ensure_spd, _inv_spd_3x3


DEFAULT_CONFORMAL_V2_PATH = (
    Path(__file__).parent / "weights" / "mondrian_conformal_3d_v2.json"
)
DEFAULT_CONFORMAL_CALIBRATOR_PATH = DEFAULT_CONFORMAL_V2_PATH
DEFAULT_CONFORMAL_FULLSTACK_PATH = DEFAULT_CONFORMAL_V2_PATH
DEFAULT_REG_SIGMA_M = 0.015
SMALL_SAMPLE_ELEV_N = 60

_CHI2_3_EXACT = {
    0.20: 4.64162767608745,
    0.10: 6.251388631170325,
    0.05: 7.814727903251179,
    0.01: 11.344866730144373,
}


def chi2_3d_radius(alpha: float) -> float:
    """Parametric 3-DOF chi-squared Mahalanobis radius sqrt(chi2.ppf(1 - alpha, 3))."""
    a = float(alpha)
    if a in _CHI2_3_EXACT:
        return math.sqrt(_CHI2_3_EXACT[a])
    try:
        from scipy.stats import chi2

        return float(math.sqrt(float(chi2.ppf(1.0 - a, 3))))
    except Exception:
        from statistics import NormalDist

        z = NormalDist().inv_cdf(1.0 - a)
        val = 3.0 * max(0.0, 1.0 - 2.0 / 9.0 + z * math.sqrt(2.0 / 9.0)) ** 3
        return float(math.sqrt(val))


def chi2_2d_radius(alpha: float) -> float:
    """Parametric 2-DOF chi-squared Mahalanobis radius sqrt(-2 * ln(alpha))."""
    a = float(alpha)
    if not 0.0 < a < 1.0:
        raise ValueError("alpha must lie strictly between 0 and 1")
    return float(math.sqrt(-2.0 * math.log(a)))


def classify_conformal_stratum(
    source: str,
    z_elev_m: float = 0.0,
    prior_confidence: Optional[float] = None,
    elev_prob: Optional[float] = None,
) -> str:
    """Map observable Layer 3 diagnostics into 3-stratum Mondrian bins:
    'floor' | 'elev_fused' | 'elev_direct_or_lowconf'.
    """
    src = str(source or "")
    is_elev = (float(z_elev_m) >= 0.05) or ("elev" in src) or (src == "depth_fallback")
    if not is_elev:
        return "floor"
    if src in ("elev_plane_fused", "elev_static_prior"):
        if prior_confidence is not None and float(prior_confidence) < 0.40:
            return "elev_direct_or_lowconf"
        if elev_prob is not None and float(elev_prob) < 0.65:
            return "elev_direct_or_lowconf"
        return "elev_fused"
    return "elev_direct_or_lowconf"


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
    reg2 = float(reg_sigma) ** 2
    if reg2 > 0.0:
        eye = _EYE3 if e.size == 3 else np.eye(e.size, dtype=np.float64)
        c = ensure_spd(c + reg2 * eye, min_eig)
    else:
        c = ensure_spd(c, min_eig)
    if e.size == 3:
        inv = _inv_spd_3x3(c)
    else:
        inv = np.linalg.inv(c)
    return float(math.sqrt(max(0.0, float(e @ inv @ e))))


def euclidean_score(err_vec: np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(err_vec, dtype=np.float64)))


def _spd(cov: np.ndarray, reg_sigma: float = 0.0, min_eig: float = 1e-6) -> np.ndarray:
    a = np.asarray(cov, dtype=np.float64)
    reg2 = float(reg_sigma) ** 2
    if reg2 > 0.0:
        eye = _EYE3 if a.shape == (3, 3) else np.eye(a.shape[0], dtype=np.float64)
        return ensure_spd(a + reg2 * eye, min_eig)
    return ensure_spd(a, min_eig)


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
    vals = np.linalg.eigvalsh(c)
    v2 = max(float(vals[2]), float(min_eig))
    v1 = max(float(vals[1]), float(min_eig))
    v0 = max(float(vals[0]), float(min_eig))
    q_f = float(q)
    q_pos = max(0.0, q_f)
    axes = (q_pos * math.sqrt(v2), q_pos * math.sqrt(v1), q_pos * math.sqrt(v0))
    vol = (4.0 / 3.0) * math.pi * (q_f ** 3) * math.sqrt(v2 * v1 * v0)
    return Conformal3DEllipsoid(
        np.asarray(center, dtype=np.float64).reshape(3).copy(),
        c,
        q_f,
        float(alpha),
        str(stratum),
        axes,
        float(vol),
        float(axes[0] / max(axes[2], 1e-9)),
    )


class SplitConformal3DCalibrator:
    def __init__(
        self, reg_sigma_m: float = DEFAULT_REG_SIGMA_M, min_eig: float = 1e-6
    ):
        self.reg_sigma_m = float(reg_sigma_m)
        self.min_eig = float(min_eig)
        self.alphas = ()
        self.finite_sample_level = {}
        self.q_aniso = {}
        self.q_iso = {}
        self.sorted_aniso = None
        self.sorted_iso = None

    def _fit_with_scores(self, errors_3d, covs_3d, alphas=(0.20, 0.10, 0.05)):
        e = np.asarray(errors_3d, dtype=np.float64)
        c = np.asarray(covs_3d, dtype=np.float64)
        if e.ndim != 2 or e.shape[1] != 3 or c.shape != (e.shape[0], 3, 3):
            raise ValueError("errors_3d must be (n,3), covs_3d must be (n,3,3)")
        aniso_scores = np.array(
            [
                mahalanobis_score(x, s, self.reg_sigma_m, self.min_eig)
                for x, s in zip(e, c)
            ],
            dtype=np.float64,
        )
        self.sorted_aniso = np.sort(aniso_scores)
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
        return aniso_scores

    def fit(self, errors_3d, covs_3d, alphas=(0.20, 0.10, 0.05)):
        self._fit_with_scores(errors_3d, covs_3d, alphas)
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

    def _evaluate_with_scores(self, errors_3d, covs_3d, alpha=0.05):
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

        a_f = float(alpha)
        if a_f in _CHI2_3_EXACT:
            parametric_q = math.sqrt(_CHI2_3_EXACT[a_f])
            pv = np.array(
                [
                    ellipsoid_volume_m3(x, parametric_q, self.reg_sigma_m)
                    for x in c
                ]
            )
            parametric_coverage = float(100 * np.mean(sa <= parametric_q))
            parametric_mean_volume = float(pv.mean())
            parametric_median_volume = float(np.median(pv))
        else:
            parametric_q = None
            parametric_coverage = None
            parametric_mean_volume = None
            parametric_median_volume = None

        out = {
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
        return out, sa

    def evaluate(self, errors_3d, covs_3d, alpha=0.05):
        out, _ = self._evaluate_with_scores(errors_3d, covs_3d, alpha)
        return out


class MondrianConformal3DCalibrator(SplitConformal3DCalibrator):
    def __init__(
        self,
        reg_sigma_m: float = DEFAULT_REG_SIGMA_M,
        min_eig: float = 1e-6,
        min_group_size: int = 8,
        small_sample_elev_n: int = SMALL_SAMPLE_ELEV_N,
        floor_chi2_2d_safeguard: bool = True,
    ):
        super().__init__(reg_sigma_m, min_eig)
        self.min_group_size = int(min_group_size)
        self.small_sample_elev_n = int(small_sample_elev_n)
        self.floor_chi2_2d_safeguard = bool(floor_chi2_2d_safeguard)
        self.group_q = {}
        self.group_counts = {}

    @staticmethod
    def _is_elevated_stratum(group: str) -> bool:
        g = str(group).lower()
        return g != "floor" and (
            g.startswith("elev") or "elev" in g or g == "depth_fallback"
        )

    def _resolve_group(self, group: str) -> Optional[str]:
        """Resolve 2-stratum ('floor'/'elevated') and 3-stratum
        ('floor'/'elev_fused'/'elev_direct_or_lowconf') keys seamlessly."""
        g = str(group)
        if g in self.group_q:
            return g
        if self._is_elevated_stratum(g):
            # 3-stratum query against legacy 2-stratum JSON
            if "elevated" in self.group_q:
                return "elevated"
            # Legacy 'elevated' query against 3-stratum JSON: prefer conservative stratum
            if "elev_direct_or_lowconf" in self.group_q:
                return "elev_direct_or_lowconf"
            if "elev_fused" in self.group_q:
                return "elev_fused"
            for k in self.group_q:
                if self._is_elevated_stratum(k):
                    return k
        return None

    def get_quantile(self, group: str, alpha: float = 0.05) -> float:
        a = float(alpha)
        resolved = self._resolve_group(str(group))
        fallback = self.q_aniso.get(
            a, split_conformal_quantile(self.sorted_aniso, a)
        )
        if resolved is None:
            q = float(fallback)
        else:
            q = float(self.group_q.get(resolved, {}).get(a, fallback))
            if (
                self._is_elevated_stratum(resolved)
                and int(self.group_counts.get(resolved, 0)) < self.small_sample_elev_n
            ):
                q = max(q, chi2_3d_radius(a))
            elif self.floor_chi2_2d_safeguard and str(resolved).lower() == "floor":
                q = max(q, chi2_2d_radius(a))
        return float(q)

    def fit(self, errors_3d, covs_3d, groups, alphas=(0.20, 0.10, 0.05)):
        scores = self._fit_with_scores(errors_3d, covs_3d, alphas)
        groups = np.asarray(groups).astype(str)
        if len(groups) != len(scores):
            raise ValueError("groups length mismatch")
        self.group_q, self.group_counts = {}, {}
        for g in np.unique(groups):
            z = np.sort(scores[groups == g])
            n_g = int(z.size)
            self.group_counts[g] = n_g
            is_elev = self._is_elevated_stratum(g)
            q_map = {}
            for a in self.alphas:
                q_m = (
                    split_conformal_quantile(z, a)
                    if n_g >= self.min_group_size
                    else float(self.q_aniso[a])
                )
                if is_elev and n_g < self.small_sample_elev_n:
                    q_m = max(q_m, chi2_3d_radius(a))
                elif self.floor_chi2_2d_safeguard and str(g).lower() == "floor":
                    q_m = max(q_m, chi2_2d_radius(a))
                q_map[a] = float(q_m)
            self.group_q[g] = q_map
        return self

    def predict_ellipsoid(self, center_m, cov_3d_m, group, alpha=0.05):
        q = self.get_quantile(str(group), alpha=alpha)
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
        out, scores = self._evaluate_with_scores(e, c, alpha)
        q_cache = {g: self.get_quantile(g, alpha=alpha) for g in np.unique(groups)}
        sample_q = np.array([q_cache[g] for g in groups], dtype=np.float64)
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
            q = q_cache[g]
            vols = mondrian_volumes[mask]
            out["per_group"][g] = {
                "count": int(np.sum(mask)),
                "coverage_pct": float(100 * np.mean(scores[mask] <= q)),
                "mean_volume_m3": float(vols.mean()),
                "median_volume_m3": float(np.median(vols)),
                "q_aniso": float(q),
            }
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "reg_sigma_m": self.reg_sigma_m,
            "min_eig": self.min_eig,
            "min_group_size": self.min_group_size,
            "small_sample_elev_n": self.small_sample_elev_n,
            "floor_chi2_2d_safeguard": self.floor_chi2_2d_safeguard,
            "alphas": list(self.alphas),
            "q_aniso": self.q_aniso,
            "q_iso": self.q_iso,
            "group_q": self.group_q,
            "group_counts": self.group_counts,
            "sorted_aniso": self.sorted_aniso.tolist(),
            "sorted_iso": self.sorted_iso.tolist(),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "MondrianConformal3DCalibrator":
        x = cls(
            reg_sigma_m=float(d.get("reg_sigma_m", DEFAULT_REG_SIGMA_M)),
            min_eig=float(d.get("min_eig", 1e-6)),
            min_group_size=int(d.get("min_group_size", 8)),
            small_sample_elev_n=int(
                d.get("small_sample_elev_n", SMALL_SAMPLE_ELEV_N)
            ),
            floor_chi2_2d_safeguard=bool(
                d.get("floor_chi2_2d_safeguard", True)
            ),
        )
        x.alphas = tuple(float(a) for a in d["alphas"])
        x.q_aniso = {float(k): float(v) for k, v in d["q_aniso"].items()}
        x.q_iso = {float(k): float(v) for k, v in d["q_iso"].items()}
        x.group_q = {
            str(k): {float(a): float(q) for a, q in v.items()}
            for k, v in d["group_q"].items()
        }
        x.group_counts = {str(k): int(v) for k, v in d["group_counts"].items()}
        x.sorted_aniso = np.array(d["sorted_aniso"], dtype=np.float64)
        x.sorted_iso = np.array(d["sorted_iso"], dtype=np.float64)
        return x

    def save_json(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load_json(cls, path) -> "MondrianConformal3DCalibrator":
        d = json.loads(Path(path).read_text())
        return cls.from_dict(d)

    @classmethod
    def load(cls, path) -> "MondrianConformal3DCalibrator":
        return cls.load_json(path)
