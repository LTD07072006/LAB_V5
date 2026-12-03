"""Post-hoc predictive distribution for FireBase-YOLO26 keypoints.

This module leaves the trained detector and its point prediction untouched. A
small calibration model predicts a bivariate Gaussian around the YOLO point:
standard deviations in x/y and correlation rho. It follows the practical part
of arXiv:2607.26921 for this single-keypoint HomeFire setting.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


FEATURE_DIM = 6


def feature_vector(row: dict[str, Any], image_width: int, image_height: int) -> np.ndarray:
    """Extract detector-only covariates; no ground-truth is used at inference."""
    det = (row.get("dets") or [{}])[0]
    conf = float(det.get("conf", 0.0))
    area = max(float(det.get("area", 0.0)), 1.0)
    pt = np.asarray(det.get("pt", [image_width / 2, image_height / 2]), dtype=np.float32)
    scale = float(max(image_width * image_height, 1))
    return np.asarray([
        math.log(conf + 1e-4),
        math.log(area / scale + 1e-7),
        float(pt[0]) / max(image_width, 1),
        float(pt[1]) / max(image_height, 1),
        math.log(max(image_width, image_height) / max(min(image_width, image_height), 1)),
        float(conf >= 0.20),
    ], dtype=np.float32)


class BivariateUncertaintyHead(nn.Module):
    """Predict log sigma_x, log sigma_y and Fisher-z correlation."""

    def __init__(self, feature_dim: int = FEATURE_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, 32), nn.SiLU(),
            nn.Linear(32, 32), nn.SiLU(),
            nn.Linear(32, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raw = self.net(x)
        # Residuals are normalized by image dimensions, so constrain sigma to a
        # sensible range while keeping gradients finite.
        log_sigma = raw[:, :2].clamp(-5.0, 1.5)
        rho = torch.tanh(raw[:, 2]).clamp(-0.98, 0.98)
        return torch.cat([log_sigma, rho[:, None]], dim=1)


def gaussian_nll(params: torch.Tensor, residual: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    sx = params[:, 0].exp() * temperature
    sy = params[:, 1].exp() * temperature
    rho = params[:, 2].clamp(-0.98, 0.98)
    zx, zy = residual[:, 0] / sx, residual[:, 1] / sy
    one = (1.0 - rho.square()).clamp_min(1e-4)
    mahal = (zx.square() - 2.0 * rho * zx * zy + zy.square()) / one
    logdet = 2.0 * (torch.log(sx) + torch.log(sy)) + torch.log(one)
    return 0.5 * (logdet + mahal + 2.0 * math.log(2.0 * math.pi))


class PostHocKeypointUncertainty:
    """Fit and apply an uncertainty head around fixed YOLO keypoints."""

    def __init__(self, model: BivariateUncertaintyHead | None = None,
                 feature_mean: np.ndarray | None = None,
                 feature_std: np.ndarray | None = None,
                 temperature: float = 1.0):
        self.model = model or BivariateUncertaintyHead()
        self.feature_mean = np.asarray(feature_mean if feature_mean is not None else np.zeros(FEATURE_DIM), dtype=np.float32)
        self.feature_std = np.asarray(feature_std if feature_std is not None else np.ones(FEATURE_DIM), dtype=np.float32)
        self.temperature = float(temperature)

    def _tensor(self, features: np.ndarray) -> torch.Tensor:
        z = (np.asarray(features, dtype=np.float32) - self.feature_mean) / self.feature_std
        return torch.from_numpy(z)

    @torch.inference_mode()
    def predict(self, features: np.ndarray) -> dict[str, np.ndarray]:
        p = self.model(self._tensor(features))
        sx = (p[:, 0].exp() * self.temperature).numpy()
        sy = (p[:, 1].exp() * self.temperature).numpy()
        rho = p[:, 2].numpy()
        cov = np.zeros((len(p), 2, 2), dtype=np.float64)
        cov[:, 0, 0] = sx * sx
        cov[:, 1, 1] = sy * sy
        cov[:, 0, 1] = cov[:, 1, 0] = rho * sx * sy
        # 95% bivariate ellipse radius (chi-square df=2).
        eig = np.linalg.eigvalsh(cov)
        ellipse_radius = np.sqrt(np.maximum(eig[:, 1], 1e-12) * 5.991)
        return {"sigma_x": sx, "sigma_y": sy, "rho": rho,
                "covariance": cov, "ellipse95_radius": ellipse_radius,
                "logdet": np.log(np.maximum(np.linalg.det(cov), 1e-12))}

    def predict_pixel(self, rows: list[dict[str, Any]], image_sizes: list[tuple[int, int]]) -> list[dict[str, Any]]:
        """Attach uncertainty in pixel units to detector rows.

        ``rows`` contain the same highest-confidence detection fields used by
        the benchmark. The point itself is never modified.
        """
        features = np.asarray([feature_vector(r, w, h) for r, (w, h) in zip(rows, image_sizes)], np.float32)
        pred = self.predict(features)
        out = []
        for i, (r, (w, h)) in enumerate(zip(rows, image_sizes)):
            cov = np.asarray(pred["covariance"][i], dtype=np.float64)
            scale = np.diag([float(w), float(h)])
            cov_px = scale @ cov @ scale
            eig = np.linalg.eigvalsh(cov_px)
            q = dict(r)
            q.update({"sigma_x_px": float(pred["sigma_x"][i] * w),
                      "sigma_y_px": float(pred["sigma_y"][i] * h),
                      "rho": float(pred["rho"][i]),
                      "covariance_px": cov_px.tolist(),
                      "ellipse95_radius_px": float(np.sqrt(max(eig[-1], 1e-12) * 5.991))})
            out.append(q)
        return out

    def save(self, path: str | Path) -> None:
        torch.save({"model": self.model.state_dict(),
                    "feature_mean": self.feature_mean,
                    "feature_std": self.feature_std,
                    "temperature": self.temperature}, path)

    @classmethod
    def load(cls, path: str | Path) -> "PostHocKeypointUncertainty":
        d = torch.load(path, map_location="cpu", weights_only=False)
        obj = cls(feature_mean=d["feature_mean"], feature_std=d["feature_std"], temperature=d["temperature"])
        obj.model.load_state_dict(d["model"])
        obj.model.eval()
        return obj
