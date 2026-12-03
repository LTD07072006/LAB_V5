"""Bounding-Box Constrained Keypoint Localization (Option 1) for Fire Base.

Theoretical Basis:
1. Physical Contact Invariant:
   A flame base (fire foot) physically CANNOT float outside the combustion source or
   plume boundary. It is strictly bounded by the bounding box of the fire.
2. Geometric Prior:
   The contact point with the fuel/ground is concentrated in the bottom portion
   of the flame bounding box:
       x_base in [x_min, x_max]
       y_base in [y_max - alpha * h, y_max]  (typically alpha = 0.35)
3. False Positive Suppression:
   Ceiling lights, lamps, and glints at high elevations (y < 0.12 * H) with tiny areas
   are rejected or downweighted to prevent 1000+ px outlier jumps.
"""
from __future__ import annotations

import numpy as np
from typing import List, Dict, Any, Tuple, Optional


def clamp_keypoint_to_bbox(
    pt: Tuple[float, float],
    box: Tuple[float, float, float, float],
    bottom_ratio: float = 0.35,
    margin_ratio: float = 0.05
) -> Tuple[float, float]:
    """Clamp a 2D keypoint strictly into the lower ground-contact region of its bounding box.
    
    Args:
        pt: (x, y) predicted keypoint in original image pixels.
        box: (x1, y1, x2, y2) bounding box in original image pixels.
        bottom_ratio: vertical fraction of box considered flame base (default 0.35).
        margin_ratio: small margin tolerance around horizontal edges (default 0.05).
    """
    x1, y1, x2, y2 = box
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    
    # Horizontal bounds
    min_x = x1 - margin_ratio * w
    max_x = x2 + margin_ratio * w
    clamped_x = float(np.clip(pt[0], min_x, max_x))
    
    # Vertical bounds (ground contact region)
    min_y = y2 - bottom_ratio * h
    max_y = y2 + margin_ratio * h
    clamped_y = float(np.clip(pt[1], min_y, max_y))
    
    return clamped_x, clamped_y


def filter_and_rank_detections(
    dets: List[Dict[str, Any]],
    img_width: float,
    img_height: float,
    min_conf: float = 0.20,
    reject_ceiling_lights: bool = True
) -> List[Dict[str, Any]]:
    """Filter and rank candidate fire detections using geometric and physical priors.
    
    Rejects:
    - Tiny boxes at the ceiling (y1 < 0.10 * H and area < 0.005 * W * H).
    Clamps:
    - Every candidate's keypoint to its own bounding box ground contact zone.
    """
    total_area = img_width * img_height
    valid_dets = []
    
    for d in dets:
        conf = float(d["conf"])
        if conf < min_conf:
            continue
            
        box = d.get("box")
        if box is None:
            # Fallback if box is not available
            valid_dets.append(d)
            continue
            
        x1, y1, x2, y2 = box
        area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        
        # Ceiling light heuristic rejection:
        # A box at the very top ceiling with small area is overwhelmingly a ceiling lamp
        if reject_ceiling_lights and y2 < 0.12 * img_height and (area / total_area) < 0.005:
            continue
            
        # Apply physical ground clamping
        raw_pt = d["pt"]
        clamped_pt = clamp_keypoint_to_bbox(raw_pt, box, bottom_ratio=0.35)
        
        d_valid = dict(d)
        d_valid["raw_pt"] = raw_pt
        d_valid["clamped_pt"] = [clamped_pt[0], clamped_pt[1]]
        d_valid["pt"] = [clamped_pt[0], clamped_pt[1]]
        valid_dets.append(d_valid)
        
    # Sort primarily by confidence, with area prior bonus
    valid_dets.sort(key=lambda x: x["conf"], reverse=True)
    return valid_dets
