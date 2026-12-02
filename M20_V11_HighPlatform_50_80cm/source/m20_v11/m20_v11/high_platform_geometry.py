"""Raised platform segment with a continuous elevated deck; independent of Isaac Sim."""
from __future__ import annotations

import math
import numpy as np
import trimesh

HEIGHT_LEVELS = (0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80)


def validate_geometry(cfg):
    heights = tuple(float(h) for h in cfg.height_levels)
    if not heights or any(not math.isfinite(h) or not 0.50 <= h <= 0.80 for h in heights):
        raise ValueError("High-platform heights must be finite and within [0.50, 0.80] metres")
    if tuple(sorted(set(heights))) != heights:
        raise ValueError("height_levels must be strictly increasing")
    sx, sy = map(float, cfg.size)
    if not (sx > cfg.face_x + 2.5 and sy >= 3.0):
        raise ValueError("Platform tile is too small for a complete M20 landing")
    if not 0.7 < cfg.approach_distance < cfg.face_x - 0.5:
        raise ValueError("Reset origin must lie safely before the vertical face")
    if not 0.0 < cfg.back_margin < sx - cfg.face_x - 2.0:
        raise ValueError("Invalid platform back margin")
    return heights


def height_for_difficulty(difficulty, height_levels=HEIGHT_LEVELS):
    """Match Isaac's row difficulty bins, including the exact 80-cm top row.

    Isaac samples difficulty in [row/n, (row+1)/n). Quantization prevents
    random row jitter from hiding the requested 0.50 and 0.80 m endpoints.
    """
    if not math.isfinite(float(difficulty)) or not height_levels:
        raise ValueError("Invalid terrain difficulty or empty height schedule")
    index = min(len(height_levels) - 1, max(0, math.floor(float(difficulty) * len(height_levels))))
    return float(height_levels[index])


def single_high_platform(difficulty, cfg):
    """Create lower approach ground followed by one long, flat raised deck.

    The deck spans the full terrain width and continues from the leading
    vertical face to the back margin. It is one elevated terrain segment, not
    a stair flight assembled from multiple treads.
    """
    heights = validate_geometry(cfg)
    height = height_for_difficulty(difficulty, heights)
    sx, sy = map(float, cfg.size)
    # Local terrain coordinates follow Isaac: [0, size_x] x [0, size_y].
    ground = trimesh.creation.box(extents=(sx, sy, 0.20))
    ground.apply_translation((sx / 2, sy / 2, -0.10))
    length = sx - cfg.back_margin - cfg.face_x
    platform = trimesh.creation.box(extents=(length, sy, height))
    platform.apply_translation((cfg.face_x + length / 2, sy / 2, height / 2))
    # Origin is on the LOWER ground, not on top of the obstacle.
    origin = np.array((cfg.face_x - cfg.approach_distance, sy / 2, 0.0), dtype=np.float64)
    return [ground, platform], origin
