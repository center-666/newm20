"""Fixed rubble mesh: physical uneven rocks, not observation noise."""
from __future__ import annotations

import numpy as np
import trimesh


def gravel_mesh(difficulty, cfg):
    difficulty = float(np.clip(difficulty, 0, 1))
    sx, sy = map(float, cfg.size)
    if min(sx, sy) <= cfg.spawn_pad_width + 2 * cfg.border_width:
        raise ValueError("Gravel tile must leave room outside its spawn pad.")
    rng = np.random.default_rng(int(cfg.gravel_seed) + round(difficulty * 1_000_000))
    ground = trimesh.creation.box(extents=(sx, sy, 0.20))
    ground.apply_translation((sx / 2, sy / 2, -0.10))
    meshes = [ground]
    max_height = cfg.rock_height_range[0] + difficulty * (cfg.rock_height_range[1] - cfg.rock_height_range[0])
    # Disjoint grid cells prevent piles from accidentally exceeding max_height.
    # Rotated, bevelled convex stones add physical edges and slopes.
    for x in np.arange(cfg.border_width + cfg.cell_size / 2, sx - cfg.border_width, cfg.cell_size):
        for y in np.arange(cfg.border_width + cfg.cell_size / 2, sy - cfg.border_width, cfg.cell_size):
            if max(abs(x - sx/2), abs(y - sy/2)) < cfg.spawn_pad_width/2 + cfg.cell_size:
                continue
            if rng.random() > cfg.density:
                continue
            rx, ry = rng.uniform(0.30, 0.43, 2) * cfg.cell_size
            height = float(rng.uniform(0.4 * max_height, max_height))
            angle = float(rng.uniform(-np.pi, np.pi))
            angles = np.arange(6) * np.pi / 3 + angle
            ring = np.stack((rx*np.cos(angles), ry*np.sin(angles)), axis=-1)
            vertices = np.concatenate((
                np.column_stack((ring, np.full(6, -0.02))),
                np.column_stack((0.65*ring, np.full(6, height))),
            ))
            rock = trimesh.convex.convex_hull(vertices)
            rock.apply_translation((x, y, 0.0))
            meshes.append(rock)
    return meshes, np.array((sx/2, sy/2, 0.0))
