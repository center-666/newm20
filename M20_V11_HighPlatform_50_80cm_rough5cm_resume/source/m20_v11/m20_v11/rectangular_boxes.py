"""Adapt Isaac Lab's square box-grid terrain to rectangular shared-task tiles."""
import copy
import numpy as np
import trimesh
from isaaclab.terrains.trimesh.mesh_terrains import random_grid_terrain

def rectangular_boxes(difficulty, cfg):
    sx, sy = cfg.size
    if sx < sy:
        raise ValueError("Expected terrain length >= width")
    square = copy.deepcopy(cfg)
    square.size = (sy, sy)
    meshes, origin = random_grid_terrain(difficulty, square)
    offset = (sx - sy) / 2
    for mesh in meshes:
        mesh.apply_translation((offset, 0.0, 0.0))
    origin = np.asarray(origin) + np.array((offset, 0.0, 0.0))
    if offset > 0:
        for x in (offset / 2, sx - offset / 2):
            transform = trimesh.transformations.translation_matrix((x, sy / 2, -0.5))
            meshes.append(trimesh.creation.box((offset, sy, 1.0), transform=transform))
    return meshes, origin
