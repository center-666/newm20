"""Half-size exact height samples; preserve the original 4x3 m field of view."""
from __future__ import annotations

import torch

from spec import COMPACT_HEIGHT_SHAPE,HEIGHT_SCAN_SHAPE


def compact_map(values,ordering="xy"):
    nx,ny = HEIGHT_SCAN_SHAPE
    cx,cy = COMPACT_HEIGHT_SHAPE
    if values.shape[-1] != nx*ny:
        raise ValueError(f"Expected {nx*ny} full-resolution training rays, got {values.shape[-1]}")
    xi = torch.linspace(0,nx-1,cx,device=values.device).round().long()
    yi = torch.linspace(0,ny-1,cy,device=values.device).round().long()
    if ordering == "xy":
        grid = values.reshape(-1,ny,nx).index_select(1,yi).index_select(2,xi)
    elif ordering == "yx":
        grid = values.reshape(-1,nx,ny).index_select(1,xi).index_select(2,yi)
    else:
        raise ValueError(f"Unsupported ray ordering {ordering}")
    return grid.flatten(1)


def compact_height_scan(env,sensor_cfg,offset=0.5):
    scanner = env.scene.sensors[sensor_cfg.name]
    heights = scanner.data.pos_w[:,2,None]-scanner.data.ray_hits_w[...,2]-offset
    return compact_map(heights,scanner.cfg.pattern_cfg.ordering)
