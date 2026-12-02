"""Physical mixed-terrain tiles sharing the same velocity-tracking task."""
from __future__ import annotations

from types import SimpleNamespace
import numpy as np
import trimesh

from gravel import gravel_mesh
from spec import STAIR_HEIGHTS,PLATFORM_HEIGHTS


def transition_height(coordinate,difficulty,cfg):
    s = np.asarray(coordinate,dtype=float)
    row = min(int(np.clip(difficulty,0,1)*len(STAIR_HEIGHTS)),len(STAIR_HEIGHTS)-1)
    source,target = cfg.pair
    boundary = cfg.boundary_m
    slope = np.tan(np.deg2rad(5+15*np.clip(difficulty,0,1)))
    source_z = slope*np.clip(s,0,boundary) if source == "slope" else np.zeros_like(s)
    edge_z = slope*boundary if source == "slope" else 0.0
    if target.startswith("stairs"):
        stage = np.clip(np.floor((s-boundary)/cfg.tread_m)+1,0,cfg.steps)
        sign = -1 if target == "stairs_down" else 1
        target_z = edge_z+stage*STAIR_HEIGHTS[row]*sign
    elif target == "platform_up":
        target_z = np.full_like(s,edge_z+PLATFORM_HEIGHTS[row])
    elif target == "slope":
        target_z = edge_z+slope*np.maximum(s-boundary,0)
    else:
        target_z = np.full_like(s,edge_z)
    return np.where(s < boundary,source_z,target_z)


def transition_mesh(difficulty,cfg):
    sx,sy = map(float,cfg.size)
    center = np.array((sx/2,sy/2))
    extent = cfg.size[cfg.axis]/2
    boundary = float(cfg.boundary_m)
    # Explicit vertical jumps: adjacent solid strips have separate top heights.
    cuts = [-extent,0.0,boundary,extent]
    if cfg.pair[1].startswith("stairs"):
        cuts += [boundary+i*cfg.tread_m for i in range(cfg.steps)]
    cuts = sorted({float(x) for x in cuts if -extent <= x <= extent})
    meshes = []
    for lo,hi in zip(cuts,cuts[1:]):
        z0,z1 = transition_height(np.array((lo+1e-6,hi-1e-6)),difficulty,cfg)
        # Convex prism supports both a sloped top and a true vertical riser.
        vertices = []
        for s in (lo,hi):
            z = z0 if s == lo else z1
            for lateral in (-cfg.size[1-cfg.axis]/2,cfg.size[1-cfg.axis]/2):
                xy = np.zeros(2); xy[cfg.axis] = s; xy[1-cfg.axis] = lateral
                for h in (-3.0,z): vertices.append((*tuple(xy+center),float(h)))
        meshes.append(trimesh.convex.convex_hull(np.asarray(vertices)))
    if "rough" in cfg.pair:
        rocks,_ = gravel_mesh(difficulty,SimpleNamespace(size=cfg.size,gravel_seed=cfg.gravel_seed,
            rock_height_range=(0.02,0.12),cell_size=0.24,density=0.75,spawn_pad_width=1.0,border_width=0.25))
        for rock in rocks[1:]:
            s = rock.centroid[cfg.axis]-center[cfg.axis]
            source_region = rock.bounds[1,cfg.axis] < center[cfg.axis]+boundary-0.05
            target_region = rock.bounds[0,cfg.axis] > center[cfg.axis]+boundary+0.05
            if (cfg.pair[0] == "rough" and source_region) or (cfg.pair[1] == "rough" and target_region):
                rock.apply_translation((0,0,float(transition_height(s,difficulty,cfg))))
                meshes.append(rock)
    return meshes,np.array((center[0],center[1],float(transition_height(0.0,difficulty,cfg))))
