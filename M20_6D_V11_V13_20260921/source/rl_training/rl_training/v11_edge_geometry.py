"""Geometric edge evidence: reject continuous ramps before selecting risers."""
import torch


def _edge_components(points, min_jump):
    p = points.flip(1)
    finite = torch.isfinite(p).all(-1)
    dx = p[:, 1:, :, 0]-p[:, :-1, :, 0]
    dz = p[:, 1:, :, 2]-p[:, :-1, :, 2]
    valid = finite[:, 1:] & finite[:, :-1] & (dx.abs() > 1e-5)
    gradient = torch.where(valid, dz/dx.clamp_min(1e-5), 0.)
    # Replicated boundary slopes deliberately cannot assert a discontinuity
    # at the map boundary, where a confirming neighbor is missing.
    left = torch.cat((gradient[:, :1], gradient[:, :-1]), 1)
    right = torch.cat((gradient[:, 1:], gradient[:, -1:]), 1)
    left_valid = torch.cat((torch.zeros_like(valid[:, :1]), valid[:, :-1]), 1)
    right_valid = torch.cat((valid[:, 1:], torch.zeros_like(valid[:, :1])), 1)
    background = torch.maximum(left.abs(), right.abs())*dx.abs()
    residual = dz.abs()-background
    mask = valid & left_valid & right_valid & (residual >= min_jump)
    return p,dx,dz,valid,mask


def abrupt_edge_mask(points, min_jump, min_height=None, max_height=None, tolerance=0.):
    """Mask [N,20,15] discontinuities after subtracting both slope gradients."""
    _,_,dz,_,mask=_edge_components(points,min_jump)
    if min_height is not None:
        mask &= dz.abs() >= min_height-tolerance
    if max_height is not None:
        mask &= dz.abs() <= max_height+tolerance
    return mask


def stair_edge_mask(points, cfg):
    return abrupt_edge_mask(points, cfg.edge_residual_min_m, cfg.stair_min_height_m,
                            cfg.stair_max_height_m, cfg.stair_height_tolerance_m)


def continuous_slope_present(points, min_gradient=.12, corridor_half_width=.35,
                             x_min=-.35, x_max=.65, min_samples=4):
    """Detect a nearby continuous incline while excluding abrupt step faces."""
    p,dx,dz,valid,abrupt=_edge_components(points,.03)
    return _slope_from_components(p,dx,dz,valid,abrupt,min_gradient,
        corridor_half_width,x_min,x_max,min_samples)


def _slope_from_components(p,dx,dz,valid,abrupt,min_gradient,
                           corridor_half_width,x_min,x_max,min_samples):
    mid_x=(p[:,1:,:,0]+p[:,:-1,:,0])*.5
    mid_y=(p[:,1:,:,1]+p[:,:-1,:,1])*.5
    valid=valid&(mid_x>=float(x_min))&(mid_x<=float(x_max))
    valid &= mid_y.abs()<=float(corridor_half_width)
    safe_dx=torch.where(dx.abs()>1e-5,dx,torch.ones_like(dx))
    gradient=dz/safe_dx
    incline=valid&~abrupt&(gradient.abs()>=float(min_gradient))
    return incline.flatten(1).sum(1)>=int(min_samples)


def edge_visibility(points, cfg, max_distance, *, include_slope=False,
                    slope_min_gradient=.12,slope_corridor_half_width=.35,
                    slope_min_samples=4):
    """Forward obstacle evidence before selection; preserve out-of-range blockers.

    An unsupported high ledge is not evidence of arriving on flat ground.
    Detection uses geometric continuity, never terrain IDs or commanded velocity.
    """
    p,dx,dz,valid,raw_edges=_edge_components(points,cfg.edge_residual_min_m)
    distance=(p[:,1:,:,0]+p[:,:-1,:,0])*.5
    y=(p[:,1:,:,1]+p[:,:-1,:,1])*.5
    window=(distance >= 0) & (distance <= max_distance) & (y.abs() <= cfg.edge_corridor_half_width_m)
    all_edges=raw_edges & window
    stairs=raw_edges&(dz.abs()>=cfg.stair_min_height_m-cfg.stair_height_tolerance_m)
    stairs &= dz.abs()<=cfg.stair_max_height_m+cfg.stair_height_tolerance_m
    stairs &= window
    down=(stairs & (dz<0)).flatten(1).any(1)
    up=(stairs & (dz>0)).flatten(1).any(1)
    blocked=(all_edges & ~stairs).flatten(1).any(1)
    if include_slope:
        slope=_slope_from_components(p,dx,dz,valid,raw_edges,slope_min_gradient,
            slope_corridor_half_width,-.35,.65,slope_min_samples)
        return up,down,blocked,slope
    return up,down,blocked
