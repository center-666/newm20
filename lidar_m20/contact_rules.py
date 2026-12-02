"""Classify wheel support separately from riser-face loading.

Current net contact force is a resultant, not a contact-point normal. Geometry
and signed face-force checks reduce false collisions from traction/braking;
simultaneous lower-ground support and a real wall strike remain possible.
"""
from __future__ import annotations

import torch

from spec import CONTACT_RULES as CFG, RISER_GUARD


def surface_support(wheels,forces,surface_z,valid=None,wheel_radius=0.09):
    """Upward load at the actual horizontal surface; no force-magnitude penalty."""
    bottom = wheels[...,2]-wheel_radius
    finite = (torch.isfinite(wheels).all(-1) & torch.isfinite(forces).all(-1) &
              torch.isfinite(surface_z))
    support = (finite & (forces[...,2] >= CFG["support_force_n"]) &
               ((bottom-surface_z).abs() <= CFG["surface_height_tolerance_m"]))
    return support if valid is None else support & valid


def classify_riser_contact(wheels,forces,edge,ascending,enabled,wheel_radius=0.09):
    """Distinguish lower-ground / upper-tread support from actual face contact.

``normal`` points outwards along the generated flight. The face reaction
points backwards for ascent and outwards for descent; taking abs(Fx) would
mistake propulsion/braking for collision. An upper-tread-supported wheel sits
above the face and cannot touch its vertical interior.
"""
    gate = edge["valid"] & enabled[:,None]
    ascent = ascending[:,None].expand_as(edge["valid"]) if ascending.ndim == 1 else ascending
    direction = torch.where(ascent[...,None],edge["normal"],-edge["normal"])
    relative = wheels[...,:2]-edge["xy"]
    low_side_distance = -(relative*direction).sum(-1)
    normal_force = -(forces[...,:2]*direction).sum(-1)
    lateral_force = (-forces[...,0]*direction[...,1]+forces[...,1]*direction[...,0]).abs()
    bottom = wheels[...,2]-wheel_radius
    ground = surface_support(wheels,forces,edge["lower"],gate,wheel_radius)
    tread = surface_support(wheels,forces,edge["upper"],gate,wheel_radius)
    # Wheel-tread contact is not penalized, even when rolling/braking requires
    # large horizontal traction near the edge. Do not exempt LOWER support:
    # the same wheel can be bearing weight on the ground while hitting a face.
    overlap = ((bottom < edge["upper"]-CFG["face_height_margin_m"]) &
               (wheels[...,2]+wheel_radius > edge["lower"]+CFG["face_height_margin_m"]))
    tangency = (low_side_distance-wheel_radius).abs() <= CFG["face_position_tolerance_m"]
    force_gate = ((normal_force >= RISER_GUARD["face_force_threshold_n"]) &
                  (normal_force > RISER_GUARD["normal_vertical_ratio"]*forces[...,2].abs()) &
                  (normal_force > RISER_GUARD["normal_lateral_ratio"]*lateral_force))
    face = gate & overlap & tangency & force_gate & ~tread
    severe = face & (normal_force >= RISER_GUARD["severe_force_threshold_n"])
    return dict(face=face,severe=severe,ground_support=ground,tread_support=tread,
                mixed_support_face=ground & face,face_normal_force=normal_force.clamp(min=0),
                face_position_valid=gate & tangency & overlap)


def nearest_surface(wheels,hits,max_distance=0.18):
    """Sample supporting height near each wheel, excluding missing rays."""
    finite = torch.isfinite(hits).all(-1)
    safe = torch.nan_to_num(hits)
    distance = (wheels[:,:,None,:2]-safe[:,None,:,:2]).square().sum(-1)
    distance = torch.where(finite[:,None,:],distance,torch.inf)
    minimum,index = distance.min(-1)
    surface_z = safe[...,2].gather(1,index)
    return surface_z,minimum <= max_distance**2


def landing_impact_cost(forces,support,previous_support,downward_speed,
                        force_threshold=260.0,force_scale=350.0,speed_threshold=None):
    """A hard touchdown is separate from both steady support and face collision."""
    speed_threshold = CFG["landing_speed_threshold_mps"] if speed_threshold is None else speed_threshold
    touchdown = support & ~previous_support
    speed_excess = (downward_speed-speed_threshold).clamp(min=0)
    force_excess = ((forces[...,2]-force_threshold).clamp(min=0)/force_scale).square()
    force_cost = (force_excess*(speed_excess/0.5).square()*touchdown).mean(-1)
    speed_cost = (speed_excess.square()*touchdown).sum(-1)
    return 2*torch.tanh(force_cost/2),speed_cost,touchdown
