"""Command-relative tracking; no fixed world-forward or forbidden sideways axis."""
from __future__ import annotations

import torch


def wrap_angle(angle):
    return torch.atan2(angle.sin(),angle.cos())


def tracking_components(command,velocity):
    requested = command[:,:2].norm(dim=-1)
    direction = command[:,:2]/requested.clamp(min=1e-6)[:,None]
    along = (velocity[:,:2]*direction).sum(-1)
    cross = -velocity[:,0]*direction[:,1]+velocity[:,1]*direction[:,0]
    translating = requested > 0.10
    # During a stand/turn-in-place request all translation is unwanted drift.
    deviation = torch.where(translating,cross.abs(),velocity[:,:2].norm(dim=-1))
    return translating,along,cross,deviation


def heading_error(env,command_name="base_velocity"):
    term = env.command_manager.get_term(command_name)
    return wrap_angle(env.scene["robot"].data.heading_w-term.desired_heading_w)


def heading_observation(env,command_name="base_velocity"):
    error = heading_error(env,command_name)
    return torch.stack((error.sin(),error.cos()),dim=-1)


def heading_cost(error,tolerance_deg=2.0,scale_deg=5.0):
    excess = (error.abs()-torch.deg2rad(error.new_tensor(tolerance_deg))).clamp(min=0)
    return 1-torch.exp(-(excess/torch.deg2rad(error.new_tensor(scale_deg))).square())


def slew_velocity(previous,target,dt,linear_accel=0.6,yaw_accel=0.8):
    limits = previous.new_tensor((linear_accel,linear_accel,yaw_accel))*dt
    return previous+(target-previous).clamp(-limits,limits)
