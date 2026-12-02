"""Tensor-only landing, bounded progress and curriculum contracts."""
from __future__ import annotations

import torch


def platform_support(wheel_pos, forces, base_pos, gravity, velocity, origins, height,
                     face_offset, platform_length, half_width, wheel_radius=0.09,
                     margin=0.12, height_tolerance=0.06, min_force=15.0,
                     min_base_clearance=0.25, stable_speed=0.50):
    """Require geometrical top-surface support, not horizontal distance alone."""
    relative = wheel_pos - origins[:, None, :]
    on_top = (
        (relative[..., 0] >= face_offset + margin)
        & (relative[..., 0] <= face_offset + platform_length - margin)
        & (relative[..., 1].abs() <= half_width - margin)
        & ((relative[..., 2] - wheel_radius - height[:, None]).abs() <= height_tolerance)
    )
    vertical_support = (forces[..., 2] >= min_force) & (
        forces[..., 2] >= 0.5 * torch.linalg.vector_norm(forces, dim=-1)
    )
    support = on_top & vertical_support
    relative_base = base_pos - origins
    stable = (
        support.all(dim=1)
        & (gravity[:, 2] < -0.85)
        & (relative_base[:, 2] - height >= min_base_clearance)
        & (torch.linalg.vector_norm(velocity, dim=1) < stable_speed)
        & torch.isfinite(relative_base).all(dim=1)
    )
    return support, stable


def bounded_progress(base_pos, origins, height, support, face_offset, nominal_base_height):
    relative = base_pos - origins
    approach = (relative[:, 0] / float(face_offset)).clamp(0.0, 1.0)
    fraction = support.float().mean(dim=1)
    lift = ((relative[:, 2] - nominal_base_height) / height.clamp_min(0.1)).clamp(0.0, 1.0)
    # Pure flight yields no lift credit. Each episode has at most one unit of
    # total positive progress, even if it repeatedly climbs and falls back.
    value = 0.15 * approach + 0.35 * fraction + 0.50 * lift * fraction
    return torch.nan_to_num(value, nan=0.0, posinf=0.0, neginf=0.0).clamp(0.0, 1.0)


def front_lift_with_rear_brace(wheel_bottom_z, ground_z, platform_height,
                               front_vertical_force, rear_vertical_force,
                               required_rear_share=0.55):
    """Credit front-wheel lift only while the rear pair carries the chassis.

    Inputs are sim-side training signals. They are not added to the V11 actor's
    six lidar features or exposed as policy observations.
    """
    height = platform_height.clamp_min(1.0e-4)[:, None]
    lift = ((wheel_bottom_z - ground_z[:, None]).clamp_min(0.0) / height).clamp(0.0, 1.0)
    front_load = front_vertical_force.clamp_min(0.0).sum(dim=1)
    rear_load = rear_vertical_force.clamp_min(0.0).sum(dim=1)
    rear_share = rear_load / (front_load + rear_load).clamp_min(1.0e-4)
    brace = ((rear_share - 0.5) / max(required_rear_share - 0.5, 1.0e-4)).clamp(0.0, 1.0)
    return lift.mean(dim=1) * brace, rear_share


def rear_lift_after_front_support(wheel_bottom_z, ground_z, platform_height,
                                  front_support, front_latched):
    """Credit rear-wheel elevation only while both front wheels support the ledge."""
    height = platform_height.clamp_min(1.0e-4)[:, None]
    lift = ((wheel_bottom_z - ground_z[:, None]).clamp_min(0.0) / height).clamp(0.0, 1.0)
    gate = (front_support.all(dim=1) & front_latched).float()
    return lift.mean(dim=1) * gate, lift


def update_ledger(best, stable_frames, succeeded, potential, stable, required_frames):
    if required_frames < 1:
        raise ValueError("required_frames must be positive")
    potential = torch.nan_to_num(potential, nan=0.0).clamp(0.0, 1.0)
    delta = (potential - best).clamp_min(0.0)
    best = torch.maximum(best, potential)
    frames = torch.where(stable, stable_frames + 1, torch.zeros_like(stable_frames))
    success = (frames >= required_frames) | succeeded
    event = success & ~succeeded
    return best, frames, success, event, delta


def curriculum_update(level, success, success_streak, failure_streak, num_levels,
                      promote_after=2, demote_after=3):
    if min(num_levels, promote_after, demote_after) < 1:
        raise ValueError("Curriculum counts must be positive")
    wins = torch.where(success, success_streak + 1, torch.zeros_like(success_streak))
    losses = torch.where(success, torch.zeros_like(failure_streak), failure_streak + 1)
    up = (wins >= promote_after) & (level < num_levels - 1)
    down = (losses >= demote_after) & (level > 0)
    next_level = (level + up.long() - down.long()).clamp(0, num_levels - 1)
    wins = torch.where(wins >= promote_after, torch.zeros_like(wins), wins)
    losses = torch.where(losses >= demote_after, torch.zeros_like(losses), losses)
    return next_level, wins, losses, up, down


def unsafe_orientation(gravity, max_roll=0.75, max_pitch=1.25):
    roll = torch.atan2(-gravity[:, 1], -gravity[:, 2])
    pitch = torch.asin(gravity[:, 0].clamp(-1.0, 1.0))
    return (gravity[:, 2] >= 0) | (roll.abs() > max_roll) | (pitch.abs() > max_pitch)
