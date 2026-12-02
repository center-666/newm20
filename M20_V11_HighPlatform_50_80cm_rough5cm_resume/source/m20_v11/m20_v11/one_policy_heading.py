"""Command-referenced stair/platform heading hold and anti-yaw-snap signals."""
from __future__ import annotations

import math
import torch


def wrap_angle(angle):
    return torch.atan2(torch.sin(angle), torch.cos(angle))


def heading_error_features(error):
    """Continuous two-channel representation, avoiding the +/-pi seam."""
    return torch.stack((torch.sin(error), torch.cos(error)), dim=-1)


def heading_error_cost(error, deadband=math.radians(2.0), scale=math.radians(5.0)):
    if deadband < 0 or scale <= 0:
        raise ValueError("Heading deadband must be nonnegative and scale positive")
    return (((error.abs() - deadband).clamp_min(0.0) / scale).square()).clamp(0.0, 1.0)


def rate_tracking_cost(actual_rate, desired_rate, scale=0.5):
    if scale <= 0:
        raise ValueError("Yaw-rate scale must be positive")
    return ((actual_rate - desired_rate).abs() / scale).square().clamp(0.0, 1.0)


def yaw_snap_cost(acceleration, deadband=0.25, scale=2.0):
    if deadband < 0 or scale <= 0:
        raise ValueError("Yaw acceleration deadband must be nonnegative and scale positive")
    return (((acceleration.abs() - deadband).clamp_min(0.0) / scale).square()).clamp(0.0, 1.0)


def reset_heading_state(env, env_ids):
    state = getattr(env, "_one_policy_heading", None)
    if state is not None:
        ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
        state["initialized"][ids] = False
        state["desired_rate"][ids] = 0.0
        state["previous_rate"][ids] = 0.0
        state["previous_episode_length"][ids] = 0
        state["previous_actual_rate"][ids] = 0.0
        state["last_step"][ids] = -1


def _yaw_from_quaternion(quat):
    w, x, y, z = quat.unbind(dim=-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))


def heading_state(env):
    """Cache once per control step; target survives velocity-command resampling."""
    step = int(env.common_step_counter)
    state = getattr(env, "_one_policy_heading", None)
    if state is not None and (state["last_step"] == step).all():
        return state

    robot = env.scene["robot"]
    terrain_types = env.scene.terrain.terrain_types
    cfg = env.cfg.v11_perception
    stair_ids = torch.as_tensor(cfg.ascending_stair_terrain_type_ids,
                                device=env.device, dtype=terrain_types.dtype)
    on_ascent = (terrain_types[:, None] == stair_ids[None, :]).any(dim=1)
    command = env.command_manager.get_command("base_velocity")
    active = on_ascent & (command[:, 0] > float(cfg.forward_command_threshold))
    route = getattr(env, "_one_policy_route", None)
    if route is not None:
        term = env.command_manager.get_term("base_velocity")
        mode = term.phase_mode
        platform_ids = torch.tensor(env.cfg.high_platform.terrain_type_ids, device=env.device)
        platform = (terrain_types[:, None] == platform_ids[None, :]).any(1)
        # Mode 3 also includes descent. Its target must be reset and retained
        # just like ascent; otherwise the cost can use a previous episode's yaw.
        all_stair_ids = torch.as_tensor(getattr(cfg, 'stair_terrain_type_ids', cfg.ascending_stair_terrain_type_ids),
                                       device=env.device, dtype=terrain_types.dtype)
        on_ascent = (terrain_types[:, None] == all_stair_ids[None, :]).any(1) | platform
        active = ((mode == 3) | (mode == 5)) & (command[:, 0] > cfg.forward_command_threshold)
    yaw = _yaw_from_quaternion(robot.data.root_quat_w)
    world_angular_velocity = getattr(robot.data, "root_ang_vel_w", None)
    yaw_rate = (world_angular_velocity if world_angular_velocity is not None
                else robot.data.root_ang_vel_b)[:, 2]
    episode_length = env.episode_length_buf

    if state is None:
        state = {
            "last_step": torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long),
            "target_yaw": yaw.clone(),
            "desired_rate": torch.zeros(env.num_envs, device=env.device),
            "previous_rate": torch.zeros(env.num_envs, device=env.device),
            "previous_yaw": yaw.clone(),
            "previous_actual_rate": torch.zeros(env.num_envs, device=env.device),
            "previous_episode_length": episode_length.clone(),
            "previous_terrain_type": terrain_types.clone(),
            "initialized": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        }
        env._one_policy_heading = state

    dirty = state["last_step"] != step
    reset = episode_length < state["previous_episode_length"]
    terrain_changed = terrain_types != state["previous_terrain_type"]
    initialize = dirty & on_ascent & (~state["initialized"] | reset | terrain_changed)
    state["target_yaw"][initialize] = (route["heading"] if route is not None else yaw)[initialize]
    state["initialized"][dirty & (reset | terrain_changed | ~on_ascent)] = False
    state["initialized"][initialize] = True
    state["desired_rate"][dirty & (reset | terrain_changed | ~on_ascent | ~active)] = 0.0
    restarted = dirty & (reset | terrain_changed)
    state["previous_rate"][restarted] = 0.0
    state["previous_yaw"][restarted] = yaw[restarted]
    state["previous_actual_rate"][restarted] = 0.0
    state["previous_yaw"][initialize] = yaw[initialize]
    state["previous_actual_rate"][initialize] = yaw_rate[initialize]

    dt = float(env.step_dt)
    yaw_acceleration = (yaw_rate - state["previous_actual_rate"]) / max(dt, 1.0e-6)
    desired_rate = state["desired_rate"]
    if active.any():
        max_delta = float(env.cfg.one_policy_heading.max_yaw_acceleration) * dt
        delta = (command[:, 2] - desired_rate).clamp(-max_delta, max_delta)
        desired_rate = torch.where(active & dirty, desired_rate + delta, desired_rate)
        state["desired_rate"] = desired_rate
        # OnePolicy's route controller supplies desired wz through the existing
        # command channel. The episode's reset heading remains the fixed target.

    error = wrap_angle(state["target_yaw"] - yaw)
    values = {
        "active": active,
        "error": torch.where(active, error, torch.zeros_like(error)),
        "yaw_acceleration": torch.where(active, yaw_acceleration, torch.zeros_like(yaw_acceleration)),
        "actual_rate": yaw_rate,
        "desired_rate": torch.where(active, state["desired_rate"], torch.zeros_like(state["desired_rate"])),
        "previous_yaw": yaw.clone(),
        "previous_actual_rate": yaw_rate.clone(),
        "previous_episode_length": episode_length.clone(),
        "previous_terrain_type": terrain_types.clone(),
    }
    for key, value in values.items():
        if key not in state:
            state[key] = torch.zeros_like(value)
        state[key][dirty] = value[dirty]
    state["last_step"][dirty] = step
    return state


def heading_error_observation(env):
    state = heading_state(env)
    return heading_error_features(state["error"]) * state["active"].float()[:, None]


def heading_error_penalty(env):
    state = heading_state(env)
    cfg = env.cfg.one_policy_heading
    return heading_error_cost(state["error"], cfg.heading_deadband, cfg.heading_scale) * state["active"].float()


def yaw_rate_tracking_penalty(env):
    state = heading_state(env)
    cfg = env.cfg.one_policy_heading
    return rate_tracking_cost(state["actual_rate"], state["desired_rate"], cfg.yaw_rate_scale) * state["active"].float()


def yaw_snap_penalty(env):
    state = heading_state(env)
    cfg = env.cfg.one_policy_heading
    return yaw_snap_cost(state["yaw_acceleration"], cfg.yaw_acceleration_deadband,
                         cfg.yaw_acceleration_scale) * state["active"].float()
