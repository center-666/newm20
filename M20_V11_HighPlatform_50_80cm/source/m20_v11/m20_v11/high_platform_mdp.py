"""Isaac adapters for independent high-platform rewards and reset state."""
from __future__ import annotations

import math
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz

from .high_platform_core import (
    bounded_progress, curriculum_update, front_lift_with_rear_brace,
    platform_support, rear_lift_after_front_support, unsafe_orientation, update_ledger,
)


def _ids(env, env_ids):
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(env.num_envs, device=env.device)[env_ids or slice(None)]
    return torch.as_tensor(env_ids, dtype=torch.long, device=env.device)


def _terrain_cfg(env):
    cfg = env.scene.terrain.cfg.terrain_generator
    mixed = bool(getattr(env.cfg, "one_policy_mixed_terrain", False))
    if "high_platform" not in cfg.sub_terrains or (not mixed and len(cfg.sub_terrains) != 1):
        raise RuntimeError("High-platform task requires its own single-platform terrain generator")
    platform = cfg.sub_terrains["high_platform"]
    if cfg.num_rows != len(platform.height_levels) or tuple(cfg.difficulty_range) != (0.0, 1.0):
        raise RuntimeError("Terrain row count/difficulty range no longer matches the height schedule")
    return cfg, platform


def _initialize(env):
    if hasattr(env, "_high_platform_state"):
        return env._high_platform_state
    robot = env.scene["robot"]
    contacts = env.scene.sensors["contact_forces"]
    bodies, sensors = [], []
    for name in ("fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"):
        body, body_names = robot.find_bodies(name)
        sensor, sensor_names = contacts.find_bodies(name)
        if len(body) != 1 or body_names != [name] or len(sensor) != 1 or sensor_names != [name]:
            raise RuntimeError(f"High-platform task cannot resolve wheel/contact body {name}")
        bodies.append(body[0]); sensors.append(sensor[0])
    base_ids, base_names = contacts.find_bodies("base_link")
    if len(base_ids) != 1 or base_names != ["base_link"]:
        raise RuntimeError("High-platform task cannot resolve base contact body")
    state = {
        "body_ids": bodies, "sensor_ids": sensors, "base_sensor_id": base_ids[0],
        "last_step": torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long),
        "best": torch.zeros(env.num_envs, device=env.device),
        "frames": torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
        "success": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        "event": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        "delta": torch.zeros(env.num_envs, device=env.device),
        "front_frames": torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
        "front_latched": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        "front_event": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        "front_support_lost_event": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        "front_support_lost_latched": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        "front_best": torch.zeros(env.num_envs, device=env.device),
        "front_delta": torch.zeros(env.num_envs, device=env.device),
        "rear_best": torch.zeros(env.num_envs, device=env.device),
        "rear_delta": torch.zeros(env.num_envs, device=env.device),
        "rear_load_share": torch.zeros(env.num_envs, device=env.device),
        "premature_rear_lift": torch.zeros(env.num_envs, device=env.device),
        "wins": torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
        "losses": torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
        "support": torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.bool),
    }
    env._high_platform_state = state
    return state


def platform_state(env):
    state = _initialize(env)
    step = int(env.common_step_counter)
    dirty = state["last_step"] != step
    if not dirty.any():
        return state
    task = env.cfg.high_platform
    generator, platform = _terrain_cfg(env)
    heights = torch.tensor(platform.height_levels, device=env.device)
    height = heights[env.scene.terrain.terrain_levels]
    robot = env.scene["robot"]
    contacts = env.scene.sensors["contact_forces"]
    support, stable = platform_support(
        robot.data.body_pos_w[:, state["body_ids"]], contacts.data.net_forces_w[:, state["sensor_ids"]],
        robot.data.root_pos_w, robot.data.projected_gravity_b, robot.data.root_lin_vel_w,
        env.scene.env_origins, height, platform.approach_distance,
        generator.size[0] - platform.back_margin - platform.face_x,
        generator.size[1] / 2, wheel_radius=env.cfg.v11_perception.wheel_radius,
        margin=task.landing_margin, height_tolerance=task.support_height_tolerance,
        min_force=task.support_force, min_base_clearance=task.min_base_clearance,
        stable_speed=task.stable_speed,
    )
    base_contact = torch.linalg.vector_norm(contacts.data.net_forces_w[:, state["base_sensor_id"]], dim=1) > 1.0
    stable &= ~platform_out_of_bounds(env) & ~base_contact & ~platform_bad_orientation(env)
    wheel_bottom = robot.data.body_pos_w[:, state["body_ids"], 2] - float(env.cfg.v11_perception.wheel_radius)
    ground_z = env.scene.env_origins[:, 2]
    front_pair_support = support[:, :2].all(dim=1) & ~base_contact
    previous_front_latched = state["front_latched"].clone()
    front_confirm_frames = max(1, math.ceil(task.front_support_time / env.step_dt))
    next_front_frames = torch.where(front_pair_support, state["front_frames"] + 1,
                                    torch.zeros_like(state["front_frames"]))
    next_front_latched = state["front_latched"] | (next_front_frames >= front_confirm_frames)
    front_event = next_front_latched & ~state["front_latched"]
    front_vertical_force = contacts.data.net_forces_w[:, state["sensor_ids"][:2], 2]
    rear_vertical_force = contacts.data.net_forces_w[:, state["sensor_ids"][2:], 2]
    front_potential, rear_share = front_lift_with_rear_brace(
        wheel_bottom[:, :2], ground_z, height, front_vertical_force, rear_vertical_force,
        required_rear_share=task.minimum_rear_load_share,
    )
    next_front_best = torch.maximum(state["front_best"], front_potential)
    front_delta = (next_front_best - state["front_best"]).clamp(0.0, 1.0)
    rear_potential, rear_lift = rear_lift_after_front_support(
        wheel_bottom[:, 2:], ground_z, height, support[:, :2] & ~base_contact[:, None], next_front_latched,
    )
    next_rear_best = torch.maximum(state["rear_best"], rear_potential)
    rear_delta = (next_rear_best - state["rear_best"]).clamp(0.0, 1.0)
    premature_rear_lift = ((rear_lift.mean(dim=1) > task.premature_rear_lift_threshold)
                           & ~next_front_latched & ~front_pair_support).float()
    support_lost_event = (previous_front_latched & ~front_pair_support
                          & ~state["front_support_lost_latched"] & ~state["success"])
    state["front_frames"][dirty] = next_front_frames[dirty]
    state["front_latched"][dirty] = next_front_latched[dirty]
    state["front_event"][dirty] = front_event[dirty]
    state["front_support_lost_event"][dirty] = support_lost_event[dirty]
    state["front_support_lost_latched"][dirty] |= support_lost_event[dirty]
    state["front_best"][dirty] = next_front_best[dirty]
    state["front_delta"][dirty] = front_delta[dirty]
    state["rear_best"][dirty] = next_rear_best[dirty]
    state["rear_delta"][dirty] = rear_delta[dirty]
    state["rear_load_share"][dirty] = rear_share[dirty]
    state["premature_rear_lift"][dirty] = premature_rear_lift[dirty]
    potential = bounded_progress(robot.data.root_pos_w, env.scene.env_origins, height, support,
                                 platform.approach_distance, float(robot.cfg.init_state.pos[2]))
    updated = update_ledger(state["best"], state["frames"], state["success"], potential, stable,
                            math.ceil(task.support_time / env.step_dt))
    for key, value in zip(("best", "frames", "success", "event", "delta"), updated):
        state[key][dirty] = value[dirty]
    state["support"][dirty] = support[dirty]
    state["last_step"][dirty] = step
    return state


def platform_success(env):
    return platform_state(env)["success"]


def platform_success_reward(env):
    # RewardManager multiplies by dt: total event payout is the configured weight.
    return platform_state(env)["event"].float() / env.step_dt


def platform_progress_reward(env):
    return platform_state(env)["delta"] / env.step_dt


def rear_braced_front_lift_reward(env):
    return platform_state(env)["front_delta"] / env.step_dt


def front_support_event_reward(env):
    return platform_state(env)["front_event"].float() / env.step_dt


def front_support_loss_penalty(env):
    return platform_state(env)["front_support_lost_event"].float() / env.step_dt


def rear_lift_after_front_reward(env):
    return platform_state(env)["rear_delta"] / env.step_dt


def premature_rear_lift_penalty(env):
    return platform_state(env)["premature_rear_lift"]


def failed_episode(env):
    return env.termination_manager.terminated & ~platform_success(env)


def platform_out_of_bounds(env):
    _, platform = _terrain_cfg(env)
    rel = env.scene["robot"].data.root_pos_w - env.scene.env_origins
    return ((rel[:, 1].abs() > env.cfg.high_platform.route_half_width)
            | (rel[:, 0] < -0.75)
            | (rel[:, 0] > platform.approach_distance + 3.0)
            | ~torch.isfinite(rel).all(dim=1))


def platform_bad_orientation(env):
    return unsafe_orientation(env.scene["robot"].data.projected_gravity_b,
                              env.cfg.high_platform.max_roll, env.cfg.high_platform.max_pitch)


def reset_before_platform(env, env_ids, asset_cfg=SceneEntityCfg("robot")):
    """Spawn on lower ground at +X approach, never on the raised surface."""
    ids = _ids(env, env_ids)
    if ids.numel() == 0:
        return
    _terrain_cfg(env)
    robot = env.scene[asset_cfg.name]
    root = robot.data.default_root_state[ids].clone()
    root[:, :3] += env.scene.env_origins[ids]
    root[:, 0] += torch.empty(len(ids), device=env.device).uniform_(-0.10, 0.10)
    root[:, 1] += torch.empty(len(ids), device=env.device).uniform_(-0.12, 0.12)
    root[:, 2] += 0.02
    yaw = torch.empty(len(ids), device=env.device).uniform_(-0.05, 0.05)
    root[:, 3:7] = quat_from_euler_xyz(torch.zeros_like(yaw), torch.zeros_like(yaw), yaw)
    root[:, 7:13] = 0.0
    robot.write_root_pose_to_sim(root[:, :7], env_ids=ids)
    robot.write_root_velocity_to_sim(root[:, 7:13], env_ids=ids)
    state = _initialize(env)
    for key in ("best", "frames", "success", "event", "delta", "front_frames", "front_latched",
                "front_event", "front_support_lost_event", "front_support_lost_latched", "front_best",
                "front_delta", "rear_best", "rear_delta", "rear_load_share", "premature_rear_lift", "support"):
        state[key][ids] = 0
    state["last_step"][ids] = -1
    # Ensure V11 perceives the new episode even when reset and observation share
    # a common step. Its own episode-length reset handles the landing ledger.
    env._v11_last_step = -1
    for name in ("_v11_feature_ring", "_v11_last_feature", "_v11_confirm_count",
                 "_v11_invalid_count", "_v11_tracked_feature"):
        if hasattr(env, name):
            getattr(env, name)[ids] = 0


def platform_curriculum(env, env_ids):
    """Two stable successes promote, three failures demote; never random-wrap."""
    ids = _ids(env, env_ids)
    generator, platform = _terrain_cfg(env)
    state = getattr(env, "_high_platform_state", None)
    terrain = env.scene.terrain
    success_rate = torch.zeros((), device=env.device)
    front_support_rate = torch.zeros((), device=env.device)
    rear_lift_progress = torch.zeros((), device=env.device)
    rear_load_share = torch.zeros((), device=env.device)
    if state is not None:
        ids = ids[env.episode_length_buf[ids] > 0]
        if ids.numel():
            success_rate = state["success"][ids].float().mean()
            front_support_rate = state["front_latched"][ids].float().mean()
            rear_lift_progress = state["rear_best"][ids].mean()
            rear_load_share = state["rear_load_share"][ids].mean()
            level, wins, losses, up, down = curriculum_update(
                terrain.terrain_levels[ids], state["success"][ids], state["wins"][ids],
                state["losses"][ids], generator.num_rows,
                env.cfg.high_platform.promote_after, env.cfg.high_platform.demote_after,
            )
            state["wins"][ids], state["losses"][ids] = wins, losses
            # up is false at the final row, so Isaac's last-level randomization
            # cannot silently replace the required 80 cm evaluation row.
            terrain.update_env_origins(ids, up, down)
            if not torch.equal(terrain.terrain_levels[ids], level):
                raise RuntimeError("Terrain curriculum applied an unexpected level transition")
    heights = torch.tensor(platform.height_levels, device=env.device)[terrain.terrain_levels]
    return {"height_m": heights.mean(), "level": terrain.terrain_levels.float().mean(),
            "success_rate": success_rate, "front_support_rate": front_support_rate,
            "rear_lift_progress": rear_lift_progress, "rear_load_share": rear_load_share}
