"""Isaac adapters for independent high-platform rewards and reset state."""
from __future__ import annotations

import math
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_from_euler_xyz

from .high_platform_core import (
    bounded_progress, curriculum_update, front_lift_with_rear_brace,
    platform_support, rear_lift_after_front_support, unsafe_orientation, update_ledger,
    update_pair_clearance,
    PLATFORM_CRITIC_CHANNELS,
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
        "front_loss_frames": torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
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
        "previous_wheel_bottom": torch.zeros((env.num_envs, 4, 3), device=env.device),
        "previous_valid": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        "clearance_active": torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.bool),
        "clearance_minimum": torch.zeros((env.num_envs, 4), device=env.device),
        "crossed": torch.zeros((env.num_envs, 4), device=env.device, dtype=torch.bool),
        "front_clearance_paid": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        "rear_clearance_paid": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        "front_clearance_event": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        "rear_clearance_event": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
        "rear_early_frames": torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
        "milestone_times": torch.full((env.num_envs, 6), -1., device=env.device),
        "pitch_abs_peak": torch.zeros(env.num_envs, device=env.device),
        "roll_abs_peak": torch.zeros(env.num_envs, device=env.device),
        "episode_start_step": torch.full((env.num_envs,), int(env.common_step_counter), device=env.device, dtype=torch.long),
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
    safe = ~platform_out_of_bounds(env) & ~base_contact & ~platform_bad_orientation(env)
    stable &= safe
    wheel_bottom = robot.data.body_pos_w[:, state["body_ids"], 2] - float(env.cfg.v11_perception.wheel_radius)
    ground_z = env.scene.env_origins[:, 2]
    front_pair_support = support[:, :2].all(dim=1) & safe
    previous_front_latched = state["front_latched"].clone()
    front_confirm_frames = max(1, math.ceil(task.front_support_time / env.step_dt))
    next_front_frames = torch.where(front_pair_support, state["front_frames"] + 1,
                                    torch.zeros_like(state["front_frames"]))
    next_front_latched = state["front_latched"] | (next_front_frames >= front_confirm_frames)
    front_event = next_front_latched & ~state["front_latched"]
    front_vertical_force = contacts.data.net_forces_w[:, state["sensor_ids"][:2], 2]
    rear_vertical_force = contacts.data.net_forces_w[:, state["sensor_ids"][2:], 2]
    front_potential, rear_share = front_lift_with_rear_brace(
        wheel_bottom[:, :2], ground_z, height + task.lift_clearance, front_vertical_force, rear_vertical_force,
        required_rear_share=task.minimum_rear_load_share,
    )
    relative_bottom = robot.data.body_pos_w[:, state["body_ids"]] - env.scene.env_origins[:, None, :]
    relative_bottom = relative_bottom.clone()
    relative_bottom[..., 2] -= float(env.cfg.v11_perception.wheel_radius)
    # Do not pay for paired squats far from the target or outside the deck.
    front_near = ((relative_bottom[:, :2, 0] >= platform.approach_distance - task.lift_approach_window)
                  & (relative_bottom[:, :2, 0] <= platform.approach_distance + task.landing_margin)
                  & (relative_bottom[:, :2, 1].abs() < generator.size[1] / 2 - task.landing_margin)).all(1)
    front_potential *= (safe & front_near & ~previous_front_latched).float()
    next_front_best = torch.maximum(state["front_best"], front_potential)
    front_delta = (next_front_best - state["front_best"]).clamp(0.0, 1.0)
    rear_potential, rear_lift = rear_lift_after_front_support(
        wheel_bottom[:, 2:], ground_z, height + task.lift_clearance,
        support[:, :2] & safe[:, None], next_front_latched,
    )
    next_rear_best = torch.maximum(state["rear_best"], rear_potential)
    rear_delta = (next_rear_best - state["rear_best"]).clamp(0.0, 1.0)
    premature_rear_lift = ((rear_lift.mean(dim=1) > task.premature_rear_lift_threshold)
                           & ~next_front_latched & ~front_pair_support).float()
    loss = previous_front_latched & ~front_pair_support & ~support[:, 2:].all(1)
    next_loss_frames = torch.where(loss, state["front_loss_frames"] + 1,
                                   torch.zeros_like(state["front_loss_frames"]))
    support_lost_event = (next_loss_frames >= math.ceil(task.front_support_loss_time / env.step_dt))
    support_lost_event &= (previous_front_latched
                          & ~state["front_support_lost_latched"] & ~state["success"])
    active, minimum, crossed = update_pair_clearance(
        state['previous_wheel_bottom'], relative_bottom, height, platform.approach_distance,
        float(env.cfg.v11_perception.wheel_radius), generator.size[1] / 2,
        task.lift_clearance, state['previous_valid'], state['clearance_active'],
        state['clearance_minimum'], state['crossed'],
    )
    front_clear = crossed[:, :2].all(1) & safe
    # Rear push-off is allowed before landing. Rear transfer credit requires
    # a genuine front support phase; geometry is still recorded during flight.
    rear_clear = crossed[:, 2:].all(1) & next_front_latched & front_pair_support
    state['front_clearance_event'][dirty] = (front_clear & ~state['front_clearance_paid'])[dirty]
    state['rear_clearance_event'][dirty] = (rear_clear & ~state['rear_clearance_paid'])[dirty]
    state['front_clearance_paid'][dirty] |= front_clear[dirty]
    state['rear_clearance_paid'][dirty] |= rear_clear[dirty]
    state['clearance_active'][dirty] = active[dirty]
    state['clearance_minimum'][dirty] = minimum[dirty]
    state['crossed'][dirty] = crossed[dirty]
    state['previous_wheel_bottom'][dirty] = relative_bottom[dirty]
    state['previous_valid'][dirty] = True
    state['front_loss_frames'][dirty] = next_loss_frames[dirty]
    state['rear_early_frames'][dirty] += premature_rear_lift[dirty].long()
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
    milestones = torch.stack((next_front_best >= 1. - 1.e-6, state['front_clearance_paid'],
                              next_front_latched, next_rear_best >= 1. - 1.e-6,
                              state['rear_clearance_paid'], state['success']), dim=1)
    first = milestones & (state['milestone_times'] < 0) & dirty[:, None]
    # Do not use episode_length_buf: RSL may randomize it at training startup.
    # Timestamp from an actual reset, including the approach, in control seconds.
    times = (step - state['episode_start_step']).float()[:, None] * env.step_dt
    state['milestone_times'] = torch.where(first, times, state['milestone_times'])
    gravity = robot.data.projected_gravity_b
    roll = torch.atan2(-gravity[:, 1], -gravity[:, 2]).abs()
    pitch = torch.asin(gravity[:, 0].clamp(-1., 1.)).abs()
    state['roll_abs_peak'][dirty] = torch.maximum(state['roll_abs_peak'], roll)[dirty]
    state['pitch_abs_peak'][dirty] = torch.maximum(state['pitch_abs_peak'], pitch)[dirty]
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


def front_pair_clearance_reward(env):
    return platform_state(env)["front_clearance_event"].float() / env.step_dt


def rear_pair_clearance_reward(env):
    return platform_state(env)["rear_clearance_event"].float() / env.step_dt


def platform_shaping_paid(env, state):
    """Actual weighted shaping budget earned so far; events are paid once."""
    paid = torch.zeros(env.num_envs, device=env.device)
    for term_name, key in (
        ('rear_braced_front_lift', 'front_best'), ('front_pair_clearance', 'front_clearance_paid'),
        ('front_pair_support', 'front_latched'), ('rear_lift_after_front_support', 'rear_best'),
        ('rear_pair_clearance', 'rear_clearance_paid'),
    ):
        term = getattr(env.cfg.rewards, term_name, None)
        if term is not None:
            paid += float(term.weight) * state[key].float()
    return paid


def incomplete_platform_settlement(env):
    """Partially reclaim unsuccessful shaping, preserving graded exploration.

    OnePolicy retains half (at most 4.5) before its separate 5-point failure
    cost. This is bounded event shaping, not potential-based policy invariance;
    discounted returns must still be monitored for partial-attempt farming.
    """
    state = platform_state(env)
    incomplete = ((env.termination_manager.terminated | env.termination_manager.time_outs)
                  & ~state['success'])
    retention = float(getattr(env.cfg.high_platform, 'incomplete_shaping_retention', 0.0))
    if not 0 <= retention <= 1:
        raise ValueError('Invalid incomplete platform shaping retention')
    return -(1.0 - retention) * platform_shaping_paid(env, state) * incomplete.float() / env.step_dt


def platform_episode_metrics(env, ids):
    """Independent milestones show whether lift, crossing or support is stuck."""
    state = getattr(env, '_high_platform_state', None)
    if state is None:
        return {}
    metrics = {f'platform_{key}': state[key][ids].float() for key in (
        'front_best', 'front_clearance_paid', 'front_latched', 'rear_best',
        'rear_clearance_paid', 'front_support_lost_latched', 'success')}
    metrics['platform_early_rear_lift_seconds'] = state['rear_early_frames'][ids].float() * env.step_dt
    metrics['platform_final_supported_wheels'] = state['support'][ids].float().sum(1)
    metrics['platform_final_stable_seconds'] = state['frames'][ids].float() * env.step_dt
    metrics['platform_front_lift_complete'] = (state['front_best'][ids] >= 1. - 1.e-6).float()
    metrics['platform_rear_lift_complete'] = (state['rear_best'][ids] >= 1. - 1.e-6).float()
    metrics['platform_pitch_abs_peak_rad'] = state['pitch_abs_peak'][ids]
    metrics['platform_roll_abs_peak_rad'] = state['roll_abs_peak'][ids]
    if hasattr(env.cfg, 'rewards'):
        metrics['platform_shaping_earned_return'] = platform_shaping_paid(env, state)[ids]
    for index, name in enumerate(('front_lift', 'front_crossing', 'front_support',
                                   'rear_lift', 'rear_crossing', 'success')):
        metrics[f'milestone_time_{name}'] = state['milestone_times'][ids, index]
    return metrics


def platform_critic_context(env):
    """Privileged current ledger/timers/path history, zero on non-platforms.

    State advances once per control step via platform_state's shared cache.
    The actor's 63D input is untouched. No observation modifies reward credit.
    """
    state = platform_state(env)
    terrain = env.scene.terrain
    ids = torch.as_tensor(env.cfg.high_platform.terrain_type_ids, device=env.device)
    mask = (terrain.terrain_types[:, None] == ids[None, :]).any(1)
    _, cfg = _terrain_cfg(env)
    heights = torch.tensor(cfg.height_levels, device=env.device)[terrain.terrain_levels]
    task = env.cfg.high_platform
    elapsed = (int(env.common_step_counter) - state['episode_start_step']).float() * env.step_dt
    rel_x = env.scene['robot'].data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    scalars = [mask.float(), (elapsed / float(env.cfg.episode_length_s)).clamp(0, 1),
               heights, cfg.approach_distance - rel_x]
    scalars += [state[key].float() for key in ('front_best', 'rear_best', 'front_latched',
                'front_support_lost_latched', 'front_clearance_paid', 'rear_clearance_paid', 'success')]
    scalars += [(state[key].float() * env.step_dt / duration).clamp(0, 1)
                for key, duration in (('front_frames', task.front_support_time),
                                       ('front_loss_frames', task.front_support_loss_time),
                                       ('frames', task.support_time))]
    scalars += [state['previous_valid'].float()]
    vectors = [state[key].float() for key in ('support', 'crossed', 'clearance_active', 'clearance_minimum')]
    vectors.append(state['previous_wheel_bottom'].flatten(1))
    output = torch.cat((torch.stack(scalars, 1), *vectors), dim=1)
    output = torch.where(mask[:, None], output, torch.zeros_like(output))
    if output.shape[1] != len(PLATFORM_CRITIC_CHANNELS) or not torch.isfinite(output).all():
        raise RuntimeError('Invalid platform critic context ABI/nonfinite state')
    return output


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
    for key in ("best", "frames", "success", "event", "delta", "front_frames", "front_latched", "front_loss_frames",
                "front_event", "front_support_lost_event", "front_support_lost_latched", "front_best",
                "front_delta", "rear_best", "rear_delta", "rear_load_share", "premature_rear_lift", "support",
                "previous_wheel_bottom", "previous_valid", "clearance_active", "clearance_minimum", "crossed",
                "front_clearance_paid", "rear_clearance_paid", "front_clearance_event", "rear_clearance_event",
                "rear_early_frames"):
        state[key][ids] = 0
    state['milestone_times'][ids] = -1.
    state['roll_abs_peak'][ids] = 0.
    state['pitch_abs_peak'][ids] = 0.
    state['episode_start_step'][ids] = int(env.common_step_counter)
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
