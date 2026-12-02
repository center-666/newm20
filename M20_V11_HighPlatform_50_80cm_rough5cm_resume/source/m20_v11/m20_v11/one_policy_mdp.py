"""Terrain dispatch for a single policy; terrain labels never enter its actor."""
from functools import wraps
import torch

from . import high_platform_mdp as hp
from .one_policy_curriculum import (
    DIAGNOSTIC_REWARD_TERMS,
    GROUPS,
    STAGE_GATES,
    STAGE_LEVEL_CAPS,
    TerrainSchedule,
    STAIR_HEIGHTS,
    PLATFORM_ROW_HEIGHTS,
)
from .one_policy_heading import reset_heading_state, wrap_angle
from .one_policy_diagnostics import TrainingDiagnostics
from .one_policy_commands import sample_profiles, slew_command, phase_modes, heading_hold_rate
from .tasks.manager_based.locomotion.velocity.mdp.commands import UniformThresholdVelocityCommand
from .tasks.manager_based.locomotion.velocity.mdp.curriculums import v11_teacher_gated_terrain_levels
from .tasks.manager_based.locomotion.velocity.mdp.events import v10_reset_root_state_stair_conditioned
from .tasks.manager_based.locomotion.velocity.mdp.rewards import update_gait_level_from_terrain_mean
from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state


def platform_mask(env):
    types = env.scene.terrain.terrain_types
    ids = torch.as_tensor(env.cfg.high_platform.terrain_type_ids, device=types.device, dtype=types.dtype)
    return (types[:, None] == ids[None, :]).any(dim=1)


def _publish_gate(kind, original, gated):
    # Isaac/Hydra serializes term callables as module:qualname.  A closure
    # retaining the original module/name would deserialize without its gate.
    name = f"_{kind}_{original.__module__.replace('.', '_')}_{original.__name__}"
    gated.__module__ = __name__
    gated.__name__ = name
    gated.__qualname__ = name
    globals()[name] = gated
    return gated


def only_platform(func):
    @wraps(func)
    def gated(env, **kwargs):
        value = func(env, **kwargs)
        mask = platform_mask(env)
        return value & mask if value.dtype == torch.bool else value * mask.to(value.dtype)
    return _publish_gate("platform", func, gated)


def only_non_platform(func):
    @wraps(func)
    def gated(env, **kwargs):
        value = func(env, **kwargs)
        mask = ~platform_mask(env)
        return value & mask if value.dtype == torch.bool else value * mask.to(value.dtype)
    return _publish_gate("non_platform", func, gated)


def platform_phase_scale(func, climb_scale):
    """Keep other terrains identical; relax only the platform climb phase."""
    @wraps(func)
    def gated(env, **kwargs):
        value = func(env, **kwargs)
        phase = env.command_manager.get_term('base_velocity').phase_mode
        climbing = platform_mask(env) & (phase == 5)
        factor = torch.where(climbing, climb_scale, 1.0).to(value.dtype)
        return value * factor
    return _publish_gate(f'platform_climb_scale_{int(climb_scale*100)}', func, gated)


def platform_reset_material(env, ids):
    """Cap platform restitution after startup randomization, undo on exit.

    A single shared terrain material cannot isolate per-terrain restitution.
    Change only the selected robot collision-shape materials instead.
    """
    robot = env.scene['robot']
    view = robot.root_physx_view
    state = getattr(env, '_one_policy_material', None)
    if state is None:
        original = view.get_material_properties().clone()
        state = {'original': original, 'platform': torch.zeros(env.num_envs, dtype=torch.bool)}
        env._one_policy_material = state
    cpu_ids = ids.detach().cpu().long()
    target = platform_mask(env)[ids].detach().cpu()
    # Initial platform environments also need their original randomized
    # restitution capped, despite having no previous episode.
    changed = (state['platform'][cpu_ids] != target) | target
    selected = cpu_ids[changed]
    if not selected.numel():
        return
    materials = view.get_material_properties().clone()
    materials[selected] = state['original'][selected]
    platform_ids = cpu_ids[target]
    materials[platform_ids, :, 2] = materials[platform_ids, :, 2].clamp(max=.05)
    view.set_material_properties(materials, selected)
    state['platform'][cpu_ids] = target


def scale_on_rough(func, scale):
    """Scale soft reward terms on boxes/gravel without weakening safety limits."""
    @wraps(func)
    def gated(env, *args, **kwargs):
        value = func(env, *args, **kwargs)
        terrain_types = env.scene.terrain.terrain_types
        columns = torch.as_tensor(
            env.cfg.one_policy_columns["rough"], device=terrain_types.device, dtype=terrain_types.dtype
        )
        rough = (terrain_types[:, None] == columns[None, :]).any(dim=1)
        factor = torch.where(rough, scale, 1.0).to(dtype=value.dtype)
        return value * factor

    return _publish_gate(f"rough_scale_{int(round(scale * 100))}", func, gated)


def only_non_platform_event(func):
    @wraps(func)
    def gated(env, env_ids, **kwargs):
        ids = (torch.arange(env.num_envs, device=env.device) if env_ids is None
               else torch.as_tensor(env_ids, device=env.device, dtype=torch.long))
        ids = ids[~platform_mask(env)[ids]]
        if ids.numel():
            return func(env, ids, **kwargs)
    return _publish_gate("non_platform_event", func, gated)


def only_stair_climb(func):
    @wraps(func)
    def gated(env, **kwargs):
        value = func(env, **kwargs)
        mask = env.command_manager.get_term("base_velocity").phase_mode == 3
        return value * mask.to(value.dtype)
    return _publish_gate("stair_climb", func, gated)


def stair_direction_mask(env, ascending=True):
    types = env.scene.terrain.terrain_types
    cfg = env.cfg.v11_perception
    up_ids = torch.as_tensor(cfg.ascending_stair_terrain_type_ids, device=types.device)
    up = (types[:, None] == up_ids[None, :]).any(1)
    if ascending:
        return up
    stair_ids = torch.as_tensor(cfg.stair_terrain_type_ids, device=types.device)
    return (types[:, None] == stair_ids[None, :]).any(1) & ~up


def only_stair_direction(func, ascending=True):
    @wraps(func)
    def gated(env, **kwargs):
        value = func(env, **kwargs)
        mask = stair_direction_mask(env, ascending)
        return value & mask if value.dtype == torch.bool else value * mask.to(value.dtype)
    return _publish_gate('ascending_stairs' if ascending else 'descending_stairs', func, gated)


def stair_physical_completion_reward(env):
    """One payment for each locked physical riser, including the first."""
    event = v11_state(env)['landing']['landing_event']
    return (event & stair_direction_mask(env)).float() / env.step_dt


def stair_alternating_bonus(env):
    event = v11_state(env)['landing']['alternating_completion_event']
    return (event & stair_direction_mask(env)).float() / env.step_dt


def stair_top_success_reward(env):
    event = v11_state(env)['landing']['platform_exit_event']
    return (event & stair_direction_mask(env)).float() / env.step_dt


def entry_hesitation(env):
    """Bounded cost for commanded straight progress stalled before first riser."""
    route = env._one_policy_route
    now = int(env.common_step_counter)
    if route.get("hesitation_step", -1) == now:
        return route["hesitation_cost"]
    term = env.command_manager.get_term("base_velocity")
    cmd = term.command
    heading = route["heading"]
    speed = (env.scene["robot"].data.root_lin_vel_w[:, :2]
             * torch.stack((heading.cos(), heading.sin()), 1)).sum(1)
    landing = getattr(env, "_v11_landing", None)
    started = (landing["sequence_started"] if landing is not None
               else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device))
    gate = ((term.phase_mode == 2) | (term.phase_mode == 3)) & ~started
    gate &= (cmd[:, 0] > .1) & (cmd[:, 1].abs() < .05) & (cmd[:, 2].abs() < .05)
    clock = route.setdefault("hesitation_time", torch.zeros(env.num_envs, device=env.device))
    route["hesitation_time"] = torch.where(gate & (speed < .03), clock + env.step_dt, torch.zeros_like(clock))
    cost = ((route["hesitation_time"] - 1.5) / 1.5).clamp(0, 1)
    route.update(hesitation_step=now, hesitation_cost=cost)
    return cost


@wraps(v10_reset_root_state_stair_conditioned)
def mixed_reset(env, env_ids, **kwargs):
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    platform_reset_material(env, ids)
    is_platform = platform_mask(env)[ids]
    regular, platform = ids[~is_platform], ids[is_platform]
    if regular.numel():
        depths = getattr(env.cfg, "one_policy_stair_depths", None)
        if depths is None:
            v10_reset_root_state_stair_conditioned(env, regular, **kwargs)
        else:
            table = torch.tensor(depths, device=env.device)
            for depth in table[env.scene.terrain.terrain_types[regular]].unique():
                selected = regular[table[env.scene.terrain.terrain_types[regular]] == depth]
                params = dict(kwargs)
                stage = getattr(getattr(env, "_one_policy_schedule", None), "stage", 0)
                # Easier initial approaches prevent learning yaw avoidance at a
                # badly aligned entry. Expand alignment perturbations later.
                params["stair_distance_range"] = (.65, .95) if stage <= 3 else (.9, 1.4)
                params["stair_lateral_range"] = (-.10, .10) if stage <= 3 else (-.20, .20)
                params["stair_yaw_jitter_range"] = (-.05, .05) if stage <= 3 else (-.15, .15)
                v10_reset_root_state_stair_conditioned(env, selected, stair_step_width=float(depth), **params)
    if platform.numel():
        hp.reset_before_platform(env, platform)
    if hasattr(env, "_one_policy_history"):
        env._one_policy_history.reset(ids)
    if hasattr(env, "_one_policy_elevation"):
        env._one_policy_elevation.reset(ids)
    reset_heading_state(env, ids)
    if hasattr(env.cfg, "one_policy_columns"):
        initialize_route(env, ids)


# Preserve the original signature for manager validation while keeping a
# stable import path for configuration serialization.
mixed_reset.__module__ = __name__
mixed_reset.__name__ = mixed_reset.__qualname__ = "mixed_reset"


def initialize_route(env, ids):
    robot = env.scene["robot"]
    pos = robot.data.root_pos_w
    w, x, y, z = robot.data.root_quat_w.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    if not hasattr(env, "_one_policy_route"):
        env._one_policy_route = {
            "heading": yaw.clone(), "origin": pos[:, :2].clone(),
            "entry": pos[:, :2].clone(),
            "stair_entered": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            "platform_entered": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            "exited": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
            "episode_start_step": torch.full((env.num_envs,), int(env.common_step_counter),
                                               dtype=torch.long, device=env.device),
        }
    route = env._one_policy_route
    route.setdefault('episode_start_step', torch.full((env.num_envs,), int(env.common_step_counter),
                                                      dtype=torch.long, device=env.device))
    route['episode_start_step'][ids] = int(env.common_step_counter)
    types = env.scene.terrain.terrain_types[ids]
    ascending = torch.tensor(env.cfg.v11_perception.ascending_stair_terrain_type_ids, device=env.device)
    ascent = (types[:, None] == ascending[None, :]).any(1)
    platform = platform_mask(env)[ids]
    heading = yaw[ids].clone()
    # Preserve the actual initial nose direction as this episode's route target.
    heading[platform] = 0.0  # platform face is world +X aligned
    distance = torch.zeros(len(ids), device=env.device)
    if hasattr(env, "_v10_stair_reset_distance"):
        distance[ascent] = env._v10_stair_reset_distance[ids[ascent]]
    route["heading"][ids] = heading
    route["origin"][ids] = pos[ids, :2]
    direction = torch.stack((heading.cos(), heading.sin()), 1)
    route["entry"][ids] = pos[ids, :2] + direction * distance[:, None]
    route["entry"][ids[platform]] = env.scene.env_origins[ids[platform], :2] + pos.new_tensor([1.25, 0.0])
    for key in ("stair_entered", "platform_entered", "exited"):
        route[key][ids] = False
    if "hesitation_time" in route:
        route["hesitation_time"][ids] = 0
        route["hesitation_step"] = -1
    # Always invalidate per-episode ledgers, including contact-based protection.
    for key in ("_v11_last_episode_length",):
        if hasattr(env, key):
            getattr(env, key)[ids] = 1
    env._v11_last_step = -1
    guard = getattr(env, "_multi_terrain_guard", None)
    if guard is not None:
        guard["last_step"][ids] = -1
        for key in ("lift_frames", "skip_frames", "episode_violation", "descent_completions", "seen", "flat_frames", "recovery_frames"):
            guard[key][ids] = 0
    progress = getattr(env, "_stair_progress", None)
    if progress is not None:
        progress.reset(ids)


def phase_command_mode(env):
    route = env._one_policy_route
    yaw = route["heading"]
    direction = torch.stack((yaw.cos(), yaw.sin()), 1)
    distance = ((route["entry"] - env.scene["robot"].data.root_pos_w[:, :2]) * direction).sum(1)
    guard = getattr(env, "_multi_terrain_guard", None)
    if guard is not None:
        landing = getattr(env, "_v11_landing", None)
        types = env.scene.terrain.terrain_types
        stair_ids = torch.as_tensor(env.cfg.one_policy_columns["stairs"], device=env.device)
        stairs = (types[:, None] == stair_ids[None, :]).any(1)
        asc_ids = torch.as_tensor(env.cfg.v11_perception.ascending_stair_terrain_type_ids, device=env.device)
        ascent = (types[:, None] == asc_ids[None, :]).any(1)
        top = landing["platform_confirmed"] if landing is not None else torch.zeros_like(stairs)
        complete = torch.where(ascent, top, guard["descent_completions"] >= 2)
        # Seeing an edge then turning the sensor away before entry is not exit.
        route["exited"] |= (guard["recovery_frames"] > 0) & (~stairs | (route["stair_entered"] & complete))
    mode, route["stair_entered"], route["platform_entered"] = phase_modes(
        env.scene.terrain.terrain_types, env.cfg.one_policy_columns, distance,
        route["stair_entered"], route["platform_entered"], route["exited"])
    return mode


def mixed_curriculum(env, env_ids):
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    terrain = env.scene.terrain
    if not hasattr(env, "_one_policy_schedule"):
        env._one_policy_schedule = TerrainSchedule(env.num_envs, env.device, env.cfg.one_policy_columns)
    schedule = env._one_policy_schedule
    if not hasattr(env, '_one_policy_diagnostics'):
        env._one_policy_diagnostics = TrainingDiagnostics()
    terrain_names = env.cfg.one_policy_column_names
    schedule.register_terrain_types(terrain_names)
    if ids.numel() == 0:
        return schedule.diagnostic_state(terrain.terrain_types, terrain.terrain_levels, terrain_names)
    # Evaluate completed episodes before changing the column or clearing state.
    completed = ids[env.episode_length_buf[ids] > 0]
    if completed.numel():
        types = terrain.terrain_types[completed]
        duration = (env.episode_length_buf[completed].float() * env.step_dt).clamp_min(env.step_dt)
        sums = env.reward_manager._episode_sums
        lin = sums["track_lin_vel_xy_exp"][completed] / (5.0 * duration)
        yaw = sums["track_ang_vel_z_exp"][completed] / (3.0 * duration)
        tracking_score = 0.7 * lin + 0.3 * yaw
        tracking_pass = tracking_score >= 0.50
        timed_out = env.termination_manager.time_outs[completed]
        terminated = env.termination_manager.terminated[completed]
        locomotion_success = timed_out & ~terminated & tracking_pass
        for key in ("flat", "rough", "slope"):
            group = torch.as_tensor(schedule.columns[key], device=env.device, dtype=types.dtype)
            selected = (types[:, None] == group[None, :]).any(dim=1)
            if selected.any():
                schedule.observe(key, locomotion_success[selected].detach().cpu().tolist())
        ascending = torch.as_tensor(env.cfg.v11_perception.ascending_stair_terrain_type_ids,
                                    device=env.device, dtype=types.dtype)
        level = terrain.terrain_levels[completed]
        ascent = (types[:, None] == ascending[None, :]).any(dim=1)
        landing = getattr(env, "_v11_landing", None)
        guard = getattr(env, "_multi_terrain_guard", None)
        if landing is not None and guard is not None:
            ascent_success = landing["platform_confirmed"][completed]
            ascent_success &= ~landing["episode_front_collision"][completed]
            ascent_success &= ~guard["episode_violation"][completed] & ~terminated
            descent_success = guard["descent_completions"][completed] >= 2
            descent_success &= ~guard["episode_violation"][completed] & ~terminated
        else:
            ascent_success = torch.zeros_like(terminated)
            descent_success = torch.zeros_like(terminated)
        v11_duration = float(env.max_episode_length_s)
        v11_lin_weight = abs(env.reward_manager.get_term_cfg('track_lin_vel_xy_exp').weight)
        v11_yaw_weight = abs(env.reward_manager.get_term_cfg('track_ang_vel_z_exp').weight)
        v11_progress_weight = abs(env.reward_manager.get_term_cfg('world_forward_progress').weight)
        v11_tracking_score = torch.minimum(
            sums['track_lin_vel_xy_exp'][completed] / v11_duration / max(v11_lin_weight, 1.e-6),
            sums['track_ang_vel_z_exp'][completed] / v11_duration / max(v11_yaw_weight, 1.e-6),
        )
        v11_forward_score = (sums['world_forward_progress'][completed] / v11_duration
                             / max(v11_progress_weight, 1.e-6))
        # V11 requires top-platform confirmation on ascent; descent progression
        # uses the shared tracking/forward-quality gate without extra step counts.
        v11_stair_complete = torch.where(ascent, ascent_success, torch.ones_like(ascent_success))
        v11_stair_up = (timed_out & ~terminated & v11_stair_complete
                        & (v11_tracking_score > .50) & (v11_forward_score > .45))
        v11_stair_down = ((~timed_out) | (v11_tracking_score < .32) | (v11_forward_score < .20))
        # Speed evidence uses actual completed episodes at the same direction,
        # height, tread and latched command band; platform progress never enters.
        speed_metrics = {}
        speed_term = (env.command_manager.get_term('base_velocity')
                      if hasattr(env.command_manager, 'get_term') else None)
        if speed_term is not None and hasattr(speed_term, 'stair_speed_cap'):
            face_contact = (landing['episode_front_collision'][completed].clone()
                                if landing is not None else torch.zeros_like(terminated))
            body_contact = torch.zeros_like(terminated)
            if 'illegal_contact' in env.termination_manager.active_terms:
                body_contact = env.termination_manager.get_term('illegal_contact')[completed]
            physical_contact = face_contact | body_contact
            caps = speed_term.stair_speed_cap[completed]
            probes = speed_term.stair_speed_probe[completed]
            exposure = speed_term.stair_speed_exposure_s[completed]
            qualified = v11_stair_up & torch.where(ascent, ascent_success, descent_success)
            speed_metrics = schedule.observe_stair_speed(
                types, level, qualified, physical_contact, caps, probes, exposure)
            speed_metrics.update(stair_speed_cap_mps=caps, stair_speed_probe_episode=probes,
                                 stair_speed_exposure_seconds=exposure,
                                 stair_climb_seconds=speed_term.stair_climb_s[completed],
                                 stair_physical_contact_episode=physical_contact,
                                 stair_body_collision_episode=body_contact)
        for key, low, high in (("stairs08", 0, 1), ("stairs12", 2, 3), ("stairs16", 4, 4)):
            eligible = ascent & (level >= low) & (level <= high)
            selected = completed[eligible]
            if not selected.numel():
                continue
            schedule.observe(key, v11_stair_up[eligible].detach().cpu().tolist())
        selected = completed[platform_mask(env)[completed]]
        if selected.numel():
            state = getattr(env, "_high_platform_state", None)
            success = state["success"][selected] if state is not None else torch.zeros(len(selected), device=env.device)
            schedule.observe_platform(terrain.terrain_levels[selected], success)

        type_ids = types.detach().cpu().tolist()
        loc_success_cpu = locomotion_success.detach().cpu().tolist()
        ascent_success_cpu = ascent_success.detach().cpu().tolist()
        descent_success_cpu = descent_success.detach().cpu().tolist()
        timeout_cpu = timed_out.detach().cpu().float().tolist()
        terminated_cpu = terminated.detach().cpu().float().tolist()
        tracking_cpu = torch.stack((tracking_score, lin, yaw, tracking_pass.float()), dim=1).detach().cpu().tolist()
        episode_length_cpu = env.episode_length_buf[completed].detach().cpu().float().tolist()
        route = getattr(env, '_one_policy_route', {})
        episode_seconds = ((int(env.common_step_counter) - route['episode_start_step'][completed]).float() * env.step_dt
                           if 'episode_start_step' in route else env.episode_length_buf[completed].float() * env.step_dt)
        episode_seconds_cpu = episode_seconds.detach().cpu().tolist()
        level_cpu = level.detach().cpu().tolist()
        episode_return = torch.zeros_like(duration)
        for values in sums.values():
            episode_return += values[completed]
        episode_return_cpu = episode_return.detach().cpu().tolist()

        # Record every active weighted episode contribution, not a hand-picked
        # subset that could hide torque, knee or contact costs.
        reward_names = list(sums)
        reward_matrix_cpu = (
            torch.stack([sums[name][completed] for name in reward_names], dim=1)
            .detach().cpu().float().tolist()
            if reward_names else [[] for _ in type_ids]
        )
        failure_names = [name for name in env.termination_manager.active_terms if name != "time_out"]
        failure_matrix = torch.stack(
            [env.termination_manager.get_term(name)[completed] for name in failure_names], dim=1
        ).detach().cpu().float().tolist() if failure_names else [[] for _ in type_ids]
        progress = getattr(env, "_stair_progress", None)
        progress_cpu = ({key: values.detach().cpu().tolist()
                         for key, values in progress.episode_metrics(completed).items()}
                        if progress is not None else {})
        platform_metrics = {key: values.detach().cpu().tolist()
                            for key, values in hp.platform_episode_metrics(env, completed).items()}
        speed_metrics_cpu = {key: value.detach().cpu().float().tolist() for key, value in speed_metrics.items()}

        for type_id, name in enumerate(terrain_names):
            positions = [index for index, value in enumerate(type_ids) if value == type_id]
            if not positions:
                continue
            is_platform = name == "high_platform"
            is_ascending = name.startswith("pyramid_stairs_inv")
            is_descending = name.startswith("pyramid_stairs") and not is_ascending
            if is_platform:
                platform_state = getattr(env, "_high_platform_state", None)
                per_episode_success = (
                    platform_state["success"][completed].detach().cpu().tolist()
                    if platform_state is not None else [False] * len(type_ids)
                )
            elif is_ascending:
                per_episode_success = ascent_success_cpu
            elif is_descending:
                per_episode_success = descent_success_cpu
            else:
                per_episode_success = loc_success_cpu

            metrics = {
                "tracking_score": [tracking_cpu[i][0] for i in positions],
                "linear_tracking_score": [tracking_cpu[i][1] for i in positions],
                "yaw_tracking_score": [tracking_cpu[i][2] for i in positions],
                "tracking_pass_rate": [tracking_cpu[i][3] for i in positions],
                "timeout_rate": [timeout_cpu[i] for i in positions],
                "terminated_rate": [terminated_cpu[i] for i in positions],
                "episode_length_steps": [episode_length_cpu[i] for i in positions],
                "episode_return": [episode_return_cpu[i] for i in positions],
                "episode_seconds": [episode_seconds_cpu[i] for i in positions],
            }
            for reward_index, reward_name in enumerate(reward_names):
                metrics[f"reward_{reward_name}"] = [reward_matrix_cpu[i][reward_index] for i in positions]
            for term_index, term_name in enumerate(failure_names):
                metrics[f"termination_{term_name}_rate"] = [failure_matrix[i][term_index] for i in positions]
            if is_ascending:
                for key, values in progress_cpu.items():
                    metrics[key] = [values[i] for i in positions]
                if landing is not None:
                    metrics['stair_face_collision_episode'] = landing['episode_front_collision'][
                        completed[positions]].detach().cpu().float().tolist()
                    for field, metric_name in (('episode_alternating_count', 'stair_alternating_completion_count'),
                                        ('episode_repeat_count', 'stair_same_side_repeat_count'),
                                        ('episode_simultaneous_count', 'stair_simultaneous_completion_count')):
                        if field in landing:
                            metrics[metric_name] = landing[field][completed[positions]].detach().cpu().float().tolist()
            if is_ascending or is_descending:
                for key, values in speed_metrics_cpu.items():
                    metrics[key] = [values[i] for i in positions]
            if is_platform:
                for key, values in platform_metrics.items():
                    metrics[key] = [values[i] for i in positions]
                selected = completed[positions]
                metrics['platform_personal_frontier_episode'] = schedule.platform_frontier_episodes(
                    selected, terrain.terrain_levels[selected]).float().detach().cpu().tolist()
                heights = torch.tensor(PLATFORM_ROW_HEIGHTS, device=env.device)
                metrics['platform_unlock_gate_episode'] = (
                    heights[terrain.terrain_levels[selected]] == heights[schedule.platform_cap()]
                ).float().detach().cpu().tolist()
            if is_descending and guard is not None:
                metrics['descent_completed_steps_count'] = guard['descent_completions'][
                    completed[positions]].detach().cpu().float().tolist()
            outcomes = [per_episode_success[i] for i in positions]
            env._one_policy_diagnostics.record(name, outcomes, metrics)
            # Also split exact geometry so 30 cm/70 cm and different stair
            # depths are never silently mixed in an aggregate success rate.
            for row in sorted({level_cpu[i] for i in positions}):
                local = [j for j, i in enumerate(positions) if level_cpu[i] == row]
                if is_platform:
                    height = env.scene.terrain.cfg.terrain_generator.sub_terrains['high_platform'].height_levels[row]
                elif is_ascending or is_descending:
                    height = STAIR_HEIGHTS[row]
                else:
                    continue
                bucket = f'{name}/height_{round(height * 100):02d}cm'
                env._one_policy_diagnostics.record(bucket, [outcomes[j] for j in local],
                    {key: [values[j] for j in local] for key, values in metrics.items()})
            schedule.record_terrain(
                name, outcomes, metrics
            )
    # Stairs use V11 quality gates. Platform streaks belong to a distinct
    # height at the personal frontier, never to easier replay or mesh-row IDs.
    for group_id, name in enumerate(GROUPS):
        columns = torch.as_tensor(schedule.columns[name], device=env.device, dtype=terrain.terrain_types.dtype)
        selected = completed[(terrain.terrain_types[completed, None] == columns[None, :]).any(dim=1)]
        if not selected.numel():
            continue
        current = terrain.terrain_levels[selected].clone()
        if name == "platform":
            state = getattr(env, '_high_platform_state', None)
            success = (state['success'][selected] if state is not None else
                       torch.zeros(selected.numel(), device=env.device, dtype=torch.bool))
            schedule.update_platform_levels(selected, current, success,
                env.cfg.high_platform.promote_after, env.cfg.high_platform.demote_after)
            continue
        elif name == "flat":
            new = torch.zeros_like(current)
        else:
            duration = (env.episode_length_buf[selected].float()*env.step_dt).clamp_min(env.step_dt)
            sums = env.reward_manager._episode_sums
            score = (.7*sums["track_lin_vel_xy_exp"][selected]/(5*duration)
                     + .3*sums["track_ang_vel_z_exp"][selected]/(3*duration))
            failed = env.termination_manager.terminated[selected]
            up = env.termination_manager.time_outs[selected] & ~failed & (score >= .50)
            if name == "stairs":
                local = torch.isin(completed, selected)
                up = v11_stair_up[local]
                down = v11_stair_down[local] & ~up
            else:
                down = failed | (env.termination_manager.time_outs[selected] & (score < .25) & ~up)
            new = (current + up.long() - down.long()).clamp(0, terrain.cfg.terrain_generator.num_rows - 1)
        old = schedule.levels[selected, group_id]
        schedule.levels[selected, group_id] = torch.where(current < old, torch.maximum(old, new), new)
    old_stage = schedule.stage
    old_platform_frontier = schedule.platform_frontier
    schedule.advance()
    if schedule.stage != old_stage:
        print(f"ONE_POLICY_CURRICULUM_STAGE={schedule.stage}", flush=True)
    if schedule.platform_frontier != old_platform_frontier:
        print(f"ONE_POLICY_PLATFORM_UNLOCK_HEIGHT_M="
              f"{PLATFORM_ROW_HEIGHTS[schedule.platform_cap()]:.2f}", flush=True)
    if schedule.reset_batches_at_stage % 100 == 0 and schedule.stage < len(STAGE_GATES):
        gate_info = {k: {"samples": len(schedule.outcomes[k]),
                         "rate": sum(schedule.outcomes[k])/max(1, len(schedule.outcomes[k])),
                         "required_n": n, "required_rate": rate}
                     for k, n, rate in STAGE_GATES[schedule.stage]}
        print(f"ONE_POLICY_CURRICULUM_WAIT stage={schedule.stage} gates={gate_info}", flush=True)
    elif schedule.reset_batches_at_stage % 100 == 0 and schedule.stage >= 5:
        print(f'ONE_POLICY_PLATFORM_WAIT {schedule.diagnostic_state(terrain.terrain_types, terrain.terrain_levels, terrain_names)}',
              flush=True)
    schedule.assign(ids, terrain)
    env._one_policy_curriculum_stage = schedule.stage
    mean_level = terrain.terrain_levels.float().mean()
    # The old curriculum updated this scalar; omitting it silently leaves
    # inherited action/regularization terms at their startup gait strength.
    update_gait_level_from_terrain_mean(mean_level)
    return schedule.diagnostic_state(terrain.terrain_types, terrain.terrain_levels, terrain_names)


def platform_success(env):
    return hp.platform_success(env) & platform_mask(env)


def failure_termination(env):
    mask = platform_mask(env)
    success = platform_success(env)
    terminated = env.termination_manager.terminated
    platform_failed = (terminated | env.termination_manager.time_outs) & ~success
    columns = getattr(env.cfg, 'one_policy_columns', {}).get('stairs', ())
    types = env.scene.terrain.terrain_types
    stair_ids = torch.as_tensor(columns, device=types.device)
    stairs = (types[:, None] == stair_ids[None, :]).any(1)
    # Stair events now pay their actual weights; normalize real failure too.
    # A normal stair timeout is not failure. Flat/rough/slope keep their scale.
    other_failure = (terminated & ~success).float()
    other_failure = torch.where(stairs, other_failure / env.step_dt, other_failure)
    return torch.where(mask, platform_failed.float() / env.step_dt,
                       other_failure)


def mixed_bad_orientation(env):
    from .tasks.manager_based.locomotion.velocity.mdp import bad_orientation_2
    mask = platform_mask(env)
    return torch.where(mask, hp.platform_bad_orientation(env), bad_orientation_2(env))


class OnePolicyVelocityCommand(UniformThresholdVelocityCommand):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._sample = torch.rand(env.num_envs, 4, device=self.device)
        self._filtered = torch.zeros(env.num_envs, 3, device=self.device)
        self.phase_mode = torch.full((env.num_envs,), -1, dtype=torch.long, device=self.device)
        self.stair_speed_cap = torch.full((env.num_envs,), .8, device=self.device)
        self.stair_speed_initialized = torch.zeros(env.num_envs, device=self.device, dtype=torch.bool)
        self.stair_speed_probe = torch.zeros(env.num_envs, device=self.device, dtype=torch.bool)
        self.stair_speed_exposure_s = torch.zeros(env.num_envs, device=self.device)
        self.stair_climb_s = torch.zeros(env.num_envs, device=self.device)

    def _resample_command(self, env_ids):
        ids = (torch.arange(self.num_envs, device=self.device)[env_ids or slice(None)]
               if env_ids is None or isinstance(env_ids, slice)
               else torch.as_tensor(env_ids, device=self.device, dtype=torch.long))
        self._sample[ids] = torch.rand(len(ids), 4, device=self.device)
        self.is_standing_env[ids] = False
        self.is_heading_env[ids] = False

    def reset(self, env_ids=None):
        ids = (torch.arange(self.num_envs, device=self.device)[env_ids or slice(None)]
               if env_ids is None or isinstance(env_ids, slice) else env_ids)
        self._filtered[ids] = 0
        self.phase_mode[ids] = -1
        self.stair_speed_cap[ids] = .8
        self.stair_speed_initialized[ids] = False
        self.stair_speed_probe[ids] = False
        self.stair_speed_exposure_s[ids] = 0.
        self.stair_climb_s[ids] = 0.
        return super().reset(ids)

    def _update_command(self):
        env = self._v6_env
        if not hasattr(env, "_one_policy_route"):
            initialize_route(env, torch.arange(env.num_envs, device=self.device))
        mode = phase_command_mode(env)
        changed = mode != self.phase_mode
        self._sample[changed] = torch.rand(int(changed.sum()), 4, device=self.device)
        entering = (mode == 3) & ~self.stair_speed_initialized
        schedule = getattr(env, '_one_policy_schedule', None)
        if entering.any() and schedule is not None:
            terrain = env.scene.terrain
            self.stair_speed_cap[entering] = schedule.stair_speed_limits(
                terrain.terrain_types[entering], terrain.terrain_levels[entering])
        self.stair_speed_initialized[entering] = True
        self.phase_mode.copy_(mode)
        stage = getattr(getattr(env, "_one_policy_schedule", None), "stage", 0)
        target = sample_profiles(stage, mode, self._sample, stair_speed_max=self.stair_speed_cap)
        stairs = mode == 3
        self.stair_speed_probe |= stairs & (target[:, 0] >= .75 * self.stair_speed_cap)
        climb = (mode == 3) | (mode == 5)
        if climb.any():
            robot = env.scene['robot']
            w, x, y, z = robot.data.root_quat_w.unbind(-1)
            yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
            error = wrap_angle(env._one_policy_route['heading'] - yaw)
            target[climb, 2] = heading_hold_rate(error[climb])
        self._filtered = slew_command(self._filtered, target, env.step_dt)
        self.stair_climb_s += stairs.float() * env.step_dt
        self.stair_speed_exposure_s += (
            stairs & (self._filtered[:, 0] >= .75 * self.stair_speed_cap)
        ).float() * env.step_dt
        self.vel_command_b[:] = self._filtered
        # Route references are reset at episode boundaries, not when velocity
        # is sampled. Existing V11 forward terms use this same entry direction.
        self.v11_path_heading_w[:] = env._one_policy_route["heading"]
        self.v11_path_origin_w[:] = env._one_policy_route["origin"]
