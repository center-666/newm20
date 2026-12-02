"""Terrain dispatch for a single policy; terrain labels never enter its actor."""
from functools import wraps
import torch

from . import high_platform_mdp as hp
from .one_policy_curriculum import GROUPS, TerrainSchedule, STAGE_GATES, STAGE_LEVEL_CAPS
from .one_policy_heading import reset_heading_state
from .one_policy_commands import sample_profiles, slew_command, phase_modes
from .tasks.manager_based.locomotion.velocity.mdp.commands import UniformThresholdVelocityCommand
from .tasks.manager_based.locomotion.velocity.mdp.curriculums import v11_teacher_gated_terrain_levels
from .tasks.manager_based.locomotion.velocity.mdp.events import v10_reset_root_state_stair_conditioned
from .tasks.manager_based.locomotion.velocity.mdp.rewards import update_gait_level_from_terrain_mean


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
        }
    route = env._one_policy_route
    types = env.scene.terrain.terrain_types[ids]
    ascending = torch.tensor(env.cfg.v11_perception.ascending_stair_terrain_type_ids, device=env.device)
    ascent = (types[:, None] == ascending[None, :]).any(1)
    platform = platform_mask(env)[ids]
    heading = yaw[ids].clone()
    if hasattr(env, "_v10_stair_reset_yaw_error"):
        heading[ascent] -= env._v10_stair_reset_yaw_error[ids[ascent]]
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
    if ids.numel() == 0:
        return terrain.terrain_levels.float().mean()
    # Evaluate completed episodes before changing the column or clearing state.
    completed = ids[env.episode_length_buf[ids] > 0]
    if completed.numel():
        types = terrain.terrain_types[completed]
        for key in ("flat", "rough", "slope"):
            group = torch.as_tensor(schedule.columns[key], device=env.device, dtype=types.dtype)
            selected = completed[(types[:, None] == group[None, :]).any(dim=1)]
            if selected.numel():
                duration = (env.episode_length_buf[selected].float() * env.step_dt).clamp_min(env.step_dt)
                sums = env.reward_manager._episode_sums
                lin = sums["track_lin_vel_xy_exp"][selected] / (5.0 * duration)
                yaw = sums["track_ang_vel_z_exp"][selected] / (3.0 * duration)
                ok = env.termination_manager.time_outs[selected] & ~env.termination_manager.terminated[selected]
                ok &= (.7 * lin + .3 * yaw) >= .50
                schedule.observe(key, ok.detach().cpu().tolist())
        ascending = torch.as_tensor(env.cfg.v11_perception.ascending_stair_terrain_type_ids,
                                    device=env.device, dtype=types.dtype)
        level = terrain.terrain_levels[completed]
        ascent = (types[:, None] == ascending[None, :]).any(dim=1)
        for key, low, high in (("stairs08", 0, 1), ("stairs12", 2, 3), ("stairs16", 4, 4)):
            eligible = ascent & (level >= low) & (level <= high)
            selected = completed[eligible]
            if not selected.numel():
                continue
            landing = getattr(env, "_v11_landing", None)
            guard = getattr(env, "_multi_terrain_guard", None)
            if landing is None or guard is None:
                success = torch.zeros(selected.numel(), dtype=torch.bool, device=env.device)
            else:
                success = landing["platform_confirmed"][selected] & ~landing["episode_front_collision"][selected]
                success &= ~guard["episode_violation"][selected]
                success &= ~env.termination_manager.terminated[selected]
            schedule.observe(key, success.detach().cpu().tolist())
        selected = completed[platform_mask(env)[completed]]
        if selected.numel():
            state = getattr(env, "_high_platform_state", None)
            success = state["success"][selected] if state is not None else torch.zeros(len(selected), device=env.device)
            schedule.observe("platform", success.detach().cpu().tolist())
    # Actual completion can advance a stair row without simultaneously passing
    # whole-episode yaw, velocity and world-route score thresholds.
    for group_id, name in enumerate(GROUPS):
        columns = torch.as_tensor(schedule.columns[name], device=env.device, dtype=terrain.terrain_types.dtype)
        selected = completed[(terrain.terrain_types[completed, None] == columns[None, :]).any(dim=1)]
        if not selected.numel():
            continue
        current = terrain.terrain_levels[selected].clone()
        if name == "platform":
            hp.platform_curriculum(env, selected)
            new = terrain.terrain_levels[selected]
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
                landing = getattr(env, "_v11_landing", None)
                guard = getattr(env, "_multi_terrain_guard", None)
                asc_ids = torch.as_tensor(env.cfg.v11_perception.ascending_stair_terrain_type_ids, device=env.device)
                ascent = (terrain.terrain_types[selected, None] == asc_ids[None, :]).any(1)
                up = torch.zeros_like(failed)
                if landing is not None and guard is not None:
                    up = torch.where(ascent, landing["platform_confirmed"][selected],
                                     guard["descent_completions"][selected] >= 2)
                    up &= ~failed & ~guard["episode_violation"][selected]
            down = failed | (env.termination_manager.time_outs[selected] & (score < .25) & ~up)
            new = (current + up.long() - down.long()).clamp(0, 6)
        old = schedule.levels[selected, group_id]
        schedule.levels[selected, group_id] = torch.where(current < old, torch.maximum(old, new), new)
    old_stage = schedule.stage
    schedule.advance()
    if schedule.stage != old_stage:
        print(f"ONE_POLICY_CURRICULUM_STAGE={schedule.stage}", flush=True)
    elif schedule.reset_batches_at_stage % 100 == 0 and schedule.stage < len(STAGE_GATES):
        gate_info = {k: {"samples": len(schedule.outcomes[k]),
                         "rate": sum(schedule.outcomes[k])/max(1, len(schedule.outcomes[k])),
                         "required_n": n, "required_rate": rate}
                     for k, n, rate in STAGE_GATES[schedule.stage]}
        print(f"ONE_POLICY_CURRICULUM_WAIT stage={schedule.stage} gates={gate_info}", flush=True)
    schedule.assign(ids, terrain)
    env._one_policy_curriculum_stage = schedule.stage
    mean_level = terrain.terrain_levels.float().mean()
    # The old curriculum updated this scalar; omitting it silently leaves
    # inherited action/regularization terms at their startup gait strength.
    update_gait_level_from_terrain_mean(mean_level)
    return mean_level


def platform_success(env):
    return hp.platform_success(env) & platform_mask(env)


def failure_termination(env):
    return env.termination_manager.terminated & ~platform_success(env)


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
        return super().reset(ids)

    def _update_command(self):
        env = self._v6_env
        if not hasattr(env, "_one_policy_route"):
            initialize_route(env, torch.arange(env.num_envs, device=self.device))
        mode = phase_command_mode(env)
        changed = mode != self.phase_mode
        self._sample[changed] = torch.rand(int(changed.sum()), 4, device=self.device)
        self.phase_mode = mode
        stage = getattr(getattr(env, "_one_policy_schedule", None), "stage", 0)
        target = sample_profiles(stage, mode, self._sample)
        self._filtered = slew_command(self._filtered, target, env.step_dt)
        self.vel_command_b[:] = self._filtered
        # Route references are reset at episode boundaries, not when velocity
        # is sampled. Existing V11 forward terms use this same entry direction.
        self.v11_path_heading_w[:] = env._one_policy_route["heading"]
        self.v11_path_origin_w[:] = env._one_policy_route["origin"]
