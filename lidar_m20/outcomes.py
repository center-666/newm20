"""Physical lift/landing outcomes, sampled before Isaac Lab resets episodes.

The old shared ledger detects real lifts with support-rearm hysteresis and
latched target-plane crossing. This module adds stable support confirmation,
first-attempt rewards and count-based metrics, without entering the actor.
"""
from __future__ import annotations

import importlib
import torch

from spec import column_names, PLATFORM_HEIGHTS, STAIR_HEIGHTS, REWARD_WEIGHTS
from platform_rewards import PLATFORM_COUNTERS, reset_platform
from riser_guard import flush_riser_metrics
from rough_guard import flush_rough_metrics
from family_diagnostics import flush_family_metrics
from contact_rules import surface_support,nearest_surface
from teacher_rewards import reset_landing_contact
from tracking_diagnostics import flush_tracking_metrics

WHEELS = ("fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel")
EVENT_PARAMS = {
    "command_threshold": 0.12, "wheel_radius": 0.09,
    "lift_start_clearance": 0.025, "support_loss_start_delta": 0.004,
    "support_clearance": 0.045, "support_force": 12.0,
    "min_surface_rise": 0.025, "min_cross_progress": 0.15, "progress_scale": 0.20,
    "min_attempt_duration": 0.06, "max_attempt_duration": 2.5,
    # The legacy escrow owns lift/cross/support only. Its history-based
    # horizontal-force proxy must not cancel a valid support/braking event.
    # Current geometry-aware classifiers below own collision qualification.
    "max_edge_distance": 0.90, "severe_horizontal_force": float("inf"),
    "contact_horizontal_force": float("inf"),
    "face_normal_to_vertical_ratio": 0.45, "face_normal_to_lateral_ratio": 0.80,
    "success_bonus": 0.0, "use_actionable_gate": True,
    "lift_gate_threshold": 0.5, "preprobe_max_edge_distance": 0.90,
    "allow_descending": True, "use_per_wheel_ttc_gate": True,
    "ttc_lead_time": 0.50, "static_lead_distance": 0.06,
    "ttc_gate_transition_distance": 0.035, "min_target_advance": 0.18,
    "use_unclipped_target_geometry": True, "use_target_plane_crossing": True,
    "max_traversable_step_height": 0.85, "corridor_y_abs_max": 0.42,
    "ignore_heading_servo_yaw": True, "retry_requires_support_rearm": True,
    "disqualify_contact_before_lift": False, "defer_early_probe_outcome": True,
    "write_flight_impacted_state":False,
    "landing_window_duration": 0.45, "use_latched_surface_target": True,
    "validate_support_sensor_mapping": True, "support_body_names": WHEELS,
}
COUNTERS = ("encounters", "first_lifts", "first_successes", "anticipatory_lifts",
            "repeat_lifts", "failed_probes", "face_contacts", "severe_impacts")


def summarize(counts):
    """Ratios of pooled counts, never an average of per-episode percentages."""
    values = dict(counts)
    for output, numerator, denominator in (
        ("first_lift_success_rate", "first_successes", "encounters"),
        ("first_lift_success_given_lift", "first_successes", "first_lifts"),
        ("anticipatory_lift_rate", "anticipatory_lifts", "first_lifts"),
        ("repeat_lifts_per_encounter", "repeat_lifts", "encounters"),
        ("stair_success_rate", "stair_successes", "stair_episodes"),
        ("clean_stair_success_rate", "clean_stair_successes", "stair_episodes"),
        ("platform_front_support_rate", "front_supports", "platform_attempts"),
        ("platform_sequence_success_rate", "sequence_completions", "platform_episodes"),
    ):
        denominator_value = counts.get(denominator, 0)
        values[output] = counts.get(numerator, 0) / denominator_value if denominator_value else None
    return values


def _state(env):
    if hasattr(env, "_single_teacher_outcomes"):
        return env._single_teacher_outcomes
    zeros = lambda: torch.zeros((env.num_envs, 4), device=env.device)
    generator = env.scene.terrain.cfg.terrain_generator
    names = column_names({k: v.proportion for k, v in generator.sub_terrains.items()}, generator.num_cols)
    state = {
        "step": -1, "column_names": names,
        "ascending_columns": torch.tensor(["stairs_up" in name for name in names], device=env.device),
        "stair_columns":torch.tensor(["stairs" in name for name in names],device=env.device),
        "counts": torch.zeros((env.num_envs, len(COUNTERS)), device=env.device),
        "attempts": zeros().long(), "dirty": zeros().bool(),
        "previous_face": zeros().bool(),
        "previous_severe": zeros().bool(),
        "pending": zeros().bool(), "pending_clean": zeros().bool(),
        "target_z": zeros(), "support_time": zeros(),
        "forward": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
        "flight_dirty": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
        "flight_success": torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
        "exit_time": torch.zeros(env.num_envs, device=env.device),
        "totals": {}, "completed_episodes": 0,
    }
    env._single_teacher_outcomes = state
    return state


def first_attempt_reward(env, command_name, terrain_sensor_cfg, contact_sensor_cfg, wheel_asset_cfg):
    state = _state(env)
    if state["step"] == env.common_step_counter:
        return state["reward"]
    snapshot_assignments(env)
    mdp_rewards = importlib.import_module("rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards")
    mdp_rewards._stair_landing_escrow_update(
        env, command_name, terrain_sensor_cfg, contact_sensor_cfg, wheel_asset_cfg, **EVENT_PARAMS)
    event = env._m20_stair_landing_event_debug
    stair_scope = state["stair_columns"][env.scene.terrain.terrain_types,None]
    ascending = state["ascending_columns"][env.scene.terrain.terrain_types, None]
    opened = event["encounter_start"] & stair_scope
    state["attempts"] = torch.where(opened, 0, state["attempts"])
    state["dirty"] = torch.where(opened, False, state["dirty"])
    start = event["attempt_start"] & stair_scope
    first = start & (state["attempts"] == 0)
    repeat = start & (state["attempts"] > 0)
    state["attempts"] += start.long()
    face = event["riser_face_contact"] & stair_scope
    severe = event["severe_impact"] & stair_scope
    riser_runtime = getattr(env,"_teacher_riser_runtime",None)
    if riser_runtime is not None:
        # Include later/descending risers even if the old root-to-first-edge
        # detector no longer has that face in its actionable window.
        guarded = riser_runtime["enabled_columns"][env.scene.terrain.terrain_types,None]
        face = torch.where(guarded,riser_runtime["debug"]["face"],face)
        severe = torch.where(guarded,riser_runtime["debug"]["severe"],severe)
    platform_runtime = getattr(env,"_teacher_platform_runtime",None)
    if platform_runtime is not None and "contact" in platform_runtime:
        high = platform_runtime["high_columns"][env.scene.terrain.terrain_types,None]
        face = torch.where(high,platform_runtime["contact"]["face"],face)
        severe = torch.where(high,platform_runtime["contact"]["severe"],severe)
    face_onset = face & ~state["previous_face"]
    state["previous_face"] = face.clone()
    severe_onset = severe & ~state["previous_severe"]
    state["previous_severe"] = severe.clone()
    failed = event["failed_probe"] & stair_scope
    state["dirty"] |= face | failed | severe | repeat
    # A first lift qualifies only while the wheel is still ahead of the face
    # by at least 6 cm and before any face contact; this excludes tactile probing.
    anticipation = first & event["qualified_start"] & ~state["dirty"] & (event["wheel_edge_distance"] > 0.06)
    # Remember timing qualification until this encounter resolves.
    if "anticipated" not in state:
        state["anticipated"] = torch.zeros_like(first)
    state["anticipated"] = torch.where(opened, False, state["anticipated"])
    state["anticipated"] |= anticipation
    success = event["support_success"] & stair_scope
    clean = success & (state["attempts"] == 1) & ~state["dirty"] & state["anticipated"]
    state["pending"] |= success
    state["pending_clean"] = torch.where(success, clean, state["pending_clean"])
    state["pending_clean"] &= ~(face | failed | severe)
    state["target_z"] = torch.where(success, event["latched_target_surface_height"], state["target_z"])
    # Check actual physical contact at the latched target, rather than assuming
    # that one crossing frame implies stable support.
    wheel_z = event["wheel_center_pos_w"][..., 2] - EVENT_PARAMS["wheel_radius"]
    supported = (event["support_force_valid"] &
                 ((wheel_z - state["target_z"]).abs() < 0.06) &
                 (event["wheel_vertical_velocity_w"].abs() < 0.25))
    sensors = getattr(env.scene,"sensors",{})
    if getattr(contact_sensor_cfg,"name",None) in sensors:
        forces = sensors[contact_sensor_cfg.name].data.net_forces_w[:,contact_sensor_cfg.body_ids,:]
        supported = surface_support(event["wheel_center_pos_w"],forces,state["target_z"])
        supported &= event["wheel_vertical_velocity_w"].abs() < 0.25
    state["support_time"] = torch.where(state["pending"] & supported,
        state["support_time"] + env.step_dt, 0.0)
    confirmed = state["pending"] & (state["support_time"] >= 0.10)
    first_success = confirmed & state["pending_clean"]
    state["pending"] &= ~confirmed
    state["pending_clean"] &= ~confirmed
    # Fail any unconfirmed support at a fresh physical lift; never count a
    # success from a later tread as completion of the previous first attempt.
    state["pending"] &= ~start
    state["pending_clean"] &= ~start

    for index, value in enumerate((opened, first, first_success, anticipation, repeat, failed, face_onset,severe_onset)):
        # Downward stepping need not lift off before an edge. Do not dilute
        # an ascent first-lift metric with descent encounters.
        if index < 6:
            value = value & ascending
        state["counts"][:, index] += value.float().sum(dim=1)
    state["flight_dirty"] |= (face | severe | repeat | failed).any(dim=1)
    if riser_runtime is not None:
        state["flight_dirty"] |= riser_runtime["ledger"].collided.any((1,2))
    state["flight_dirty"] |= env.termination_manager.terminated
    if platform_runtime is not None:
        counts = platform_runtime["sequence"].counts
        dirty_columns = [PLATFORM_COUNTERS.index(key) for key in ("failed_jumps","repeat_jumps","premature_hops")]
        state["flight_dirty"] |= (counts[:,dirty_columns] > 0).any(dim=1)
    command = env.command_manager.get_command(command_name)
    state["forward"] |= stair_scope[:,0] & (command[:, 0] > 0.12)
    robot = env.scene[wheel_asset_cfg.name]
    local = event["wheel_center_pos_w"][..., :2] - env.scene.terrain.env_origins[:, None, :2]
    radial_min = local.abs().amax(dim=-1).amin(dim=1)
    generator = env.scene.terrain.cfg.terrain_generator
    # Continuous flights must be left completely by all four wheels. A
    # single-step/platform needs all four wheels beyond the center pad edge.
    required_by_column = []
    for name in state["column_names"]:
        cfg = generator.sub_terrains[name]
        required_by_column.append(
            cfg.approach_platform_width/2 + 0.20 if "single_stairs" in name
            else min(generator.size)/2 - getattr(cfg, "border_width", 1.0) + 0.10)
    threshold = torch.tensor(required_by_column, device=env.device)[env.scene.terrain.terrain_types]
    upright = robot.data.projected_gravity_b[:, :2].norm(dim=1) < 0.42
    all_support = event["support_force_valid"].all(dim=1)
    if getattr(contact_sensor_cfg,"name",None) in sensors and getattr(terrain_sensor_cfg,"name",None) in sensors:
        surface,known = nearest_surface(event["wheel_center_pos_w"],sensors[terrain_sensor_cfg.name].data.ray_hits_w)
        all_support = surface_support(event["wheel_center_pos_w"],forces,surface,known).all(-1)
    stable_exit = (stair_scope[:,0] & (radial_min > threshold) & upright &
                   all_support &
                   (robot.data.root_lin_vel_b[:, 0] > 0.05))
    state["exit_time"] = torch.where(stable_exit, state["exit_time"] + env.step_dt, 0.0)
    flight_new = (state["exit_time"] >= 0.20) & ~state["flight_success"]
    state["flight_success"] |= flight_new
    # The inherited statistical curriculum now promotes on these same physical
    # outcomes, so good tracking alone cannot promote an uncompleted flight.
    env._single_teacher_flight_success = state["flight_success"]
    env._single_teacher_flight_dirty = state["flight_dirty"]
    env._single_teacher_clean_flight_success = state["flight_success"] & ~state["flight_dirty"]
    # Event rewards divided by dt yield fixed per-event returns under the
    # RewardManager's dt multiplication. No reward for lifting repeatedly.
    # The per-riser guard owns ordinary stair collision penalties; only high
    # platforms retain legacy collision events, preventing double charging.
    guarded_columns = (riser_runtime["enabled_columns"][env.scene.terrain.terrain_types]
                       if riser_runtime is not None else torch.zeros(env.num_envs,dtype=torch.bool,device=env.device))
    collision_scope = ~guarded_columns
    reward = (3.0*first_success.float().sum(1) - 0.35*repeat.float().sum(1)
              - 0.40*failed.float().sum(1) - 0.50*face_onset.float().sum(1)*collision_scope
              - 0.75*severe_onset.float().sum(1)*collision_scope
              + REWARD_WEIGHTS["flight_completion_bonus"]*flight_new.float()) / env.step_dt
    state["reward"] = reward
    state["step"] = env.common_step_counter
    return reward


def flush_episode_metrics(env, env_ids):
    """Reset event: run before joint/root resets, preserving terminal outcomes."""
    state = _state(env)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return
    terrain = env.scene.terrain
    # terrain_levels curriculum runs before reset events; use the assignment
    # snapshotted during the reward, not the new row assigned for next episode.
    columns = state.get("episode_columns", terrain.terrain_types)
    levels = state.get("episode_levels", terrain.terrain_levels)
    fatal = env.termination_manager.terminated[ids]
    platform_runtime = getattr(env,"_teacher_platform_runtime",None)
    platform_counts = (platform_runtime["sequence"].counts[ids] if platform_runtime is not None else
                       torch.zeros((ids.numel(),len(PLATFORM_COUNTERS)),device=env.device))
    # One batched device transfer, instead of one GPU synchronization per env.
    batch = torch.cat((
        columns[ids, None].float(), levels[ids, None].float(),
        state["counts"][ids], platform_counts, state["forward"][ids, None].float(),
        state["flight_success"][ids, None].float(),
        state["flight_dirty"][ids, None].float(), fatal[:, None].float(),
    ), dim=1).cpu().tolist()
    for values in batch:
        column, level = map(int, values[:2])
        count = values[2:2+len(COUNTERS)]
        forward, success, dirty, fatal_value = map(bool, values[-4:])
        if not forward:
            continue
        name = state["column_names"][column]
        key = f"{name}/level_{level:02d}"
        height = (PLATFORM_HEIGHTS if "high_platform" in name else STAIR_HEIGHTS)[level]
        height_key = f"{name}/height_{round(height*100):02d}cm"
        success = success and not fatal_value
        row = dict(zip(COUNTERS, count))
        row.update(zip(PLATFORM_COUNTERS,values[2+len(COUNTERS):2+len(COUNTERS)+len(PLATFORM_COUNTERS)]))
        row.update(stair_episodes=1, stair_successes=int(success),
                   clean_stair_successes=int(success and not dirty),platform_episodes=int("high_platform" in name))
        family_group = "high_platform" if "high_platform" in name else "stairs"
        for group in ("all", family_group, key, height_key):
            totals = state["totals"].setdefault(group, {})
            for label, value in row.items():
                totals[label] = totals.get(label, 0) + value
        state["completed_episodes"] += 1
    if hasattr(env,"reward_manager") and hasattr(env,"episode_length_buf"):
        flush_family_metrics(env,ids,columns,state["column_names"])
    flush_riser_metrics(env,ids,state["column_names"],levels,columns)
    flush_rough_metrics(env,ids,columns)
    flush_tracking_metrics(env,ids)
    reset_platform(env,ids)
    reset_landing_contact(env,ids)
    # Promotion is evaluated before this event. A new height must build its own
    # 20-episode window, rather than reusing successes from the easier row.
    changed = ids[terrain.terrain_levels[ids] != levels[ids]]
    for attribute in ("_m20_stair_success_history","_m20_stair_success_count","_m20_stair_success_cursor"):
        window = getattr(env,attribute,None)
        if window is not None:
            window[changed] = 0
    for key in ("counts", "attempts", "dirty", "previous_face", "previous_severe", "pending", "pending_clean", "support_time",
                "forward", "flight_dirty", "flight_success", "exit_time", "anticipated"):
        if key in state:
            state[key][ids] = 0


def snapshot_assignments(env):
    state = _state(env)
    state["episode_columns"] = env.scene.terrain.terrain_types.clone()
    state["episode_levels"] = env.scene.terrain.terrain_levels.clone()


def report(env):
    state = _state(env)
    return {group: summarize(counts) for group, counts in state["totals"].items()}
