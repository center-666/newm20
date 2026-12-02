"""Single-policy teacher; extends the old V4 environment and its rewards."""
from __future__ import annotations

import importlib

from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.sensors import patterns
from isaaclab.utils import configclass
from isaaclab.managers import EventTermCfg, RewardTermCfg, SceneEntityCfg, ObservationTermCfg

from bootstrap import CONFIG_MODULE
from gravel import gravel_mesh
from spec import (NUM_COLUMNS, PLATFORM_HEIGHTS, PLATFORM_WIDTH_M, SCAN_RESOLUTION_M,
                  SCAN_SIZE_M, STAIR_HEIGHTS, STAIR_TREAD_RANGE, TERRAIN_MIX, REWARD_WEIGHTS)
from spec import TRANSITION_LAYOUTS
from height_observation import compact_height_scan
from transition_terrain import transition_mesh
from velocity_commands import TrackingVelocityCommand
from command_geometry import heading_observation
from tracking_diagnostics import tracking_curriculum
from outcomes import WHEELS, first_attempt_reward, flush_episode_metrics
import teacher_rewards as rewards
from platform_rewards import platform_sequence_reward, platform_bad_orientation
from riser_guard import stair_riser_reward
from rough_guard import rough_high_lift_cost,rough_jump_cost

old = importlib.import_module(f"{CONFIG_MODULE}.perceptive_moe_env_cfg")
adaptive = importlib.import_module(f"{CONFIG_MODULE}.adaptive_stairs_terrain")
mdp = importlib.import_module("rl_training.tasks.manager_based.locomotion.velocity.mdp")


@configclass
class GravelTerrainCfg(SubTerrainBaseCfg):
    function = gravel_mesh
    gravel_seed: int = 45
    rock_height_range: tuple[float, float] = (0.02, 0.12)
    cell_size: float = 0.24
    density: float = 0.75
    spawn_pad_width: float = 2.0
    border_width: float = 0.25


@configclass
class TransitionTerrainCfg(SubTerrainBaseCfg):
    function = transition_mesh
    pair: tuple[str,str] = ("flat","rough")
    axis: int = 0
    boundary_m: float = 1.0
    tread_m: float = 0.35
    steps: int = 4
    gravel_seed: int = 45


@configclass
class SinglePolicyTeacherEnvCfg(old.DeeproboticsM20PerceptiveMoEStairTeacherRandomV4OfficialBalancedEnvCfg):
    """The inherited 'MoE' name describes the old task, not this policy."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1024
        self.episode_length_s = 20.0
        generator = self.scene.terrain.terrain_generator
        generator.num_rows = len(STAIR_HEIGHTS)
        generator.num_cols = NUM_COLUMNS
        generator.size = (8.0, 8.0)
        generator.difficulty_range = (0.0, 1.0)
        generator.curriculum = True
        generator.use_cache = False
        self.scene.terrain.max_init_terrain_level = 0
        terrains = generator.sub_terrains
        for cfg in terrains.values():
            cfg.proportion = 0.0

        treads = (sum(STAIR_TREAD_RANGE)/2,) * len(STAIR_HEIGHTS)
        for name in ("continuous_stairs_up_v3", "continuous_stairs_down_v3"):
            cfg = terrains[name]
            cfg.step_heights = STAIR_HEIGHTS
            cfg.step_height_range = (STAIR_HEIGHTS[0], STAIR_HEIGHTS[-1])
            cfg.step_widths = treads
            cfg.step_width_ranges = (STAIR_TREAD_RANGE,) * len(STAIR_HEIGHTS)
            cfg.platform_width = PLATFORM_WIDTH_M
        for direction in ("up", "down"):
            for suffix, heights in (("teacher", STAIR_HEIGHTS), ("high_platform", PLATFORM_HEIGHTS)):
                terrains[f"single_stairs_{direction}_{suffix}"] = adaptive.MeshAdaptiveSingleStepTerrainCfg(
                    proportion=0.05,
                    step_height_range=(heights[0], heights[-1]),
                    step_heights=heights, step_widths=treads,
                    step_width_ranges=(STAIR_TREAD_RANGE,) * len(heights),
                    platform_width=PLATFORM_WIDTH_M, approach_platform_width=PLATFORM_WIDTH_M,
                    border_width=1.0, holes=False, ascending_from_center=(direction == "up"),
                )
        terrains["gravel_rough"] = GravelTerrainCfg()
        for name,layout in TRANSITION_LAYOUTS.items():
            terrains[name] = TransitionTerrainCfg(pair=layout["pair"],axis=layout["axis"],boundary_m=layout["boundary_m"])
        for name, weight in TERRAIN_MIX.items():
            terrains[name].proportion = weight
        # Match the published column manifest and the old name-based masks.
        # The parent leaves many inactive historical entries in this mapping.
        generator.sub_terrains = {name: terrains[name] for name in TERRAIN_MIX}

        # Height scan is privileged simulator ground truth. No ray dropout,
        # lidar history, sensor noise or terrain-class one-hot enters the actor.
        self.scene.height_scanner.pattern_cfg = patterns.GridPatternCfg(
            resolution=SCAN_RESOLUTION_M, size=SCAN_SIZE_M)
        self.observations.policy.enable_corruption = False
        self.observations.policy.height_scan.noise = None
        self.observations.policy.height_scan.func = compact_height_scan
        self.observations.policy.height_scan.clip = (-2.0, 2.0)
        self.observations.critic.enable_corruption = False
        self.observations.critic.height_scan.noise = None
        self.observations.critic.height_scan.func = compact_height_scan
        self.observations.critic.height_scan.clip = (-2.0, 2.0)
        for group in (self.observations.policy,self.observations.critic):
            group.command_heading_error = ObservationTermCfg(func=heading_observation,params={"command_name":"base_velocity"})

        # Stable initial contact on the 2 m central pad, at every platform height.
        self.events.randomize_reset_base.params["pose_range"].update(
            {"x": (-0.25, 0.25), "y": (-0.25, 0.25)})
        # Start with a climbable speed range; flat reverse/lateral/yaw/stop
        # buckets remain inherited. Same command mapping on all platforms.
        self.commands.base_velocity.stair_forward_range = (0.15, 0.55)
        self.commands.base_velocity.hold_heading_across_resample = True
        # All layouts receive lateral/reverse/yaw/combined commands from the
        # beginning. Terrain never overwrites the requested velocity with vx.
        self.commands.base_velocity.class_type = TrackingVelocityCommand
        self.commands.base_velocity.stair_forward_only = False
        self.commands.base_velocity.heading_command = False
        self.commands.base_velocity.hold_heading = False
        self.commands.base_velocity.hold_heading_across_resample = False
        self.commands.base_velocity.resampling_time_range = (4.0,8.0)
        self.commands.base_velocity.stair_maneuver_sequence_enabled = False
        self.commands.base_velocity.capture_heading_from_initial_velocity = False
        self.rewards.rough_wheel_over_clearance.func = rewards.platform_foot_clearance_cost
        self.rewards.flat_orientation_l2.func = rewards.platform_orientation_cost
        self.rewards.lin_vel_z_l2.func = rewards.platform_vertical_cost
        self.rewards.ang_vel_xy_l2.func = rewards.platform_angular_cost
        self.rewards.base_height_l2.func = rewards.platform_base_height_cost
        self.rewards.action_rate_l2.func = rewards.platform_action_rate_cost
        self.rewards.joint_power.func = rewards.platform_power_cost
        self.rewards.joint_mirror.func = rewards.platform_symmetry_cost
        self.rewards.action_mirror.func = rewards.local_action_mirror_cost
        self.rewards.wheel_action_mirror.func = rewards.local_action_mirror_cost
        self.rewards.rough_wheel_height_symmetry.func = rewards.platform_wheel_symmetry_cost
        # Only posture regularization is relaxed; actual joint/torque limits
        # and the M20 articulation/actuators are left at their model values.
        for name in ("hipy_joint_pos_penalty","joint_pos_penalty"):
            term = getattr(self.rewards,name,None)
            if term is not None:
                term.func = rewards.platform_joint_position_cost
        self.terminations.bad_orientation_2.func = platform_bad_orientation
        self.rewards.track_lin_vel_xy_exp.weight = REWARD_WEIGHTS["track_lin_vel_xy"]
        self.rewards.world_forward_progress_score.func = rewards.signed_forward_progress
        self.rewards.world_forward_progress_score.weight = REWARD_WEIGHTS["forward_progress"]
        self.rewards.stair_speed_tracking = RewardTermCfg(
            func=rewards.stair_speed_tracking,weight=REWARD_WEIGHTS["stair_speed_tracking"],
            params={"command_name":"base_velocity"})
        self.rewards.stair_heading_velocity_hold = RewardTermCfg(
            func=rewards.local_velocity_hold,weight=REWARD_WEIGHTS["stair_heading_velocity"],params={"command_name":"base_velocity"})
        self.rewards.path_heading_error_l2 = RewardTermCfg(
            func=rewards.command_yaw_error_cost,weight=REWARD_WEIGHTS["heading_error"],params={"command_name":"base_velocity"})
        self.rewards.world_forward_speed_deficit.func = rewards.command_velocity_deficit
        # Relative to the current BODY-frame command, including side/reverse.
        self.rewards.path_lateral_deviation_l2 = RewardTermCfg(
            func=rewards.lateral_detour_cost, weight=REWARD_WEIGHTS["lateral_detour"],
            params={"command_name":"base_velocity"})
        self.rewards.ascent_heading = RewardTermCfg(func=rewards.ascent_heading_cost,weight=REWARD_WEIGHTS["ascent_heading"])
        self.rewards.ascent_yaw_rate = RewardTermCfg(func=rewards.ascent_yaw_rate_cost,weight=REWARD_WEIGHTS["ascent_yaw_rate"])
        self.rewards.ascent_yaw_acceleration = RewardTermCfg(func=rewards.ascent_yaw_acceleration_cost,weight=REWARD_WEIGHTS["ascent_yaw_acceleration"])
        self.rewards.non_wheel_leg_contact_force.weight = REWARD_WEIGHTS["non_wheel_contact"]
        self.rewards.non_wheel_leg_scrape.weight = REWARD_WEIGHTS["non_wheel_scrape"]
        self.rewards.rough_wheel_impact.weight = REWARD_WEIGHTS["wheel_impact"]
        self.rewards.rough_wheel_impact.func = rewards.support_landing_force_cost
        # A force-magnitude-only penalty charges static payload support and
        # landing as if they were wall collisions. Use explicit hard-touchdown
        # terms instead; non-wheel body contact penalties stay active.
        self.rewards.contact_forces = None
        self.rewards.feet_stumble = None
        self.rewards.foot_impact_velocity.weight = -1.4
        self.rewards.foot_impact_velocity.func = rewards.support_landing_speed_cost
        self.rewards.foot_impact_velocity.params["speed_threshold"] = 0.45
        self.rewards.wheel_face_collision = RewardTermCfg(
            func=rewards.wheel_face_collision,weight=-1.0,
            params={"command_name":"base_velocity",
                    "contact_sensor_cfg":SceneEntityCfg("contact_forces",body_names=list(WHEELS),preserve_order=True)})
        self.rewards.platform_sequence = RewardTermCfg(
            func=platform_sequence_reward, weight=REWARD_WEIGHTS["platform_sequence"])
        self.rewards.stair_height_matching.params["error_scale"] = 0.15
        self.rewards.stair_wheel_clearance.params["deficit_scale"] = 0.15
        self.rewards.non_wheel_leg_contact_force.params["max_total_penalty"] = 4.0
        # These legacy terms prescribe forward-only stair clearance or punish
        # requested turning. The local per-wheel guards now own those losses.
        self.rewards.front_step_approach_clearance = None
        self.rewards.stair_height_matching = None
        self.rewards.stair_step_timing = None
        self.rewards.stair_wheel_clearance = None
        self.rewards.stair_flight_progress = None
        self.rewards.flat_leg_motion_l2 = None
        self.rewards.rough_forward_stall = None
        self.rewards.rough_wheel_blocked_drive = None
        self.rewards.rough_base_speed_limit = None
        self.rewards.lin_vel_xy_l2_with_ang_z_command = None
        wheel_observation_params = {
            "terrain_sensor_cfg":SceneEntityCfg("height_scanner"),
            "contact_sensor_cfg":SceneEntityCfg("contact_forces",body_names=list(WHEELS),preserve_order=True),
            "wheel_asset_cfg":SceneEntityCfg("robot",body_names=list(WHEELS),preserve_order=True),
        }
        self.rewards.stair_riser_guard = RewardTermCfg(
            func=stair_riser_reward,weight=1.0,params=wheel_observation_params.copy())
        self.rewards.rough_high_lift = RewardTermCfg(
            func=rough_high_lift_cost,weight=REWARD_WEIGHTS["rough_high_lift"],
            params=wheel_observation_params.copy())
        self.rewards.rough_jump = RewardTermCfg(
            func=rough_jump_cost,weight=REWARD_WEIGHTS["rough_jump"],
            params=wheel_observation_params.copy())
        self.rewards.first_attempt_outcomes = RewardTermCfg(
            func=first_attempt_reward, weight=1.0,
            params={
                "command_name": "base_velocity",
                "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
                "contact_sensor_cfg": SceneEntityCfg("contact_forces", body_names=list(WHEELS), preserve_order=True),
                "wheel_asset_cfg": SceneEntityCfg("robot", body_names=list(WHEELS), preserve_order=True),
            },
        )
        self.events.teacher_metrics = EventTermCfg(func=flush_episode_metrics, mode="reset")
        self.curriculum.terrain_levels.params.update({
            "stair_promotion_success_rate": 0.80,
            "stair_demotion_success_rate": 0.30,
            "stair_success_window_size": 20,
            "require_clean_stair_attempt": True,
            "stair_clean_failure_state_name": "_single_teacher_flight_dirty",
            "stair_clean_success_state_name": "_single_teacher_clean_flight_success",
            "stair_completion_state_name": "_single_teacher_flight_success",
        })
        self.curriculum.terrain_levels.func = tracking_curriculum
        self.curriculum.terrain_levels.params = {}
        # Avoid remote textures/HDR downloads on a headless cluster.
        self.scene.terrain.visual_material = None
        self.scene.sky_light.spawn.texture_file = None


def configure_evaluation(cfg, family, level):
    """One fixed terrain/height bin; no terrain curriculum in evaluation."""
    generator = cfg.scene.terrain.terrain_generator
    if family not in TERRAIN_MIX:
        raise ValueError(f"Unknown terrain family {family!r}")
    if not 0 <= level < len(STAIR_HEIGHTS):
        raise ValueError(f"Evaluation level must be in [0,{len(STAIR_HEIGHTS)-1}].")
    for name, terrain in generator.sub_terrains.items():
        terrain.proportion = float(name == family)
    generator.num_cols = 1
    # Keep all curriculum rows so the exact stage geometry is unchanged.
    cfg.scene.terrain.max_init_terrain_level = level
    cfg.curriculum.terrain_levels = None
    return cfg
