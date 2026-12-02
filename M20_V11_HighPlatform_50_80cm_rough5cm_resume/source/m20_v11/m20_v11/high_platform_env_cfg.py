"""V11-derived single-platform tasks: 0.50--0.80 m ascent and stable support."""
from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass

from . import high_platform_mdp as hp
from .high_platform_geometry import HEIGHT_LEVELS
from .high_platform_terrain import HighPlatformTerrainCfg
from .tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.v11_continuous_env_cfg import (
    DeeproboticsM20V11ContinuousEnvCfg,
)


@configclass
class HighPlatformTaskCfg:
    terrain_class: str = "high_platform"
    terrain_type_ids: tuple[int, ...] = ()
    height_levels: tuple[float, ...] = HEIGHT_LEVELS
    support_time: float = 0.40
    support_force: float = 15.0
    support_height_tolerance: float = 0.06
    landing_margin: float = 0.12
    min_base_clearance: float = 0.25
    stable_speed: float = 0.50
    route_half_width: float = 1.10
    max_roll: float = 0.75
    max_pitch: float = 1.25
    promote_after: int = 2
    demote_after: int = 3
    front_support_time: float = 0.06
    front_support_loss_time: float = 0.10
    lift_clearance: float = 0.03
    lift_approach_window: float = 0.80
    minimum_rear_load_share: float = 0.55
    premature_rear_lift_threshold: float = 0.12
    incomplete_shaping_retention: float = 0.0


@configclass
class HighPlatformCurriculumCfg:
    terrain_levels = CurrTerm(func=hp.platform_curriculum)


@configclass
class HighPlatformV11EnvCfg(DeeproboticsM20V11ContinuousEnvCfg):
    high_platform: HighPlatformTaskCfg = HighPlatformTaskCfg()

    def __post_init__(self):
        # This is its own vertical-platform terrain task, not a stair, gravel,
        # rough-ground, or slope task. Reuse the V11 6D edge representation,
        # while keeping stair-specific command and reward gates inactive.
        # Both front wheels must support this same platform edge.
        self.v11_perception.front_completion_mode = "bilateral_same_riser"
        super().__post_init__()
        self.scene.num_envs = 256
        self.episode_length_s = 20.0
        levels = tuple(self.high_platform.height_levels)
        num_columns = 4
        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            seed=42, size=(8.0, 6.0), border_width=5.0,
            num_rows=len(levels), num_cols=num_columns, curriculum=True,
            difficulty_range=(0.0, 1.0), use_cache=False,
            sub_terrains={"high_platform": HighPlatformTerrainCfg(height_levels=levels)},
        )
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.35, 0.40, 0.45))
        self.scene.sky_light.spawn.texture_file = None
        self.scene.terrain.physics_material.restitution = 0.0

        # Keep the V11 actor ABI (57+6), action ABI (16), ray grid (21x15),
        # actuator limits and robot model. Extend only geometric admissibility.
        perception = self.v11_perception
        # TerrainImporter.terrain_types stores the generated column IDs. All
        # four columns belong to this task's high_platform sub-terrain; none
        # should be tagged as ascending/descending stairs.
        self.high_platform.terrain_type_ids = tuple(range(num_columns))
        perception.stair_terrain_type_ids = ()
        perception.ascending_stair_terrain_type_ids = ()
        perception.stair_forward_only_commands = False
        perception.max_step_height = 0.85
        perception.anticipation_distance_max = 1.50
        perception.require_clearance_at_crossing = False
        perception.require_bilateral_front_completion = True
        perception.require_bilateral_rear_support = True
        perception.bilateral_rear_support_window_frames = 50
        perception.stair_forward_command_min = 0.15
        perception.stair_forward_command_max = 0.35
        self.v10_perception.max_step_height = 0.85
        self.v10_perception.full_stair_column_start = 0
        self.v10_perception.full_stair_column_end = 4
        self.v10_perception.num_terrain_columns = 4
        self.scene.v10_pgtt_scanner.offset.pos = (0.35, 0.0, 20.0)

        commands = self.commands.base_velocity
        commands.ranges.lin_vel_x = (0.15, 0.35)
        commands.ranges.lin_vel_y = (0.0, 0.0)
        commands.ranges.ang_vel_z = (0.0, 0.0)
        commands.heading_command = False
        commands.rel_standing_envs = 0.0
        commands.rel_heading_envs = 0.0
        commands.rel_zero_vel_envs = 0.0
        commands.rel_only_lin_y_envs = 0.0
        commands.rel_only_lin_x_envs = 0.0
        commands.rel_only_ang_z_envs = 0.0
        commands.linear_velocity_deadzone = 0.0
        commands.resampling_time_range = (30.0, 30.0)
        commands.debug_vis = False

        self.events.randomize_reset_base.func = hp.reset_before_platform
        self.events.randomize_reset_base.params = {}
        self.events.randomize_push_robot = None
        self.events.randomize_apply_external_force_torque = None
        self.events.randomize_rigid_body_material.params["static_friction_range"] = (0.7, 1.2)
        self.events.randomize_rigid_body_material.params["dynamic_friction_range"] = (0.6, 1.0)
        self.events.randomize_rigid_body_material.params["restitution_range"] = (0.0, 0.05)

        # Use explicit all-four-wheel top support. No success from passing the
        # front edge, falling off the back, flying or bypassing the platform.
        self.rewards.platform_exit_success = None
        self.rewards.platform_progress = None
        self.rewards.landing_event = None
        self.rewards.clearance_progress = None
        # Do not mix the V11 stair progression/landing objectives into the
        # dedicated high-platform phase rewards below.
        self.rewards.front_hipy_participation_settlement = None
        self.rewards.front_knee_excess = None
        self.rewards.landing_center = None
        self.rewards.landing_edge = None
        self.rewards.world_forward_deficit = None
        self.rewards.world_forward_progress = None
        self.rewards.path_lateral_deviation = None
        self.rewards.path_heading_error = None
        self.rewards.stair_straightness = None
        # These V11 impact/scrape terms call the stair-only terrain-ID gate;
        # leaving stair IDs empty is correct for this task, so remove the terms.
        self.rewards.non_wheel_leg_contact = None
        self.rewards.non_wheel_leg_scrape = None
        self.rewards.wheel_impact = None
        # Permit climbing pitch up to this task's explicit safety bound without
        # the inherited rough-terrain 44-degree orientation penalty.
        self.rewards.bad_orientation_penalty = None
        # Do not impose the inherited diagonal gait symmetry during the
        # front-support then rear-follow transfer.
        self.rewards.joint_mirror = None
        # High-platform ascent has no turning or periodic gait objective.
        # Keep forward velocity tracking, but remove inherited gait/turn terms
        # even though the current command range already gates them off.
        self.rewards.track_ang_vel_z_exp = None
        self.rewards.feet_air_time_ang_z_M20 = None
        self.rewards.rotation_gait_status = None
        self.rewards.rotation_gait_symmetry = None
        self.rewards.feet_slide_ang_z_cmd = None
        self.rewards.high_platform_success = RewTerm(func=hp.platform_success_reward, weight=20.0)
        # Action curriculum: posterior support must load before front clearance;
        # then the front pair establishes support; only then can rear lift earn.
        self.rewards.rear_braced_front_lift = RewTerm(
            func=hp.rear_braced_front_lift_reward, weight=8.0,
        )
        self.rewards.front_pair_support = RewTerm(
            func=hp.front_support_event_reward, weight=8.0,
        )
        self.rewards.rear_lift_after_front_support = RewTerm(
            func=hp.rear_lift_after_front_reward, weight=8.0,
        )
        self.rewards.front_support_break = RewTerm(
            func=hp.front_support_loss_penalty, weight=-6.0,
        )
        self.rewards.premature_rear_lift = RewTerm(
            func=hp.premature_rear_lift_penalty, weight=-1.5,
        )
        self.rewards.is_terminated = RewTerm(func=hp.failed_episode, weight=-5.0)
        self.rewards.front_riser_contact.weight = -0.15
        self.terminations.front_riser_collision = None
        self.terminations.bad_orientation_2 = DoneTerm(func=hp.platform_bad_orientation)
        self.terminations.high_platform_success = DoneTerm(func=hp.platform_success, time_out=False)
        self.terminations.high_platform_bounds = DoneTerm(func=hp.platform_out_of_bounds)
        self.curriculum = HighPlatformCurriculumCfg()


@configclass
class HighPlatform50EnvCfg(HighPlatformV11EnvCfg):
    high_platform: HighPlatformTaskCfg = HighPlatformTaskCfg(height_levels=(0.50,))


@configclass
class HighPlatform80EnvCfg(HighPlatformV11EnvCfg):
    high_platform: HighPlatformTaskCfg = HighPlatformTaskCfg(height_levels=(0.80,))
