"""One actor trained jointly on the platform and V11 locomotion terrains."""
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
import math
import copy

from . import high_platform_mdp as hp
from . import one_policy_mdp as mixed
from .high_platform_env_cfg import HighPlatformTaskCfg
from .high_platform_terrain import HighPlatformTerrainCfg
from .multi_terrain_env_cfg import MultiTerrainV11GuardedEnvCfg
from .one_policy_history import terrain_history_observation
from . import one_policy_curriculum as schedule
from . import one_policy_heading as heading
from .one_policy_perception import Elevation6DCfg, randomized_actor_perception


def column_names(cfg):
    names = list(cfg.sub_terrains)
    values = [float(cfg.sub_terrains[name].proportion) for name in names]
    total = sum(values)
    if total <= 0:
        raise ValueError("Terrain proportions must be positive")
    cumulative, running = [], 0.0
    for value in values:
        running += value / total
        cumulative.append(running)
    return [names[next(i for i, upper in enumerate(cumulative)
                       if col / cfg.num_cols + 0.001 < upper)]
            for col in range(cfg.num_cols)]


@configclass
class OnePolicyHeadingCfg:
    heading_deadband: float = math.radians(2.0)
    heading_scale: float = math.radians(5.0)
    max_yaw_acceleration: float = 1.5
    yaw_rate_scale: float = 0.5
    yaw_acceleration_deadband: float = 0.25
    yaw_acceleration_scale: float = 2.0


@configclass
class M20OnePolicyEnvCfg(MultiTerrainV11GuardedEnvCfg):
    one_policy_mixed_terrain: bool = True
    high_platform: HighPlatformTaskCfg = HighPlatformTaskCfg()
    one_policy_heading: OnePolicyHeadingCfg = OnePolicyHeadingCfg()
    one_policy_elevation: Elevation6DCfg = Elevation6DCfg()

    def __post_init__(self):
        super().__post_init__()
        terrain = self.scene.terrain.terrain_generator
        terrain.size = (8.0, 6.0)
        terrain.num_rows = len(self.high_platform.height_levels)
        terrain.num_cols = 20
        terrain.curriculum = True
        terrain.difficulty_range = (0.0, 1.0)
        up = terrain.sub_terrains["pyramid_stairs_inv"]
        down = terrain.sub_terrains["pyramid_stairs"]
        schedule.register_stair_functions(up.function, down.function)
        up.function, down.function = schedule.ascending_stairs, schedule.descending_stairs
        up.step_height_range = down.step_height_range = (0.08, 0.22)
        old = terrain.sub_terrains
        variants = {"flat": copy.deepcopy(old["flat"])}
        variants["flat"].proportion = .10
        for key, template in (("pyramid_stairs", down), ("pyramid_stairs_inv", up)):
            for index, depth in enumerate(schedule.STAIR_DEPTHS):
                name = key if index == 0 else f"{key}_depth{int(depth * 100)}"
                variants[name] = copy.deepcopy(template)
                variants[name].step_width = depth
                variants[name].proportion = .05
        for key, proportion in (("boxes", .10), ("random_rough", .10),
                                ("hf_pyramid_slope", .05), ("hf_pyramid_slope_inv", .05)):
            variants[key] = copy.deepcopy(old[key])
            variants[key].proportion = proportion
        variants["high_platform"] = HighPlatformTerrainCfg(
            proportion=.20, height_levels=self.high_platform.height_levels)
        terrain.sub_terrains = variants
        names = column_names(terrain)
        self.one_policy_stair_depths = tuple(
            float(variants[n].step_width) if n.startswith("pyramid_stairs") else 0.30 for n in names)
        self.one_policy_columns = {
            "flat": tuple(i for i, n in enumerate(names) if n == "flat"),
            "rough": tuple(i for i, n in enumerate(names) if n in ("boxes", "random_rough")),
            "slope": tuple(i for i, n in enumerate(names) if n in ("hf_pyramid_slope", "hf_pyramid_slope_inv")),
            "stairs": tuple(i for i, n in enumerate(names) if n.startswith("pyramid_stairs")),
            "platform": tuple(i for i, n in enumerate(names) if n == "high_platform"),
        }
        self.high_platform.terrain_type_ids = tuple(i for i, name in enumerate(names) if name == "high_platform")
        self.v11_perception.stair_terrain_type_ids = tuple(
            i for i, name in enumerate(names) if name.startswith("pyramid_stairs"))
        self.v11_perception.ascending_stair_terrain_type_ids = tuple(
            i for i, name in enumerate(names) if name.startswith("pyramid_stairs_inv"))
        if not self.high_platform.terrain_type_ids or not self.v11_perception.ascending_stair_terrain_type_ids:
            raise RuntimeError("Mixed terrain requires both platform and ascending stairs")
        ascending = self.v11_perception.ascending_stair_terrain_type_ids
        if ascending != tuple(range(ascending[0], ascending[-1] + 1)):
            raise RuntimeError("Ascending stair columns must be contiguous")
        self.v10_perception.full_stair_column_start = ascending[0]
        self.v10_perception.full_stair_column_end = ascending[-1] + 1
        self.v10_perception.num_terrain_columns = terrain.num_cols
        self.scene.terrain.max_init_terrain_level = 0
        self.v11_perception.max_step_height = 0.85
        self.v10_perception.max_step_height = 0.85
        self.v11_perception.anticipation_distance_max = 1.50
        # Shared actor now owns elevation randomization and optional tiny H/D
        # jitter. Do not also sample the legacy feature jitter in its unused
        # actor branch; clean reward geometry remains the original V11 path.
        self.v11_perception.height_noise_std = 0.0
        self.v11_perception.distance_noise_std = 0.0
        self.v11_perception.frame_hold_probability = 0.0
        self.scene.v10_pgtt_scanner.offset.pos = (0.35, 0.0, 20.0)
        self.commands.base_velocity.class_type = mixed.OnePolicyVelocityCommand
        self.commands.base_velocity.resampling_time_range = (2.0, 4.0)
        self.events.randomize_reset_base.func = mixed.mixed_reset
        for name in ("randomize_push_robot", "randomize_apply_external_force_torque"):
            term = getattr(self.events, name, None)
            if term is not None:
                term.func = mixed.only_non_platform_event(term.func)
        self.curriculum.terrain_levels = CurrTerm(func=mixed.mixed_curriculum)
        self.observations.policy.height_scan = ObsTerm(
            func=randomized_actor_perception, noise=None, clip=(-2.0, 2.0), scale=1.0)
        self.observations.policy.terrain_history = ObsTerm(
            func=terrain_history_observation, noise=None, clip=(-2.0, 2.0), scale=1.0)
        self.observations.policy.stair_heading_error = ObsTerm(
            func=heading.heading_error_observation, noise=None, clip=(-1.0, 1.0), scale=1.0)

        # Preserve generic tracking while isolating the stair/gait objectives
        # which conflict with a platform's two-front-wheel support phase.
        platform_excluded = (
            "platform_exit_success", "platform_progress", "landing_event", "clearance_progress",
            "front_hipy_participation_settlement", "front_knee_excess", "landing_center", "landing_edge",
            "world_forward_deficit", "world_forward_progress", "path_lateral_deviation", "path_heading_error",
            "stair_straightness", "non_wheel_leg_contact", "non_wheel_leg_scrape", "wheel_impact",
            "bad_orientation_penalty", "joint_mirror", "track_ang_vel_z_exp", "feet_air_time_ang_z_M20",
            "rotation_gait_status", "rotation_gait_symmetry", "feet_slide_ang_z_cmd", "front_riser_contact",
        )
        for name in platform_excluded:
            term = getattr(self.rewards, name, None)
            if term is not None:
                term.func = mixed.only_non_platform(term.func)
        # Fixed-route yaw/lateral terms fight legitimate pre-entry turns.
        # Critical climb heading is handled by the observable heading target.
        self.rewards.path_lateral_deviation = None
        self.rewards.path_heading_error = None
        self.rewards.stair_straightness = None
        for name in ("world_forward_progress", "world_forward_deficit"):
            term = getattr(self.rewards, name, None)
            if term is not None:
                term.func = mixed.only_stair_climb(term.func)
        self.rewards.entry_hesitation = RewTerm(func=mixed.entry_hesitation, weight=-0.3)
        # High-platform pair lift is intentional: retain only its own stance
        # transition objectives, never flat-return or stair gait regularizers.
        for name in ("level_recovery", "transition_velocity", "descent_step_complete",
                     "descent_rear_follow_delay", "descent_rear_roll_consistency", "flat_orientation_l2"):
            term = getattr(self.rewards, name, None)
            if term is not None:
                term.func = mixed.only_non_platform(term.func)
        self.rewards.high_platform_success = RewTerm(func=mixed.only_platform(hp.platform_success_reward), weight=8.0)
        self.rewards.rear_braced_front_lift = RewTerm(func=mixed.only_platform(hp.rear_braced_front_lift_reward), weight=3.0)
        self.rewards.front_pair_support = RewTerm(func=mixed.only_platform(hp.front_support_event_reward), weight=3.0)
        self.rewards.rear_lift_after_front_support = RewTerm(func=mixed.only_platform(hp.rear_lift_after_front_reward), weight=3.0)
        self.rewards.front_support_break = RewTerm(func=mixed.only_platform(hp.front_support_loss_penalty), weight=-3.0)
        self.rewards.premature_rear_lift = RewTerm(func=mixed.only_platform(hp.premature_rear_lift_penalty), weight=-1.5)
        self.rewards.stair_heading_error = RewTerm(func=heading.heading_error_penalty, weight=-1.0)
        self.rewards.stair_yaw_rate_tracking = RewTerm(func=heading.yaw_rate_tracking_penalty, weight=-0.5)
        self.rewards.stair_yaw_snap = RewTerm(func=heading.yaw_snap_penalty, weight=-0.1)
        self.rewards.is_terminated = RewTerm(func=mixed.failure_termination, weight=-5.0)
        self.terminations.bad_orientation_2 = DoneTerm(func=mixed.mixed_bad_orientation)
        self.terminations.front_riser_collision.func = mixed.only_non_platform(self.terminations.front_riser_collision.func)
        self.terminations.high_platform_success = DoneTerm(func=mixed.platform_success)
        self.terminations.high_platform_bounds = DoneTerm(func=mixed.only_platform(hp.platform_out_of_bounds))
