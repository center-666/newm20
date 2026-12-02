"""One actor trained jointly on the platform and V11 locomotion terrains."""
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporter
from isaaclab.utils import configclass
import math
import copy

from . import high_platform_mdp as hp
from . import one_policy_mdp as mixed
from .high_platform_env_cfg import HighPlatformTaskCfg
from .high_platform_terrain import HighPlatformTerrainCfg
from .multi_terrain_env_cfg import MultiTerrainV11GuardedEnvCfg
from . import one_policy_curriculum as schedule
from . import one_policy_heading as heading
from .one_policy_perception import Elevation6DCfg, randomized_actor_perception


def rectangular_boxes(difficulty, cfg):
    from m20_v11.rectangular_boxes import rectangular_boxes as generate
    return generate(difficulty, cfg)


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


class RiserContactTerrainImporter(TerrainImporter):
    """A stationary kinematic terrain exposes GPU contact patches to PhysX filters.

    The mesh/material/pose are unchanged. No velocities or kinematic targets are
    commanded. GPU detailed-contact filtering does not support plain static shapes.
    """
    def import_mesh(self, name, mesh):
        super().import_mesh(name, mesh)
        from isaacsim.core.utils.prims import get_prim_at_path
        from pxr import UsdPhysics, PhysxSchema
        prim = get_prim_at_path(f"{self.cfg.prim_path}/{name}")
        rigid = UsdPhysics.RigidBodyAPI.Apply(prim)
        rigid.CreateRigidBodyEnabledAttr(True)
        rigid.CreateKinematicEnabledAttr(True)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(1.0)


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
        self.multi_terrain_guard.use_riser_contact_points = True
        self.scene.terrain.class_type = RiserContactTerrainImporter
        # Separate one-body sensors preserve Isaac Lab's one-to-many filtering contract.
        for side in ("fl", "fr"):
            setattr(self.scene, f"stair_{side}_contact", ContactSensorCfg(
                prim_path=f"{{ENV_REGEX_NS}}/Robot/{side}_wheel",
                update_period=self.sim.dt, history_length=0,
                filter_prim_paths_expr=["/World/ground/terrain"],
                max_contact_data_count_per_prim=self.multi_terrain_guard.contact_buffer_size,
            ))
        terrain = self.scene.terrain.terrain_generator
        terrain.size = (8.0, 6.0)
        terrain.num_rows = len(schedule.STAIR_HEIGHTS)
        terrain.num_cols = 20
        terrain.curriculum = True
        terrain.difficulty_range = (0.0, 1.0)
        old = terrain.sub_terrains
        variants = {"flat": copy.deepcopy(old["flat"])}
        variants["flat"].proportion = .10
        schedule.register_stair_functions(old['pyramid_stairs_inv'].function,
                                          old['pyramid_stairs'].function)
        for key, function in (("pyramid_stairs", schedule.descending_stairs),
                              ("pyramid_stairs_inv", schedule.ascending_stairs)):
            for index, depth in enumerate(schedule.STAIR_DEPTHS):
                name = key if index == 0 else f'{key}_depth{int(depth * 100)}'
                variants[name] = copy.deepcopy(old[key])
                variants[name].function = function
                variants[name].step_width = depth
                variants[name].step_height_range = (.08, .22)
                variants[name].proportion = .05
        variants["boxes"] = copy.deepcopy(old["boxes"])
        variants["boxes"].proportion = .10
        variants["boxes"].grid_height_range = (0.0, 0.05)
        variants["gravel"] = copy.deepcopy(old["boxes"])
        variants["gravel"].proportion = .10
        variants["gravel"].grid_width = 0.16
        variants["gravel"].grid_height_range = (0.0, 0.025)
        for key, proportion in (("hf_pyramid_slope", .05), ("hf_pyramid_slope_inv", .05)):
            variants[key] = copy.deepcopy(old[key])
            variants[key].proportion = proportion
        variants["boxes"].function = rectangular_boxes
        variants["gravel"].function = rectangular_boxes
        variants["high_platform"] = HighPlatformTerrainCfg(
            proportion=.20, height_levels=schedule.PLATFORM_ROW_HEIGHTS)
        terrain.sub_terrains = variants
        names = column_names(terrain)
        v11_stair_depth = float(variants["pyramid_stairs"].step_width)
        self.one_policy_stair_depths = tuple(
            float(variants[n].step_width) if n.startswith("pyramid_stairs") else v11_stair_depth
            for n in names
        )
        self.one_policy_columns = {
            "flat": tuple(i for i, n in enumerate(names) if n == "flat"),
            "rough": tuple(i for i, n in enumerate(names) if n in ("boxes", "gravel")),
            "slope": tuple(i for i, n in enumerate(names) if n in ("hf_pyramid_slope", "hf_pyramid_slope_inv")),
            "stairs": tuple(i for i, n in enumerate(names) if n.startswith("pyramid_stairs")),
            "platform": tuple(i for i, n in enumerate(names) if n == "high_platform"),
        }
        self.one_policy_column_names = tuple(names)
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
        for name in (
            "lin_vel_z_l2", "ang_vel_xy_l2", "flat_orientation_l2",
            "hipx_joint_pos_penalty", "hipy_joint_pos_penalty", "knee_joint_pos_penalty",
            "action_rate_l2", "action_smooth_l2",
        ):
            term = getattr(self.rewards, name, None)
            if term is not None:
                term.func = mixed.scale_on_rough(term.func, 0.5)
        self.scene.terrain.max_init_terrain_level = 0
        # Physical completion is reachable on either side; alternating is a
        # bonus, never a hard order or a requirement to keep an anchor loaded.
        self.v11_perception.soft_alternation = True
        self.v11_perception.soft_alternation_curriculum_gate = False
        self.v11_perception.enable_persistent_descent_rear_phase = True
        self.v11_perception.descent_rear_follow_timeout_frames = 200
        for name, term in getattr(self, '_v11_stair_reward_terms', {}).items():
            setattr(self.rewards, name, copy.deepcopy(term))
        self.rewards.landing_event = RewTerm(func=mixed.stair_physical_completion_reward, weight=1.0)
        self.rewards.stair_alternating_bonus = RewTerm(func=mixed.stair_alternating_bonus, weight=0.5)
        self.rewards.platform_exit_success = RewTerm(func=mixed.stair_top_success_reward, weight=5.0)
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
        self.commands.base_velocity.ranges.lin_vel_x = (-2.0, 2.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-2.0, 2.0)
        self.commands.base_velocity.resampling_time_range = (2.0, 4.0)
        self.events.randomize_reset_base.func = mixed.mixed_reset
        for name in ("randomize_push_robot", "randomize_apply_external_force_torque"):
            term = getattr(self.events, name, None)
            if term is not None:
                term.func = mixed.only_non_platform_event(term.func)
        self.curriculum.terrain_levels = CurrTerm(func=mixed.mixed_curriculum)
        self.observations.policy.height_scan = ObsTerm(
            func=randomized_actor_perception, noise=None, clip=(-2.0, 2.0), scale=1.0)
        self.observations.policy.terrain_history = None
        self.observations.critic.platform_context = ObsTerm(
            func=hp.platform_critic_context, noise=None, scale=1.0)
        # Mixed curriculum replaces the writer of these legacy debug values.
        for name in ('terrain_tracking_score_mean', 'terrain_forward_progress_score_mean',
                     'terrain_platform_success_rate', 'terrain_move_up_rate', 'terrain_move_down_rate'):
            setattr(self.curriculum, name, None)
        for name in tuple(vars(self.curriculum)):
            if name.startswith('v11_'):
                setattr(self.curriculum, name, None)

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
                     "descent_rear_follow_delay", "descent_rear_roll_consistency", "flat_orientation_l2",
                     "lin_vel_z_l2", "ang_vel_xy_l2",
                     "hipy_joint_pos_penalty", "knee_joint_pos_penalty", "stand_still",
                     "pure_yaw_xy_drift", "stair_width", "descent_rear_posture"):
            term = getattr(self.rewards, name, None)
            if term is not None:
                term.func = mixed.only_non_platform(term.func)
        # Finishing is worth more than all intermediate shaping combined (9).
        self.rewards.high_platform_success = RewTerm(func=mixed.only_platform(hp.platform_success_reward), weight=12.0)
        self.rewards.rear_braced_front_lift = RewTerm(func=mixed.only_platform(hp.rear_braced_front_lift_reward), weight=1.5)
        self.rewards.front_pair_clearance = RewTerm(func=mixed.only_platform(hp.front_pair_clearance_reward), weight=1.5)
        self.rewards.front_pair_support = RewTerm(func=mixed.only_platform(hp.front_support_event_reward), weight=3.0)
        self.rewards.rear_lift_after_front_support = RewTerm(func=mixed.only_platform(hp.rear_lift_after_front_reward), weight=1.5)
        self.rewards.rear_pair_clearance = RewTerm(func=mixed.only_platform(hp.rear_pair_clearance_reward), weight=1.5)
        self.rewards.front_support_break = RewTerm(func=mixed.only_platform(hp.front_support_loss_penalty), weight=-3.0)
        self.rewards.platform_incomplete_settlement = RewTerm(
            func=mixed.only_platform(hp.incomplete_platform_settlement), weight=1.0)
        # Preserve useful partial attempts: retain at most 4.5 of the 9 shaping
        # points on failure, below the separately paid 5-point failure cost.
        self.high_platform.incomplete_shaping_retention = 0.5
        stage_budget = sum(getattr(self.rewards, name).weight for name in (
            'rear_braced_front_lift', 'front_pair_clearance', 'front_pair_support',
            'rear_lift_after_front_support', 'rear_pair_clearance'))
        if stage_budget * self.high_platform.incomplete_shaping_retention >= 5.0:
            raise ValueError('Retained platform shaping must remain below its failure cost')
        # Rear push-off may legitimately begin before the front pair lands.
        # Keep this quantity as a diagnostic, not a rigid ordering penalty.
        self.rewards.premature_rear_lift = None
        for name, scale in (('track_lin_vel_xy_exp', 0.0),
                            ('action_rate_l2', .25), ('action_smooth_l2', .25),
                            ('contact_forces', .25)):
            term = getattr(self.rewards, name, None)
            if term is not None:
                term.func = mixed.platform_phase_scale(term.func, scale)
        self.rewards.stair_heading_error = RewTerm(func=heading.heading_error_penalty, weight=-1.0)
        self.rewards.stair_yaw_rate_tracking = RewTerm(func=heading.yaw_rate_tracking_penalty, weight=-0.5)
        self.rewards.stair_yaw_snap = RewTerm(func=heading.yaw_snap_penalty, weight=-0.1)
        for name in ('clearance_progress', 'front_hipy_participation_settlement', 'front_knee_excess',
                     'landing_center', 'landing_edge', 'front_riser_contact', 'stair_width'):
            term = getattr(self.rewards, name, None)
            if term is not None:
                term.func = mixed.only_stair_direction(term.func)
        for name in ('descent_step_complete', 'descent_rear_follow_delay',
                     'descent_rear_roll_consistency', 'descent_rear_posture'):
            term = getattr(self.rewards, name, None)
            if term is not None:
                term.func = mixed.only_stair_direction(term.func, ascending=False)
        self.rewards.is_terminated = RewTerm(func=mixed.failure_termination, weight=-5.0)
        self.terminations.bad_orientation_2 = DoneTerm(func=mixed.mixed_bad_orientation)
        # SoftAlt's inherited collision function returns physical contact only.
        # Keep the separate cross-step reason visible in TensorBoard.
        self.terminations.front_riser_collision.func = mixed.only_stair_direction(self.terminations.front_riser_collision.func)
        self.terminations.stair_cross_step = DoneTerm(
            func=mixed.only_stair_direction(self.terminations.invalid_stair_motion.func))
        self.terminations.invalid_stair_motion = None
        self.terminations.high_platform_success = DoneTerm(func=mixed.platform_success)
        self.terminations.high_platform_bounds = DoneTerm(func=mixed.only_platform(hp.platform_out_of_bounds))
