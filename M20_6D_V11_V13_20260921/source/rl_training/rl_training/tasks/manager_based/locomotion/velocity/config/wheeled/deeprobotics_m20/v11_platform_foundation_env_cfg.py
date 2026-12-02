"""High-platform foundation, revision 1: original V11 with stair exit repair only."""
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm, EventTermCfg as EventTerm
from rl_training import v11_platform_transition as transition
import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp
from .v11_continuous_env_cfg import DeeproboticsM20V11ContinuousEnvCfg
from .agents.rsl_rl_ppo_cfg import DeeproboticsM20V11ContinuousPPORunnerCfg
from rl_training.v11_high_platform_cfg import SinglePlatformCfg,install
from rl_training.v11_b1_course_cfg import B1EntryCourseCfg
import inspect


def replace_reward_func(term, replacement):
    # Isaac Lab validates parameter names through inspect.signature, including
    # optional SceneEntityCfg inputs. Preserve that contract on our wrappers.
    replacement.__signature__ = inspect.signature(term.func)
    term.func = replacement


@configclass
class V11PlatformTransitionCfg:
    stair_credit_transfer_repair: bool = True
    b1_descent_feedback: bool = True
    first_swing_envelope: bool = True
    owned_stair_stride: bool = True
    b1_surface_credit: bool = True
    ascent_speed_track_scale: float = .90
    first_swing_pre_clearance_m: float = .12
    first_swing_post_clearance_m: float = .06
    first_swing_height_scale_m: float = .10
    first_swing_B1_reward: float = 2.
    first_swing_B2_cost: float = 1.5
    descent_flat_confirmation_s: float = .12
    rear_swing_grace_s: float = .30
    rear_swing_ramp_s: float = .30
    rear_swing_min_knee_deg: float = 60.
    rear_swing_min_thigh_deg: float = 15.
    descent_min_support_length_m: float = .45
    descent_min_support_width_m: float = .25
    descent_support_grace_s: float = .30
    descent_support_ramp_s: float = .30
    descent_four_support_confirmation_s: float = .06
    reject_continuous_slopes: bool = True
    edge_residual_min_m: float = .03
    stair_min_height_m: float = .08
    stair_max_height_m: float = .22
    stair_height_tolerance_m: float = .002
    edge_corridor_half_width_m: float = .20
    slope_min_gradient: float = .12
    slope_corridor_half_width_m: float = .35
    slope_min_samples: int = 4
    rear_knee_min_deg: float = 80.
    rear_knee_max_deg: float = 140.
    rear_knee_scale_deg: float = 20.
    rear_thigh_min_body_angle_deg: float = 30.
    rear_thigh_angle_scale_deg: float = 12.
    support_force_n: float = 5.0
    level_tolerance_m: float = .035
    confirmation_s: float = .02
    blend_s: float = .50
    straddling_restore_scale: float = .20
    # Initial envelope, subject to Isaac rollout calibration; not a rigid pose.
    min_clearance_m: float = .52
    clearance_scale_m: float = .15
    rear_free_reach_m: float = .25
    rear_reach_scale_m: float = .15
    descent_pitch_free_rad: float = .25
    tracking_floor: float = .25
    exit_joint_slack_rad: float = .15
    descent_min_body_clearance_m: float = .46
    descent_clearance_scale_m: float = .12


@configclass
class M20V11PlatformFoundationEnvCfg(DeeproboticsM20V11ContinuousEnvCfg):
    b1_entry_course: B1EntryCourseCfg = B1EntryCourseCfg()
    v11_platform_transition: V11PlatformTransitionCfg = V11PlatformTransitionCfg()
    single_platform: SinglePlatformCfg = SinglePlatformCfg()

    def __post_init__(self):
        super().__post_init__()
        # 50 cm is a lead-in warm-up, not evidence of narrow-first-tread skill.
        self.b1_entry_course.initial_stage_distribution = (.20, .35, .45)
        self.b1_entry_course.warmup_B1_promote_rate = .65
        self.b1_entry_course.narrow_chain_promote_rate = .40
        self.b1_entry_course.narrow_chain_demote_rate = .08
        p=self.v11_platform_transition
        if not (0.0 < p.ascent_speed_track_scale <= 1.0
                and p.rear_swing_grace_s >= 0 and p.rear_swing_ramp_s > 0 and p.descent_flat_confirmation_s > 0
                and p.descent_min_support_length_m > 0 and p.descent_min_support_width_m > 0
                and p.descent_support_grace_s >= 0 and p.descent_support_ramp_s > 0
                and p.descent_four_support_confirmation_s > 0):
            raise ValueError('Invalid stair credit/transfer repair envelope')
        # Requested stair-height range; retain V11 proportions/tread/curriculum.
        for name in ('pyramid_stairs','pyramid_stairs_inv'):
            self.scene.terrain.terrain_generator.sub_terrains[name].step_height_range = (.08,.22)
        self.v11_perception.min_step_height = .08
        self.v11_perception.max_step_height = .22
        self.v11_perception.enable_persistent_descent_rear_phase = True
        self.v11_perception.enable_stair_credit_repair = p.stair_credit_transfer_repair
        self.v11_perception.require_first_l1_before_next_edge = True
        # Task-local opt-in: every credited face is adjacent; alternating or
        # bilateral completions are accepted. The original V11 is unchanged.
        self.v11_perception.strict_stair_step_order = True
        self.v11_perception.stair_entry_geometry_guard = True
        self.v11_perception.terrain_identity_tracking = True
        self.v11_perception.soft_alternation = True
        self.v11_perception.soft_alternation_curriculum_gate = False
        self.rewards.landing_event = RewTerm(func=transition.post_l1_physical_completion_reward, weight=1.0)
        # Pay the verified B1 event once; retain full reference motion rewards.
        self.rewards.first_lead_l1 = RewTerm(func=transition.first_lead_l1_reward, weight=2.0)
        self.rewards.transition_b1_placement = RewTerm(
            func=transition.b1_placement_reward, weight=.25,
        )
        self.rewards.transition_b1_load = RewTerm(
            func=transition.b1_load_reward, weight=.5,
        )
        self.rewards.transition_first_swing_b2 = RewTerm(
            func=transition.first_swing_b2_cost, weight=-1.5,
        )
        replace_reward_func(self.rewards.hipy_joint_pos_penalty, transition.recovery_joint_cost)
        replace_reward_func(self.rewards.knee_joint_pos_penalty, transition.recovery_joint_cost)
        replace_reward_func(self.rewards.flat_orientation_l2, transition.recovery_orientation_cost)
        replace_reward_func(self.rewards.track_lin_vel_xy_exp, transition.posture_track_linear)
        replace_reward_func(self.rewards.track_ang_vel_z_exp, transition.posture_track_yaw)
        replace_reward_func(self.rewards.world_forward_progress, transition.posture_forward_progress)
        # Keep recovery driven by the existing blended V11 posture terms.
        # Avoid adding a second clearance objective during terrain exit.
        self.rewards.transition_clearance = None
        self.rewards.transition_rear_drag = RewTerm(func=transition.rear_drag_cost, weight=-.5)
        self.rewards.transition_descent_pitch = RewTerm(func=transition.excessive_descent_pitch_cost, weight=-.5)
        self.rewards.transition_rear_knee = RewTerm(func=transition.rear_knee_cost, weight=-.5)
        self.rewards.transition_rear_thigh = RewTerm(func=transition.rear_thigh_cost, weight=-.75)
        # Nominal joint recovery is already blended through the V11 joint
        # penalties above, so a second rear-pose cost is redundant here.
        self.rewards.transition_recovery_rear_posture = None
        self.rewards.transition_top_front_hold = RewTerm(
            func=transition.top_front_unnecessary_lift_cost, weight=-3.0,
        )
        self.rewards.transition_ascent_first_tread_transfer = RewTerm(
            func=transition.first_tread_transfer_posture_reward_cost, weight=-.75,
        )
        self.rewards.transition_descent_body = RewTerm(func=transition.descent_body_collapse_cost, weight=-2.0)
        self.rewards.transition_descent_leg_compaction = RewTerm(func=transition.descent_all_leg_compaction_cost, weight=-.5)
        self.rewards.transition_rear_swing = RewTerm(func=transition.rear_swing_cost, weight=-.75)
        self.rewards.transition_descent_four_support = RewTerm(func=transition.descent_four_support_cost, weight=-.75)
        self.rewards.transition_stair_skip = RewTerm(func=transition.stair_skip_cost, weight=-1.0)
        self.rewards.transition_first_tread_bypass = RewTerm(func=transition.first_tread_bypass_cost, weight=-.75)
        if p.first_swing_envelope:
            if not (p.first_swing_pre_clearance_m >= p.first_swing_post_clearance_m > 0
                    and p.first_swing_height_scale_m > 0 and p.first_swing_B1_reward > 0 and p.first_swing_B2_cost > 0):
                raise ValueError('Invalid first-swing envelope')
            # Replace early B2 cost and first-touch settlement; do not stack them.
            self.rewards.transition_first_swing_b2 = None
            self.rewards.transition_first_tread_bypass = None
            # After the first physical B1 landing, leave stride length to PPO.
            self.rewards.transition_stair_skip = None
            self.rewards.first_lead_l1 = None
            self.rewards.first_swing_height = RewTerm(func=transition.first_swing_height_cost,weight=-.75)
            self.rewards.first_swing_landing = RewTerm(func=transition.first_swing_landing_reward,weight=1.)
        self.rewards.transition_front_pair_liftoff = RewTerm(
            func=mdp.v11_simultaneous_front_liftoff_penalty,
            weight=-.5,
            params={"rise_speed_threshold": .15},
        )
        self.rewards.transition_front_swing_order = RewTerm(
            func=mdp.v11_front_swing_order_penalty,
            weight=-1.0,
        )
        if p.owned_stair_stride:
            if not (p.first_swing_envelope and p.b1_surface_credit and p.stair_credit_transfer_repair):
                raise ValueError('Owned stair stride requires locked B1 and first-swing evidence')
            self.rewards.stride_over_two = RewTerm(func=transition.stride_over_two_cost, weight=-1.0)
        self.events.reset_v11_platform_transition = EventTerm(func=transition.reset_transition, mode='reset')
        if self.single_platform.enabled:install(self)
        elif self.b1_entry_course.enabled:
            raise ValueError('B1 entry course requires the Foundation mixed-terrain layout')


@configclass
class M20V11PlatformFoundationPPORunnerCfg(DeeproboticsM20V11ContinuousPPORunnerCfg):
    # Explicit opt-in transfer of compatible original V11 weights. None keeps
    # random initialization; this never silently changes a running experiment.
    pretrained_v11_checkpoint: str | None = None
    experiment_name = 'M20-V11-Platform-Foundation'
    class_name = 'rl_training.v11_high_platform_cfg:V11MixedPlatformRunner'
    save_interval = 200
