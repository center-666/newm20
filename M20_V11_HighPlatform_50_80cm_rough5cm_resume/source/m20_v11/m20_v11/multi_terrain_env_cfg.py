"""V11 multi-terrain training with separate stair and recovery objectives."""
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
import copy

from . import multi_terrain_guard as guard
from .tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.v11_continuous_env_cfg import (
    DeeproboticsM20V11ContinuousEnvCfg,
)


@configclass
class MultiTerrainGuardCfg:
    min_width: float = 0.25
    step_width: float = 0.30
    skip_margin: float = 0.03
    support_force: float = 5.0
    violation_time_s: float = 0.06
    terminate_on_multi_lift: bool = False
    # Contact-point diagnostics: keep V11's 1 N / three-frame collision gate.
    use_riser_contact_points: bool = False
    contact_buffer_size: int = 32
    # Clean V11 edge estimates come from a 10 cm grid: half-cell + 1 cm.
    face_position_tolerance: float = 0.06
    face_normal_cosine: float = 0.70
    front_lift_min_height: float = 0.01
    rear_free_reach: float = 0.18
    rear_reach_scale: float = 0.15
    knee_slack: float = 0.20
    knee_scale: float = 0.20
    uneven_height: float = 0.08
    flat_height_tolerance: float = 0.06
    flat_confirmation_s: float = 0.10
    recovery_duration_s: float = 1.50
    recovery_min_clearance: float = 0.40
    recovery_height_scale: float = 0.15


@configclass
class MultiTerrainV11GuardedEnvCfg(DeeproboticsM20V11ContinuousEnvCfg):
    multi_terrain_guard: MultiTerrainGuardCfg = MultiTerrainGuardCfg()

    def __post_init__(self):
        super().__post_init__()
        # The shared task can restore the original V11 stair credit while the
        # separate guarded benchmark retains its own neutral-step reward.
        self._v11_stair_reward_terms = {
            name: copy.deepcopy(getattr(self.rewards, name, None))
            for name in ('landing_event', 'clearance_progress', 'front_hipy_participation_settlement')
        }
        self.scene.num_envs = 256
        self.scene.terrain.visual_material = None
        self.scene.sky_light.spawn.texture_file = None
        # Preserve the full V11 actor ABI.  Do not force a lead side or style.
        self.v11_perception.soft_alternation = True
        self.v11_perception.soft_alternation_curriculum_gate = False
        self.v11_perception.stair_forward_only_commands = False
        self.v11_perception.enable_persistent_descent_rear_phase = True
        width = self.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs_inv"].step_width
        self.multi_terrain_guard.step_width = float(width)
        commands = self.commands.base_velocity
        commands.ranges.lin_vel_x = (-1.0, 1.0)
        commands.ranges.lin_vel_y = (-0.5, 0.5)
        commands.ranges.ang_vel_z = (-1.0, 1.0)
        commands.resampling_time_range = (2.0, 5.0)
        commands.heading_command = False
        commands.rel_heading_envs = 0.0
        commands.debug_vis = False
        # V11's old landing event pays only alternating front sides.  Replace
        # that credit with side-neutral physical completion; V11's two-riser
        # observation stays untouched.
        self.rewards.landing_event = RewTerm(func=guard.stair_step_reward, weight=5.0)
        self.rewards.clearance_progress = None
        self.rewards.front_hipy_participation_settlement = None
        self.rewards.stair_width = RewTerm(func=guard.stair_width_cost, weight=-2.0)
        self.rewards.descent_rear_posture = RewTerm(func=guard.descent_rear_cost, weight=-2.0)
        self.rewards.level_recovery = RewTerm(func=guard.level_recovery_cost, weight=-3.0)
        self.rewards.transition_velocity = RewTerm(func=guard.transition_velocity_reward, weight=2.0)
        self.terminations.invalid_stair_motion = DoneTerm(func=guard.invalid_stair_motion)


__all__ = ["MultiTerrainV11GuardedEnvCfg", "MultiTerrainGuardCfg"]
