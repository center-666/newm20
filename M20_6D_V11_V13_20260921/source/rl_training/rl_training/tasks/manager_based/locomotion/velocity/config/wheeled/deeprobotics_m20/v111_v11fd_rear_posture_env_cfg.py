"""V11.1: saved V11-FD baseline plus the pre-thigh rear posture repair."""

from __future__ import annotations

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass

import rl_training.tasks.manager_based.locomotion.velocity.mdp as mdp

from .v11_flat_descent_env_cfg import DeeproboticsM20V11FlatDescentEnvCfg


@configclass
class M20V111RearPostureCfg:
    """Single numerical ledger for the three retained descent bounds."""

    rear_extension_free_reach: float = 0.05
    rear_extension_scale: float = 0.12
    rear_extension_max_penalty: float = 1.0
    rear_extension_weight: float = 0.75
    rear_knee_flexion_free: float = 0.20
    rear_knee_flexion_scale: float = 0.25
    rear_knee_flexion_max_penalty: float = 1.0
    rear_knee_flexion_weight: float = 0.50
    rear_roll_weight: float = 0.10
    # Contact-backed level ground at either end of a stair flight. This uses
    # root height above the wheel support plane and no leg-angle target.
    exit_confirmation_frames: int = 5
    exit_support_height_tolerance: float = 0.06
    exit_body_clearance_free_height: float = 0.38
    exit_body_clearance_scale: float = 0.10
    exit_body_clearance_max_penalty: float = 1.0
    exit_body_clearance_weight: float = 1.0


@configclass
class DeeproboticsM20V111V11FDRearPostureEnvCfg(DeeproboticsM20V11FlatDescentEnvCfg):
    """Keep the saved V11-FD run intact except for three rear-leg bounds."""

    v111_rear_posture: M20V111RearPostureCfg = M20V111RearPostureCfg()

    def __post_init__(self):
        super().__post_init__()
        cfg = self.v111_rear_posture

        # The named 2026-09-02 run is the baseline authority.  Restore source
        # drift added after that run before installing the V11.1 delta.
        self.scene.terrain.max_init_terrain_level = 5
        for terrain in self.scene.terrain.terrain_generator.sub_terrains.values():
            terrain.size = (8.0, 8.0)
        for name in ("random_rough", "hf_pyramid_slope", "hf_pyramid_slope_inv"):
            self.scene.terrain.terrain_generator.sub_terrains[name].slope_threshold = 0.75
        self.v11_perception.enable_persistent_descent_rear_phase = False
        self.rewards.safe_front_landing_progress = None
        self.rewards.single_front_hard_landing = None
        self.rewards.descent_rear_support_progress = None
        for name, keys in {
            "action_rate_l2": ("descent_rear_hipy_scale", "descent_rear_knee_scale"),
            "action_smooth_l2": ("descent_rear_hipy_scale", "descent_rear_knee_scale"),
            "hipy_joint_pos_penalty": ("descent_rear_joint_names", "descent_rear_active_scale"),
            "knee_joint_pos_penalty": ("descent_rear_joint_names", "descent_rear_active_scale"),
        }.items():
            params = getattr(self.rewards, name).params
            for key in keys:
                params.pop(key, None)
        self.rewards.joint_mirror.func = mdp.joint_mirror
        self.rewards.joint_mirror.params.pop("descent_rear_follow_scale", None)
        for name in (
            "v11_descent_rear_support_event_rate", "v11_fd_safe_support_event_rate",
            "v11_fd_hard_candidate_event_rate",
        ):
            setattr(self.curriculum, name, None)

        self.rewards.v111_descent_rear_extension = RewTerm(
            func=mdp.v111_descent_rear_extension_penalty,
            weight=cfg.rear_extension_weight,
            params={
                "free_reach": cfg.rear_extension_free_reach,
                "reach_scale": cfg.rear_extension_scale,
                "max_penalty": cfg.rear_extension_max_penalty,
                "sensor_cfg": SceneEntityCfg("v10_pgtt_scanner"),
            },
        )
        self.rewards.v111_descent_rear_knee_flexion = RewTerm(
            func=mdp.v111_descent_rear_knee_flexion_penalty,
            weight=cfg.rear_knee_flexion_weight,
            params={
                "free_flexion": cfg.rear_knee_flexion_free,
                "flexion_scale": cfg.rear_knee_flexion_scale,
                "max_penalty": cfg.rear_knee_flexion_max_penalty,
            },
        )
        self.rewards.v111_descent_rear_roll = RewTerm(
            func=mdp.v111_descent_rear_roll_penalty,
            weight=cfg.rear_roll_weight,
            params={"sensor_cfg": SceneEntityCfg("v10_pgtt_scanner")},
        )
        self.rewards.v111_level_exit_body_clearance = RewTerm(
            func=mdp.v111_level_exit_body_clearance_penalty,
            weight=cfg.exit_body_clearance_weight,
            params={
                "free_height": cfg.exit_body_clearance_free_height,
                "height_scale": cfg.exit_body_clearance_scale,
                "max_penalty": cfg.exit_body_clearance_max_penalty,
                "sensor_cfg": SceneEntityCfg("v10_pgtt_scanner"),
            },
        )

        for key in (
            "course_active_rate", "rear_extension_max_mean",
            "rear_contact_fraction", "rear_roll_error_mean",
            "rear_knee_flexion_mean", "rear_knee_flexion_rate",
            "top_exit_active_rate", "bottom_exit_active_rate",
            "exit_body_clearance_mean", "exit_low_body_rate",
        ):
            setattr(
                self.curriculum, f"v111_{key}",
                CurrTerm(func=mdp.v111_rear_posture_metric, params={"key": key}),
            )

        for name in (
            "rear_extension_scale", "rear_extension_max_penalty",
            "rear_extension_weight", "rear_knee_flexion_scale",
            "rear_knee_flexion_max_penalty", "rear_knee_flexion_weight",
            "rear_roll_weight", "exit_support_height_tolerance",
            "exit_body_clearance_free_height", "exit_body_clearance_scale",
            "exit_body_clearance_max_penalty", "exit_body_clearance_weight",
        ):
            if float(getattr(cfg, name)) <= 0.0:
                raise RuntimeError(f"V11.1 rear posture value {name} must be positive.")
        if float(cfg.rear_extension_free_reach) < 0.0:
            raise RuntimeError("V11.1 rear extension free reach must be non-negative.")
        if float(cfg.rear_knee_flexion_free) < 0.0:
            raise RuntimeError("V11.1 rear knee free flexion must be non-negative.")
        if int(cfg.exit_confirmation_frames) < 2:
            raise RuntimeError("V11.1 level exit must require temporal confirmation.")
        print("V111_BASE_IS_SAVED_V11_FD=YES", flush=True)
        print("V111_DESCENT_REAR_EXTENSION_BOUND=YES", flush=True)
        print("V111_DESCENT_REAR_KNEE_FOLD_BOUND=YES", flush=True)
        print("V111_DESCENT_REAR_ROLL_BOUND=YES", flush=True)
        print("V111_REAR_THIGH_PARALLEL_PENALTY=NO", flush=True)
        print("V111_TOP_BOTTOM_LEVEL_EXIT_CLEARANCE=YES", flush=True)
        print("V111_V13_ASCENT_OR_ALTERNATION_DELTA=NO", flush=True)
        print("V111_ACTOR_OBS_DIM=63", flush=True)
        print("V111_ACTION_DIM=16", flush=True)


__all__ = ["DeeproboticsM20V111V11FDRearPostureEnvCfg", "M20V111RearPostureCfg"]
