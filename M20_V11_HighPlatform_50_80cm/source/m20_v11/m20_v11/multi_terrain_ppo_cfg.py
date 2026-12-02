"""Separate logs and checkpoints for the V11 multi-terrain training task."""
from isaaclab.utils import configclass
from .tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.agents.rsl_rl_ppo_cfg import (
    DeeproboticsM20V11ContinuousPPORunnerCfg,
)


@configclass
class MultiTerrainV11GuardedPPORunnerCfg(DeeproboticsM20V11ContinuousPPORunnerCfg):
    experiment_name = "m20_v11_multi_terrain_guarded"
    max_iterations = 30000
    num_steps_per_env = 24
    save_interval = 100
    resume = False
