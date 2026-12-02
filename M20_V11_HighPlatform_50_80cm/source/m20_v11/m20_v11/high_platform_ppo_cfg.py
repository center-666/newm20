"""PPO uses the unchanged V11 MLP runner and 63D actor contract."""
from isaaclab.utils import configclass
from .tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.agents.rsl_rl_ppo_cfg import (
    DeeproboticsM20V11ContinuousPPORunnerCfg,
)


@configclass
class HighPlatformPPORunnerCfg(DeeproboticsM20V11ContinuousPPORunnerCfg):
    experiment_name = "m20_v11_high_platform_50_80cm"
    max_iterations = 30000
    num_steps_per_env = 24
    save_interval = 100
    resume = False
    load_run = None
    load_checkpoint = None
