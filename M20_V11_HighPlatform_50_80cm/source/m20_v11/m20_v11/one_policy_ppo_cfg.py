"""Larger MLP for the shared terrain policy."""
from isaaclab.utils import configclass
from .multi_terrain_ppo_cfg import MultiTerrainV11GuardedPPORunnerCfg


@configclass
class M20OnePolicyPPORunnerCfg(MultiTerrainV11GuardedPPORunnerCfg):
    class_name = "m20_v11.one_policy_runner:M20OnePolicyRunner"
    experiment_name = "m20_one_policy_terrain_history"

    def __post_init__(self):
        super().__post_init__()
        self.policy.actor_hidden_dims = [1024, 512, 256, 128]
        self.policy.critic_hidden_dims = [1024, 512, 256, 128]
