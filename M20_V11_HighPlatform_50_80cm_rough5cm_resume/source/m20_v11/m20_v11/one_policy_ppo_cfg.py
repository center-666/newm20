"""512-256-128 actor and critic for the shared terrain policy."""
from isaaclab.utils import configclass
from .multi_terrain_ppo_cfg import MultiTerrainV11GuardedPPORunnerCfg


@configclass
class M20OnePolicyPPORunnerCfg(MultiTerrainV11GuardedPPORunnerCfg):
    class_name = "m20_v11.one_policy_runner:M20OnePolicyRunner"
    experiment_name = "m20_one_policy_v11_actor_critic_context"

    def __post_init__(self):
        super().__post_init__()
        self.policy.actor_hidden_dims = [512, 256, 128]
        self.policy.critic_hidden_dims = [512, 256, 128]
        # Match the original V11 discount for the controlled continuation.
        # Keep command, reward and curriculum settings unchanged for comparison.
        self.algorithm.gamma = 0.99
