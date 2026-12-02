from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

@configclass
class DeeproboticsM20RoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 100
    experiment_name = "deeprobotics_m20_rough"
    empirical_normalization = False
    clip_actions = 100
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.003,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

@configclass
class DeeproboticsM20V11ContinuousPPORunnerCfg(DeeproboticsM20RoughPPORunnerCfg):
    """From-scratch V11 configuration; long runs require the landing gate."""

    class_name = "m20_v11.v11_continuous_runner:V11ContinuousRunner"
    max_iterations = 2000
    # Preserve denser V11 checkpoints so the landing-learning transition can
    # be inspected and rolled back at 100-iteration resolution.
    save_interval = 100
    experiment_name = "M20-V11-Continuous-Landing"
    resume = False
    load_run = None
    load_checkpoint = None

    def __post_init__(self):
        super().__post_init__()
        self.policy.class_name = "V11ContinuousActorCritic"
        self.policy.actor_hidden_dims = [512, 256, 128]
        self.policy.critic_hidden_dims = [512, 256, 128]
        self.policy.activation = "elu"
        self.policy.actor_obs_normalization = False
        self.policy.critic_obs_normalization = False
