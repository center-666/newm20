"""One shared dense ActorCritic compatible with RSL-RL 3.0.1."""
from __future__ import annotations

import math
import torch
from rsl_rl.modules import ActorCritic


class SingleTeacherActorCritic(ActorCritic):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.noise_std_type != "log":
            raise ValueError("SingleTeacherActorCritic requires log exploration std.")
        # Match the old teacher's stable-from-scratch output initialization.
        output = [m for m in self.actor.modules() if isinstance(m, torch.nn.Linear)][-1]
        torch.nn.init.orthogonal_(output.weight, gain=0.01)
        torch.nn.init.zeros_(output.bias)

    def update_distribution(self, obs):
        # Bound exploration without changing the deterministic shared actor.
        mean = self.actor(obs)
        std = self.log_std.clamp(math.log(0.05), math.log(0.8)).exp().expand_as(mean)
        self.distribution = torch.distributions.Normal(mean, std)


def runner_config(seed=45, device="cuda:0"):
    return {
        "seed": seed, "device": device,
        "num_steps_per_env": 24, "save_interval": 100,
        "obs_groups": {"policy": ["policy"], "critic": ["critic"]},
        "logger": "tensorboard",
        "policy": {
            "class_name": "SingleTeacherActorCritic",
            "init_noise_std": 0.40, "noise_std_type": "log",
            "actor_obs_normalization": False, "critic_obs_normalization": False,
            "actor_hidden_dims": [512, 256, 128], "critic_hidden_dims": [512, 256, 128],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO", "num_learning_epochs": 5, "num_mini_batches": 4,
            "learning_rate": 3e-4, "schedule": "adaptive", "gamma": 0.99, "lam": 0.95,
            "entropy_coef": 0.001, "desired_kl": 0.008, "max_grad_norm": 1.0,
            "value_loss_coef": 1.0, "use_clipped_value_loss": True, "clip_param": 0.2,
        },
    }
