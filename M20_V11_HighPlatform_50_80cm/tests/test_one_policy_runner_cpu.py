"""Synthetic 83D PPO update and checkpoint round trip; no Isaac physics."""
from __future__ import annotations
import copy
import importlib.util
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import types

import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "source/m20_v11/m20_v11"
package = types.ModuleType("m20_v11")
package.__path__ = [str(PACKAGE)]
sys.modules["m20_v11"] = package


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


load("m20_v11.v11_continuous_runner", PACKAGE / "v11_continuous_runner.py")
schedule_module = load("m20_v11.one_policy_curriculum", PACKAGE / "one_policy_curriculum.py")
runner_module = load("m20_v11.one_policy_runner", PACKAGE / "one_policy_runner.py")
torch.set_num_threads(1)
torch.manual_seed(42)


class SyntheticEnv:
    num_envs, num_actions, device, max_episode_length = 8, 16, "cpu", 20
    def __init__(self):
        from types import SimpleNamespace
        self.cfg = SimpleNamespace(one_policy_columns={key: (i,) for i, key in enumerate(schedule_module.GROUPS)})
        self.episode_length_buf = torch.zeros(8, dtype=torch.long)
    def get_observations(self):
        return TensorDict({"policy": torch.randn(8, 83), "critic": torch.randn(8, 568)}, batch_size=[8])
    def step(self, actions):
        assert actions.shape == (8, 16) and torch.isfinite(actions).all()
        self.episode_length_buf += 1
        return self.get_observations(), -actions.square().mean(1), torch.zeros(8, dtype=torch.bool), {}


cfg = {"policy": {"class_name": "V11ContinuousActorCritic", "init_noise_std": 1., "noise_std_type": "log",
                  "actor_obs_normalization": False, "critic_obs_normalization": False,
                  "actor_hidden_dims": [1024, 512, 256, 128], "critic_hidden_dims": [1024, 512, 256, 128],
                  "activation": "elu"},
       "algorithm": {"class_name": "PPO", "num_learning_epochs": 1, "num_mini_batches": 2,
                     "learning_rate": 1e-3, "schedule": "fixed", "gamma": .99, "lam": .95,
                     "entropy_coef": .01, "desired_kl": .01, "max_grad_norm": 1., "value_loss_coef": 1.,
                     "use_clipped_value_loss": True, "clip_param": .2, "rnd_cfg": None, "symmetry_cfg": None},
       "num_steps_per_env": 4, "save_interval": 1, "logger": "tensorboard",
       "obs_groups": {"actor": ["policy"], "critic": ["critic"]}}
runner = runner_module.M20OnePolicyRunner(SyntheticEnv(), copy.deepcopy(cfg), device="cpu", log_dir=None)
runner.env._one_policy_schedule = schedule_module.TerrainSchedule(8, "cpu", runner.env.cfg.one_policy_columns)
runner.env._one_policy_schedule.stage = 3
runner.env._one_policy_schedule.levels[0, 3] = 4
before = [p.detach().clone() for p in runner.alg.actor.parameters()]
runner.learn(1)
assert any(not torch.equal(a, b) for a, b in zip(before, runner.alg.actor.parameters()))
assert all(torch.isfinite(p).all() for p in runner.alg.actor.parameters())
obs = runner.env.get_observations()
with torch.inference_mode():
    expected = runner.get_inference_policy()(obs).clone()
with TemporaryDirectory() as directory:
    checkpoint = str(Path(directory) / "model.pt")
    runner.save(checkpoint)
    other = runner_module.M20OnePolicyRunner(SyntheticEnv(), copy.deepcopy(cfg), device="cpu", log_dir=None)
    other.load(checkpoint)
    assert other.env._one_policy_schedule.stage == 3
    assert other.env._one_policy_schedule.levels[0, 3].item() == 4
    with torch.inference_mode():
        actual = other.get_inference_policy()(obs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
print("ONE_POLICY_CPU_PPO_AND_CHECKPOINT: PASS (synthetic observations, not Isaac physics)")
