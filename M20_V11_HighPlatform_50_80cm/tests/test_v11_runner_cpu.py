"""Real V11 PPO update and checkpoint round-trip on synthetic CPU observations."""
from __future__ import annotations
import copy
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "source/m20_v11/m20_v11/v11_continuous_runner.py"
spec = importlib.util.spec_from_file_location("v11_runner", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
torch.set_num_threads(1)
torch.manual_seed(42)


class SyntheticEnv:
    num_envs = 8
    num_actions = 16
    device = "cpu"
    max_episode_length = 20
    cfg = {}
    def __init__(self):
        self.episode_length_buf = torch.zeros(8, dtype=torch.long)
    def get_observations(self):
        return TensorDict({"policy":torch.randn(8,63), "critic":torch.randn(8,568)}, batch_size=[8])
    def step(self, actions):
        assert actions.shape == (8,16) and torch.isfinite(actions).all()
        self.episode_length_buf += 1
        return self.get_observations(), -actions.square().mean(1), torch.zeros(8,dtype=torch.bool), {}


cfg={"policy":{"class_name":"V11ContinuousActorCritic", "init_noise_std":1., "noise_std_type":"log",
               "actor_obs_normalization":False, "critic_obs_normalization":False,
               "actor_hidden_dims":[32,16], "critic_hidden_dims":[32,16], "activation":"elu"},
     "algorithm":{"class_name":"PPO", "num_learning_epochs":1, "num_mini_batches":2,
                  "learning_rate":1e-3, "schedule":"fixed", "gamma":.99, "lam":.95,
                  "entropy_coef":.01, "desired_kl":.01, "max_grad_norm":1., "value_loss_coef":1.,
                  "use_clipped_value_loss":True, "clip_param":.2, "rnd_cfg":None, "symmetry_cfg":None},
     "num_steps_per_env":4, "save_interval":1, "logger":"tensorboard", "obs_groups":{"actor":["policy"],"critic":["critic"]}}
runner=module.V11ContinuousRunner(SyntheticEnv(),copy.deepcopy(cfg),device="cpu",log_dir=None)
before=[p.detach().clone() for p in runner.alg.actor.parameters()]
runner.learn(1)
assert any(not torch.equal(a,b) for a,b in zip(before,runner.alg.actor.parameters()))
assert all(torch.isfinite(p).all() for p in runner.alg.actor.parameters())
obs=runner.env.get_observations()
with torch.inference_mode(): expected=runner.get_inference_policy()(obs).clone()
with TemporaryDirectory() as directory:
    checkpoint=str(Path(directory)/"model.pt")
    runner.save(checkpoint)
    other=module.V11ContinuousRunner(SyntheticEnv(),copy.deepcopy(cfg),device="cpu",log_dir=None)
    other.load(checkpoint)
    with torch.inference_mode(): actual=other.get_inference_policy()(obs)
    torch.testing.assert_close(actual,expected,rtol=0,atol=0)
print("V11_CPU_PPO_AND_CHECKPOINT: PASS (synthetic observations, not Isaac physics)")
