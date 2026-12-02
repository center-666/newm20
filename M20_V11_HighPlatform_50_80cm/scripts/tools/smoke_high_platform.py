"""Actual Isaac/PhysX smoke test; run this on the configured GPU server."""
from __future__ import annotations

import argparse
import json

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--task", default="M20-HighPlatform-V11-v0", choices=(
    "M20-HighPlatform-V11-v0", "M20-HighPlatform-50cm-V11-v0", "M20-HighPlatform-80cm-V11-v0"))
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=16)
parser.add_argument("--ppo_update", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs < 2 or args.steps < 1:
    parser.error("num_envs must be >= 2 and steps >= 1")
application = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import m20_v11.tasks  # noqa: F401
from m20_v11.v11_continuous_runner import V11ContinuousRunner


def main():
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
    generator = cfg.scene.terrain.terrain_generator
    levels = tuple(generator.sub_terrains["high_platform"].height_levels)
    assert min(levels) >= .5 and max(levels) <= .8
    assert generator.num_rows == len(levels)
    assert cfg.v11_perception.max_step_height >= .8
    assert cfg.v11_perception.front_completion_mode == "bilateral_same_riser"
    assert cfg.observations.policy.height_scan.func.__name__ == "v11_actor_perception"
    assert cfg.terminations.front_riser_collision is None
    raw = gym.make(args.task, cfg=cfg)
    env = None
    try:
        agent = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        obs = env.get_observations()
        assert obs["policy"].shape == (args.num_envs, 63)
        assert env.num_actions == 16
        assert torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all()
        robot = env.unwrapped.scene["robot"]
        rel = robot.data.root_pos_w - env.unwrapped.scene.env_origins
        assert (rel[:, 0].abs() <= .11).all()
        assert (rel[:, 2] < .75).all(), "Reset unexpectedly placed the robot on the raised platform"
        for _ in range(args.steps):
            obs, reward, done, extras = env.step(torch.zeros(args.num_envs, 16, device=env.device))
            assert torch.isfinite(obs["policy"]).all() and torch.isfinite(obs["critic"]).all()
            assert torch.isfinite(reward).all() and done.shape == (args.num_envs,)
        if args.ppo_update:
            train_cfg = agent.to_dict()
            train_cfg["num_steps_per_env"] = 4
            train_cfg["algorithm"]["num_learning_epochs"] = 1
            train_cfg["algorithm"]["num_mini_batches"] = 1
            runner = V11ContinuousRunner(env, train_cfg, log_dir=None, device=env.device)
            before = [p.detach().clone() for p in runner.alg.actor.parameters()]
            runner.learn(1)
            assert all(torch.isfinite(p).all() for p in runner.alg.actor.parameters())
            assert any(not torch.equal(a, b) for a, b in zip(before, runner.alg.actor.parameters()))
        print(json.dumps({"status":"PASS", "task":args.task, "height_levels_m":levels,
                          "actor_dim":obs["policy"].shape[1], "critic_dim":obs["critic"].shape[1],
                          "action_dim":16, "steps":args.steps, "ppo_update":args.ppo_update,
                          "note":"Smoke test checks execution, not learned climbing capability."}))
    finally:
        if env is not None:
            env.close()
        else:
            raw.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        application.close()
