"""GPU execution checks for the shared policy; no climbing-capability claim."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=20)
parser.add_argument("--steps", type=int, default=32)
parser.add_argument("--output", type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs != 20 or args.steps < 1:
    parser.error("This coverage check requires exactly 20 environments and positive steps")
args.output.mkdir(parents=True, exist_ok=False)
application = AppLauncher(args).app

import gymnasium as gym
import torch
from isaaclab_tasks.utils import load_cfg_from_registry, parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import m20_v11
import m20_v11.tasks  # noqa: F401
from m20_v11.one_policy_curriculum import TerrainSchedule
from m20_v11.one_policy_runner import M20OnePolicyRunner

TASK = "M20-OnePolicy-V11-History-v0"


def check_observations(obs):
    assert obs["policy"].shape == (20, 63), obs["policy"].shape
    assert obs['critic'].shape == (20, 611), obs['critic'].shape
    for key in ("policy", "critic"):
        assert torch.isfinite(obs[key]).all(), f"Nonfinite {key} observations"


def main():
    project = Path(__file__).resolve().parents[2]
    assert Path(m20_v11.__file__).resolve().is_relative_to(project), m20_v11.__file__
    cfg = parse_env_cfg(TASK, device=args.device, num_envs=20)
    cfg.seed = 42
    # Test-only coverage override. Production training retains its gated
    # curriculum and never starts at stage 7 because of this smoke check.
    cfg.curriculum.terrain_levels = None
    raw = gym.make(TASK, cfg=cfg)
    env = None
    try:
        agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
        env = RslRlVecEnvWrapper(raw, clip_actions=agent.clip_actions)
        assert env.num_actions == 16
        base = env.unwrapped
        assert str(base.device).startswith("cuda"), base.device
        terrain = base.scene.terrain
        base._one_policy_schedule = TerrainSchedule(20, base.device, cfg.one_policy_columns)
        base._one_policy_schedule.stage = 7
        coverage = []
        contact_samples = 0
        contact_peak = 0.0
        from pxr import UsdPhysics
        ground = base.sim.stage.GetPrimAtPath('/World/ground/terrain')
        assert UsdPhysics.RigidBodyAPI(ground).GetKinematicEnabledAttr().Get()
        for row in range(8):
            terrain.terrain_types[:] = torch.arange(20, device=base.device)
            terrain.terrain_levels[:] = row
            terrain.env_origins[:] = terrain.terrain_origins[
                terrain.terrain_levels, terrain.terrain_types]
            env.reset()
            obs = env.get_observations()
            check_observations(obs)
            platform_ids = torch.tensor(cfg.high_platform.terrain_type_ids, device=base.device)
            relative = base.scene["robot"].data.root_pos_w - base.scene.env_origins
            assert (relative[platform_ids, 2] < .75).all(), "Platform reset must be on lower ground"
            for _ in range(args.steps):
                obs, reward, done, _ = env.step(torch.zeros(20, 16, device=env.device))
                check_observations(obs)
                assert torch.isfinite(reward).all()
                assert done.shape == (20,)
                assert torch.isfinite(base.scene["robot"].data.root_pos_w).all()
                for side in ('fl', 'fr'):
                    sensor = base.scene.sensors[f'stair_{side}_contact']
                    _ = sensor.data
                    view = sensor.contact_physx_view
                    assert view.sensor_count == 20 and view.filter_count == 1
                    force, _, normals, _, counts, starts = view.get_contact_data(dt=cfg.sim.dt)
                    assert torch.isfinite(force).all() and torch.isfinite(normals).all()
                    contact_samples += int(counts.sum().item())
                    contact_peak = max(contact_peak, float(force.max().item()))
            coverage.append({"row": row, "columns": list(range(20)), "steps": args.steps})
        train_cfg = agent.to_dict()
        assert agent.policy.actor_hidden_dims == [512,256,128]
        assert agent.policy.critic_hidden_dims == [512,256,128]
        assert contact_samples > 0 and contact_peak > 0
        train_cfg["num_steps_per_env"] = 4
        train_cfg["algorithm"]["num_learning_epochs"] = 1
        train_cfg["algorithm"]["num_mini_batches"] = 1
        runner = M20OnePolicyRunner(env, train_cfg, log_dir=None, device=env.device)
        before = [p.detach().clone() for p in runner.alg.actor.parameters()]
        runner.learn(1)
        assert all(torch.isfinite(p).all() for p in runner.alg.actor.parameters())
        assert any(not torch.equal(a, b) for a, b in zip(before, runner.alg.actor.parameters()))
        obs = env.get_observations()
        check_observations(obs)
        with torch.inference_mode():
            expected = runner.get_inference_policy()(obs).clone()
        checkpoint = args.output / "smoke_model.pt"
        runner.save(str(checkpoint))
        runner.load(str(checkpoint))
        with torch.inference_mode():
            actual = runner.get_inference_policy()(obs)
        torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
        result = {"status": "PASS", "task": TASK, "coverage": coverage,
                  "actor_dim": 63, "critic_dim": obs["critic"].shape[1], "actions": 16,
                  "ppo_updates": 1, "checkpoint_reload": True,
                  "raw_contact_patch_samples": contact_samples, "raw_contact_peak_n": contact_peak,
                  "hidden_dims": [512,256,128],
                  "module_file": m20_v11.__file__,
                  "limitation": "Checks execution only; random actions do not prove terrain skills."}
        (args.output / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result), flush=True)
    finally:
        (env if env is not None else raw).close()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        import traceback
        traceback.print_exc()
        import sys
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        application.close()
