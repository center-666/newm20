#!/usr/bin/env python3
"""Train/evaluate one height-map teacher with Isaac Lab 2.3.2 + RSL-RL 3.0.1."""
from __future__ import annotations

import argparse
import copy
from datetime import datetime
import importlib.metadata as metadata
import json
from pathlib import Path
import sys

from bootstrap import DEFAULT_SOURCE, load_old_environment
from spec import manifest, TERRAIN_MIX,ACTOR_OBSERVATION_DIM,CRITIC_OBSERVATION_DIM


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--describe", action="store_true", help="Print contract without Isaac/PyTorch.")
    parser.add_argument("--source_root", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--assets_dir", type=Path, help="Full deep_robotics_model root, containing M20/.")
    parser.add_argument("--usd_path", type=Path, help="Override M20.usd explicitly.")
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=45)
    parser.add_argument("--max_iterations", type=int, default=30000)
    parser.add_argument("--run_name", default="single_heightmap_teacher")
    parser.add_argument("--log_root", type=Path, default=Path(__file__).resolve().parent / "logs")
    parser.add_argument("--resume", type=Path, help="Resume this task's own checkpoint + optimizer.")
    parser.add_argument("--smoke_steps", type=int, default=0, help="Run rollout only; zero disables smoke mode.")
    parser.add_argument("--eval_checkpoint", type=Path)
    parser.add_argument("--eval_family", choices=tuple(TERRAIN_MIX))
    parser.add_argument("--eval_level", type=int, default=0)
    parser.add_argument("--eval_episodes", type=int, default=128)
    parser.add_argument("--eval_max_steps", type=int, default=20000)
    if "--describe" in sys.argv:
        return parser.parse_args(), None
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    return parser.parse_args(), AppLauncher


def check_runtime():
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError(f"Use Python 3.11, got {sys.version.split()[0]}")
    installed = metadata.version("rsl-rl-lib")
    if installed != "3.0.1":
        raise RuntimeError(f"This standalone entry pins rsl-rl-lib==3.0.1; got {installed}.")


def main():
    args, AppLauncher = parse_args()
    if args.describe:
        print(json.dumps(manifest(), ensure_ascii=False, indent=2))
        return
    if args.num_envs <= 0 or args.max_iterations <= 0 or args.smoke_steps < 0:
        raise ValueError("num_envs/max_iterations must be positive; smoke_steps must be nonnegative.")
    if args.resume and args.eval_checkpoint:
        raise ValueError("Choose resume or evaluation.")
    if args.eval_checkpoint and not args.eval_family:
        raise ValueError("Evaluation requires --eval_family and --eval_level for a fixed bin.")
    for checkpoint in (args.resume, args.eval_checkpoint):
        if checkpoint and not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
    check_runtime()
    app = AppLauncher(args).app
    env = None
    try:
        import torch
        import gymnasium as gym
        from isaaclab.envs import ManagerBasedRLEnv
        from isaaclab.utils.io import dump_yaml
        from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
        from pxr import UsdUtils, Sdf
        from rsl_rl.runners import OnPolicyRunner
        import rsl_rl.runners.on_policy_runner as runner_module

        load_old_environment(args.source_root, args.assets_dir)
        from env_cfg import SinglePolicyTeacherEnvCfg, configure_evaluation
        from outcomes import report, _state
        from riser_guard import riser_report
        from rough_guard import rough_report
        from family_diagnostics import family_report
        from tracking_diagnostics import tracking_report
        from policy import SingleTeacherActorCritic, runner_config
        from kinematics import model_geometry

        cfg = SinglePolicyTeacherEnvCfg()
        cfg.seed = args.seed
        cfg.scene.terrain.terrain_generator.seed = args.seed
        cfg.scene.terrain.terrain_generator.sub_terrains["gravel_rough"].gravel_seed = args.seed
        cfg.scene.num_envs = args.num_envs
        cfg.sim.device = args.device or "cuda:0"
        if args.usd_path:
            cfg.scene.robot.spawn.usd_path = str(args.usd_path.expanduser().resolve())
        usd = Path(cfg.scene.robot.spawn.usd_path)
        if not usd.is_file():
            raise FileNotFoundError(f"M20 USD missing: {usd}. Set --assets_dir to a complete model checkout.")
        _, _, unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(usd)))
        if unresolved:
            raise FileNotFoundError(f"M20 USD has unresolved dependencies: {unresolved}")
        if args.eval_checkpoint:
            configure_evaluation(cfg, args.eval_family, args.eval_level)
            cfg.commands.base_velocity.rel_stair_standing_envs = 0.0
        device = cfg.sim.device
        torch.manual_seed(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        log_dir = args.log_root / f"{datetime.now():%Y-%m-%d_%H-%M-%S_%f}_{args.run_name}"
        log_dir.mkdir(parents=True, exist_ok=False)
        contract = manifest()
        contract["kinematic_reference"] = model_geometry()
        contract.update(source_root=str(args.source_root.resolve()), actual_usd=str(usd),
                        num_envs=args.num_envs, seed=args.seed, mode="eval" if args.eval_checkpoint else "train")
        (log_dir / "contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
        # Resolve the fixed class name for RSL-RL 3's eval-based constructor.
        # This is local to this standalone process, with no shared checkout edits.
        runner_module.SingleTeacherActorCritic = SingleTeacherActorCritic
        train_cfg = runner_config(args.seed, device)
        dump_yaml(str(log_dir / "env.yaml"), cfg)
        (log_dir / "agent.json").write_text(json.dumps(train_cfg, indent=2), encoding="utf-8")
        env = RslRlVecEnvWrapper(ManagerBasedRLEnv(cfg=cfg), clip_actions=5.0)
        base = env.unwrapped
        if args.eval_checkpoint:
            terrain = base.scene.terrain
            terrain.terrain_levels[:] = args.eval_level
            terrain.env_origins[:] = terrain.terrain_origins[args.eval_level, terrain.terrain_types]
            env.reset()
        obs = env.get_observations()
        manager = base.observation_manager
        names = manager.active_terms["policy"]
        if "height_scan" not in names or any("lidar" in name for name in names):
            raise RuntimeError(f"Wrong teacher observation terms: {names}")
        if env.num_actions != 16 or not all(torch.isfinite(v).all() for v in obs.values()):
            raise RuntimeError("Teacher requires 16 actions and finite ground-truth observations.")
        if (obs["policy"].shape[-1],obs["critic"].shape[-1]) != (ACTOR_OBSERVATION_DIM,CRITIC_OBSERVATION_DIM):
            raise RuntimeError(f"Expected teacher Actor/Critic dimensions {ACTOR_OBSERVATION_DIM}/{CRITIC_OBSERVATION_DIM}, "
                               f"got {obs['policy'].shape[-1]}/{obs['critic'].shape[-1]}.")
        print(f"[TEACHER] one shared MLP | policy={obs['policy'].shape[-1]} "
              f"critic={obs['critic'].shape[-1]} actions=16 | perfect height scan | {log_dir}", flush=True)
        runtime = {**contract, "policy_dim": int(obs["policy"].shape[-1]),
                   "critic_dim": int(obs["critic"].shape[-1]), "policy_terms": names}
        (log_dir / "contract.json").write_text(json.dumps(runtime, indent=2), encoding="utf-8")

        class ReportingRunner(OnPolicyRunner):
            def log(self, locs, *positional, **keyword):
                super().log(locs, *positional, **keyword)
                iteration = int(locs["it"])
                if iteration % 10 == 0:
                    self.write_outcomes(iteration)

            def write_outcomes(self, iteration):
                metrics = report(base)
                risers,rough,families = riser_report(base),rough_report(base),family_report(base)
                tracking = tracking_report(base)
                payload = {"iteration": iteration, "completed_only": True, "metrics": metrics,
                           "per_riser":risers,"rough_behavior":rough,"reward_by_terrain":families,"tracking":tracking}
                with (log_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(payload) + "\n")
                if self.writer:
                    for group, row in metrics.items():
                        for key, value in row.items():
                            if value is not None:
                                self.writer.add_scalar(f"Teacher/{group}/{key}", value, iteration)
                    for prefix,data in (("Riser",risers),("Rough",rough),("Terrain",families),("Tracking",tracking)):
                        for group,row in data.items():
                            for key,value in row.items():
                                if value is not None:
                                    self.writer.add_scalar(f"{prefix}/{group}/{key}",value,iteration)
                (log_dir / "metrics_latest.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        runner = ReportingRunner(env, copy.deepcopy(train_cfg), log_dir=str(log_dir), device=device)
        if args.resume:
            runner.load(str(args.resume.resolve()), load_optimizer=True)
        if args.eval_checkpoint:
            runner.load(str(args.eval_checkpoint.resolve()), load_optimizer=False)
        if args.smoke_steps or args.eval_checkpoint:
            steps = args.smoke_steps or args.eval_max_steps
            actor = runner.get_inference_policy(device=device)
            with torch.inference_mode():
                for index in range(steps):
                    actions = actor(obs)
                    if not torch.isfinite(actions).all():
                        raise RuntimeError("Non-finite teacher action.")
                    obs, reward, done, extras = env.step(actions)
                    if not torch.isfinite(reward).all() or not all(torch.isfinite(v).all() for v in obs.values()):
                        raise RuntimeError("Non-finite observation/reward during rollout.")
                    if args.eval_checkpoint and _state(base)["completed_episodes"] >= args.eval_episodes:
                        break
            runner.write_outcomes(index + 1)
            if args.eval_checkpoint and _state(base)["completed_episodes"] < args.eval_episodes:
                raise RuntimeError("Evaluation step limit reached before enough completed stair episodes; see counts.")
            print(f"[TEACHER] rollout passed ({index+1} steps). Metrics: {log_dir / 'metrics_latest.json'}")
        else:
            runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=False)
            runner.write_outcomes(runner.current_learning_iteration)
    finally:
        if env is not None:
            env.close()
        app.close()


if __name__ == "__main__":
    main()
