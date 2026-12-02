"""Shared PPO bridge: V11-compatible 63D actor and privileged high-platform critic."""
from .v11_continuous_runner import V11ContinuousRunner
from datetime import datetime, timezone
from pathlib import Path
import json
from .one_policy_diagnostics import DiagnosticsLogger, TrainingDiagnostics
from .high_platform_core import PLATFORM_CRITIC_CHANNELS


class M20OnePolicyRunner(V11ContinuousRunner):
    expected_actor_obs_dim = 63

    def __init__(self, env, train_cfg, log_dir=None, device='cpu'):
        super().__init__(env, train_cfg, log_dir, device)
        expected = 568 + len(PLATFORM_CRITIC_CHANNELS)
        if self.alg.critic.obs_dim != expected:
            raise RuntimeError(f'OnePolicy critic requires {expected}D, got {self.alg.critic.obs_dim}')
        raw = getattr(env, 'unwrapped', env)
        self.logger = DiagnosticsLogger(self.logger, raw)
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            (Path(log_dir) / 'critic_observation_manifest.json').write_text(json.dumps({
                'actor_dim': 63, 'critic_dim': expected, 'base_critic_dim': 568,
                'platform_context_offset': 568, 'platform_context_channels': PLATFORM_CRITIC_CHANNELS,
                'non_platform_context': 'all zeros', 'actor_terrain_frame_stack': False,
                'actor_heading_features': False, 'route_heading_feedback': 'closed_loop_yaw_rate_command',
            }, indent=2), encoding='utf-8')

    def save(self, path, infos=None):
        info = dict(infos or {})
        env = getattr(self.env, "unwrapped", self.env)
        schedule = getattr(env, "_one_policy_schedule", None)
        if schedule is not None:
            info["one_policy_schedule"] = schedule.snapshot()
        diagnostics = getattr(env, '_one_policy_diagnostics', None)
        if diagnostics is not None:
            info['training_diagnostics'] = diagnostics.snapshot()
        result = super().save(path, info)
        if diagnostics is not None:
            payload = dict(iteration=self.current_learning_iteration, checkpoint=str(path),
                           utc=datetime.now(timezone.utc).isoformat(), diagnostics=diagnostics.snapshot())
            with (Path(path).parent / 'training_diagnostics.jsonl').open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(payload) + '\n')
        if schedule is not None:
            windows = {}
            for name, metrics in schedule.terrain_diagnostics.items():
                values = {key: {"episodes": len(series), "mean": sum(series) / max(1, len(series)),
                                "sum": sum(series), "max": max(series, default=0.0)}
                          for key, series in metrics.items()
                          if key.startswith(("stair_", "platform_", "reward_", "termination_"))}
                if values:
                    windows[name] = values
            payload = {"utc": datetime.now(timezone.utc).isoformat(), "checkpoint": str(path),
                       "stage": schedule.stage, "window": schedule.window,
                       "sample_period_s": env.step_dt, "windows": windows,
                       "totals_since_diagnostics_started": schedule.stair_totals}
            with (Path(path).parent / "stair_diagnostics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(payload) + "\n")
        return result

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        info = super().load(path, load_cfg, strict, map_location)
        if info and "one_policy_schedule" in info:
            env = getattr(self.env, "unwrapped", self.env)
            from .one_policy_curriculum import TerrainSchedule
            if not hasattr(env, "_one_policy_schedule"):
                env._one_policy_schedule = TerrainSchedule(env.num_envs, env.device, env.cfg.one_policy_columns)
            env._one_policy_schedule.restore(info["one_policy_schedule"])
        if info and 'training_diagnostics' in info:
            env = getattr(self.env, 'unwrapped', self.env)
            if not hasattr(env, '_one_policy_diagnostics'):
                env._one_policy_diagnostics = TrainingDiagnostics()
            env._one_policy_diagnostics.restore(info['training_diagnostics'])
        return info
