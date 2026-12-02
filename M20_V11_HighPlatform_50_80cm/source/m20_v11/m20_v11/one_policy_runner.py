"""The shared PPO bridge with the 83D history-and-heading observation contract."""
from .v11_continuous_runner import V11ContinuousRunner


class M20OnePolicyRunner(V11ContinuousRunner):
    expected_actor_obs_dim = 83

    def save(self, path, infos=None):
        info = dict(infos or {})
        env = getattr(self.env, "unwrapped", self.env)
        schedule = getattr(env, "_one_policy_schedule", None)
        if schedule is not None:
            info["one_policy_schedule"] = schedule.snapshot()
        return super().save(path, info)

    def load(self, path, load_cfg=None, strict=True, map_location=None):
        info = super().load(path, load_cfg, strict, map_location)
        if info and "one_policy_schedule" in info:
            env = getattr(self.env, "unwrapped", self.env)
            from .one_policy_curriculum import TerrainSchedule
            if not hasattr(env, "_one_policy_schedule"):
                env._one_policy_schedule = TerrainSchedule(env.num_envs, env.device, env.cfg.one_policy_columns)
            env._one_policy_schedule.restore(info["one_policy_schedule"])
        return info
