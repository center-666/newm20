"""Independent V11 baseline and high-platform task registrations."""
import gymnasium as gym


gym.register(
    id='M20-OnePolicy-V11-History-v0',
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": 'm20_v11.one_policy_env_cfg:M20OnePolicyEnvCfg',
            "rsl_rl_cfg_entry_point": 'm20_v11.one_policy_ppo_cfg:M20OnePolicyPPORunnerCfg'},
)


gym.register(
    id='M20-MultiTerrain-V11-Guarded-v0',
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": 'm20_v11.multi_terrain_env_cfg:MultiTerrainV11GuardedEnvCfg',
            "rsl_rl_cfg_entry_point": 'm20_v11.multi_terrain_ppo_cfg:MultiTerrainV11GuardedPPORunnerCfg'},
)


gym.register(
    id='M20-HighPlatform-V11-v0',
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": 'm20_v11.high_platform_env_cfg:HighPlatformV11EnvCfg',
            "rsl_rl_cfg_entry_point": 'm20_v11.high_platform_ppo_cfg:HighPlatformPPORunnerCfg'},
)

gym.register(
    id='M20-HighPlatform-50cm-V11-v0',
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": 'm20_v11.high_platform_env_cfg:HighPlatform50EnvCfg',
            "rsl_rl_cfg_entry_point": 'm20_v11.high_platform_ppo_cfg:HighPlatformPPORunnerCfg'},
)

gym.register(
    id='M20-HighPlatform-80cm-V11-v0',
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": 'm20_v11.high_platform_env_cfg:HighPlatform80EnvCfg',
            "rsl_rl_cfg_entry_point": 'm20_v11.high_platform_ppo_cfg:HighPlatformPPORunnerCfg'},
)

gym.register(
    id='M20-HighPlatform-V11-Baseline-v0',
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": 'm20_v11.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.v11_continuous_env_cfg:DeeproboticsM20V11ContinuousEnvCfg',
            "rsl_rl_cfg_entry_point": 'm20_v11.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.agents.rsl_rl_ppo_cfg:DeeproboticsM20V11ContinuousPPORunnerCfg'},
)
