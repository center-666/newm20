"""Per-environment, reset-safe terrain observation history."""
import torch


class TerrainHistory:
    def __init__(self, num_envs, device, stride=5, past_frames=3):
        if stride < 1 or past_frames < 1:
            raise ValueError("History stride and number of frames must be positive")
        self.stride = stride
        self.past_frames = past_frames
        self.values = torch.zeros(num_envs, stride * past_frames + 1, 6, device=device)
        self.initialized = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self.last_step = torch.full((num_envs,), -1, dtype=torch.long, device=device)
        self.output = torch.zeros(num_envs, 6*past_frames, device=device)

    def reset(self, ids):
        self.initialized[ids] = False
        self.last_step[ids] = -1

    def update(self, value, step):
        if value.shape != (self.values.shape[0], 6):
            raise ValueError("Expected six terrain features per environment")
        dirty = self.last_step != step
        if not dirty.any():
            return self.output
        fresh = ~self.initialized & dirty
        self.values[fresh] = value[fresh, None, :]
        self.initialized[fresh] = True
        self.values[dirty] = torch.roll(self.values[dirty], shifts=-1, dims=1)
        self.values[dirty, -1] = value[dirty]
        # Newest prior sample first: 0.10, 0.20 and 0.30 seconds ago at 50 Hz.
        self.output[dirty] = torch.cat([self.values[dirty, -1 - self.stride * i]
                                 for i in range(1, self.past_frames + 1)], dim=1)
        self.last_step[dirty] = step
        return self.output


def terrain_history_observation(env):
    from .one_policy_perception import randomized_actor_perception

    feature = randomized_actor_perception(env)
    if not hasattr(env, "_one_policy_history"):
        env._one_policy_history = TerrainHistory(env.num_envs, env.device)
    return env._one_policy_history.update(feature, int(env.common_step_counter))
