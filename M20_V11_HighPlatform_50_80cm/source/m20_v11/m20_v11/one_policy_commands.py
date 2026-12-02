"""Auditable phase-dependent command profiles, independent of Isaac imports."""
import torch


def sample_profiles(stage, mode, u):
    """u[N,4] uniform samples; modes 0 free, 1 slope, 2 stair approach,
    3 stair climb, 4 platform approach, 5 platform climb, 6 recovery.
    Approaches allow bounded commanded corrections only in later stages.
    """
    n = len(mode)
    out = torch.zeros(n, 3, device=u.device)
    full = torch.stack((-1 + 2*u[:, 1], -.5 + u[:, 2], -1 + 2*u[:, 3]), 1)
    # 10% stand; 15% lateral; 15% turn; 20% pure vx; 40% mixed.
    full[u[:, 0] < .10] = 0
    lateral = (u[:, 0] >= .10) & (u[:, 0] < .25)
    turn = (u[:, 0] >= .25) & (u[:, 0] < .40)
    forward = (u[:, 0] >= .40) & (u[:, 0] < .60)
    full[lateral, 0] = full[lateral, 2] = 0
    full[turn, :2] = 0
    full[forward, 1:] = 0
    out[:] = full
    slope = mode == 1
    out[slope] *= torch.tensor([.6, .5, .5], device=u.device)
    approach = (mode == 2) | (mode == 4)
    out[approach, 0] = .15 + .20*u[approach, 1]
    out[approach, 1:] = 0
    if stage >= 3:
        # Later approach corrections: 60% forward, 20% lateral, 20% turn.
        side = approach & (u[:, 0] >= .6) & (u[:, 0] < .8)
        yaw = approach & (u[:, 0] >= .8)
        out[side, 0] = 0.0
        out[side, 1] = -.12 + .24*u[side, 2]
        out[yaw, 0] = 0.0
        out[yaw, 2] = -.3 + .6*u[yaw, 3]
    stair = mode == 3
    high_speed = .35 if stage <= 3 else .60
    out[stair, 0] = .15 + (high_speed - .15)*u[stair, 1]
    out[stair, 1:] = 0
    platform = mode == 5
    out[platform, 0] = .15 + .20*u[platform, 1]
    out[platform, 1:] = 0
    return out


def slew_command(previous, target, dt):
    """Every reward/actor sees the same acceleration-limited command."""
    limits = torch.tensor([.8, .6, 1.5], device=target.device) * dt
    return previous + (target - previous).clamp(-limits, limits)


def phase_modes(types, groups, entry_distance, stair_entered, platform_entered, recovered):
    mode = torch.zeros_like(types)
    def inside(key):
        ids = torch.as_tensor(groups[key], device=types.device, dtype=types.dtype)
        return (types[:, None] == ids[None, :]).any(1)
    stairs, platform = inside("stairs"), inside("platform")
    mode[inside("slope")] = 1
    stair_entered = stair_entered | (stairs & (entry_distance <= .65))
    platform_entered = platform_entered | (platform & (entry_distance <= .95))
    mode[stairs] = torch.where(stair_entered[stairs], 3, 2)
    mode[platform] = torch.where(platform_entered[platform], 5, 4)
    mode[recovered & ~platform] = 6
    return mode, stair_entered, platform_entered
