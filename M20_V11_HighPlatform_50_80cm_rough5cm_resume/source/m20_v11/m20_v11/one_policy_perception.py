"""Actor-only noisy elevation -> original V11 signed 6D edge projection.

No simulator terrain IDs, rewards or contacts are consumed. Clean ray hits and
the original V11 reward/critic geometry are never overwritten.
"""
from dataclasses import dataclass
import math
import torch


@dataclass
class Elevation6DCfg:
    randomization: bool = True
    normalize_map: bool = True
    # Original V11 point extraction does not aggregate split gradients after
    # interpolation. Keep the generic-map shift opt-in rather than silently
    # inserting the old per-wheel profile preprocessor into the 6D route.
    xy_grid_shift: float = 0.0
    update_period_steps: int = 1
    map_latency_steps: int = 0
    point_noise_std: float = 0.010
    height_bias_max: float = 0.0
    xy_bias_max: float = 0.0
    yaw_bias_max: float = 0.0
    dropout_probability: float = 0.03
    patch_probability: float = 0.0
    patch_size: int = 3
    outlier_probability: float = 0.0
    outlier_max: float = 0.030
    height_quantization: float = 0.0
    feature_noise_enabled: bool = True
    feature_height_noise_std: float = 0.010
    feature_distance_noise_std: float = 0.020
    corridor_half_width: float = 0.20
    min_height: float = 0.05
    max_height: float = 0.85
    height_valid_tolerance: float = 0.002
    passed_distance: float = -0.30
    min_distance: float = 0.02
    max_distance: float = 1.50
    # Classify using observed geometry, never privileged terrain identifiers.
    # A high ledge is a single obstacle, so only slot 1 is exposed.
    high_ledge_threshold: float = 0.26
    min_separation: float = 0.15
    confirmation_frames: int = 2
    hysteresis_frames: int = 2
    frame_hold_probability: float = 0.02
    latency_steps: int = 2
    require_forward_command: bool = True
    forward_command_threshold: float = 0.05


def validate_cfg(cfg):
    for key in ('dropout_probability', 'patch_probability', 'outlier_probability', 'frame_hold_probability'):
        if not 0 <= getattr(cfg, key) <= 1:
            raise ValueError(f'{key} must be in [0,1]')
    for key in ('point_noise_std', 'height_bias_max', 'xy_bias_max', 'yaw_bias_max',
                'outlier_max', 'height_quantization', 'height_valid_tolerance',
                'feature_height_noise_std', 'feature_distance_noise_std', 'xy_grid_shift'):
        if getattr(cfg, key) < 0 or not math.isfinite(getattr(cfg, key)):
            raise ValueError(f'{key} must be finite and nonnegative')
    if not (0 < cfg.min_height <= cfg.max_height and 0 <= cfg.min_distance < cfg.max_distance):
        raise ValueError('Invalid geometric bounds')
    if not 1 <= cfg.patch_size <= 15:
        raise ValueError('Invalid patch size')
    if (cfg.confirmation_frames < 1 or cfg.latency_steps < 0 or cfg.hysteresis_frames < 0
            or cfg.map_latency_steps < 0 or cfg.update_period_steps < 1):
        raise ValueError('Invalid timing')


def normalize_elevation(z, valid):
    """Original local-minimum height normalization, with explicit validity."""
    minimum = torch.where(valid, z, torch.inf).flatten(1).amin(1)[:, None, None]
    minimum = torch.where(torch.isfinite(minimum), minimum, 0.0)
    return torch.where(valid, z-minimum, torch.nan)


def shift_elevation(z, valid, shift_x, shift_y):
    """Original affine_grid/grid_sample translation convention (2.0 x 1.4m).

    For missing rays, interpolate valid-weighted heights and retain invalid
    areas, instead of turning missing samples into fictitious zero-height steps.
    All-valid inputs match the original bilinear, border-padded calculation.
    """
    import torch.nn.functional as F
    n = len(z)
    theta = torch.zeros(n, 2, 3, device=z.device, dtype=z.dtype)
    theta[:, 0, 0] = theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = -2.0*shift_y/1.4
    theta[:, 1, 2] = -2.0*shift_x/2.0
    grid = F.affine_grid(theta, (n, 1, 21, 15), align_corners=True)
    numerator = F.grid_sample(torch.where(valid, z, 0.0)[:, None], grid,
                              mode='bilinear', padding_mode='border', align_corners=True)[:, 0]
    denominator = F.grid_sample(valid.to(z.dtype)[:, None], grid,
                                mode='bilinear', padding_mode='border', align_corners=True)[:, 0]
    mask = denominator >= .5
    return torch.where(mask, numerator/denominator.clamp_min(1e-6), torch.nan), mask


def noise_strength(stage):
    return (0.25, 0.25, 0.50, 0.50, 0.75, 0.75, 1.0, 1.0)[min(7, max(0, int(stage)))]


def corrupt_points(points, cfg, calibration, strength=1.0):
    """Clone before randomizing; invalid height stays NaN, never zero-filled."""
    if points.ndim != 4 or points.shape[1:] != (21, 15, 3):
        raise ValueError('Expected elevation points [N,21,15,3]')
    out = points.clone()
    valid = torch.isfinite(points).all(-1)
    z = normalize_elevation(points[..., 2], valid) if cfg.normalize_map else points[..., 2].clone()
    if not cfg.randomization:
        out[..., 2] = z
        return out
    yaw = calibration[:, 3, None, None] * strength
    c, s = yaw.cos(), yaw.sin()
    out[..., 0] = c*points[..., 0] - s*points[..., 1] + calibration[:, 0, None, None]*strength
    out[..., 1] = s*points[..., 0] + c*points[..., 1] + calibration[:, 1, None, None]*strength
    if cfg.xy_grid_shift > 0:
        shift_x = (2*torch.rand(len(points), device=points.device)-1)*cfg.xy_grid_shift*strength
        shift_y = (2*torch.rand(len(points), device=points.device)-1)*cfg.xy_grid_shift*strength
        z, valid = shift_elevation(z, valid, shift_x, shift_y)
    z = z + calibration[:, 2, None, None]*strength
    z = z + torch.randn_like(z) * (cfg.point_noise_std*strength)
    outliers = torch.rand_like(z) < cfg.outlier_probability*strength
    z = z + outliers * (2*torch.rand_like(z)-1) * (cfg.outlier_max*strength)
    quantum = cfg.height_quantization*strength
    if quantum > 0:
        z = (z / quantum).round() * quantum
    if cfg.normalize_map:
        z = z.clamp_min(0.0)
    valid &= torch.rand_like(z) >= cfg.dropout_probability*strength
    n = len(points)
    patch = torch.rand(n, device=points.device) < cfg.patch_probability*strength
    row = torch.randint(0, 22-cfg.patch_size, (n, 1, 1), device=points.device)
    col = torch.randint(0, 16-cfg.patch_size, (n, 1, 1), device=points.device)
    rr = torch.arange(21, device=points.device)[None, :, None]
    cc = torch.arange(15, device=points.device)[None, None, :]
    blocked = (rr >= row) & (rr < row+cfg.patch_size) & (cc >= col) & (cc < col+cfg.patch_size)
    valid &= ~(patch[:, None, None] & blocked)
    out[..., 2] = torch.where(valid, z, torch.full_like(z, float('nan')))
    return out


def extract_features(points, cfg, command_x, extractor=None):
    """Use the actual original extractor and V11 slot-promotion equations.

    The optional callable exists for CPU tests which load those same source
    functions without importing Isaac. No median replacement or terrain oracle.
    """
    if points.ndim != 4 or points.shape[1:] != (21, 15, 3):
        raise ValueError('Expected elevation points [N,21,15,3]')
    if extractor is None:
        from .tasks.manager_based.locomotion.velocity.mdp.perceptive_spatial import extract_three_risers_points
        extractor = extract_three_risers_points
    pool = extractor(points, corridor_half_width=cfg.corridor_half_width,
                     h_min=cfg.min_height-cfg.height_valid_tolerance,
                     d_end=cfg.passed_distance, min_separation=cfg.min_separation, signed_edges=True)
    valid = pool['valid'][:, :2] & (pool['riser_height'][:, :2].abs() <= cfg.max_height+cfg.height_valid_tolerance)
    height, distance = pool['riser_height'][:, :2], pool['riser_distance'][:, :2]
    promote = ~valid[:, 0] | (distance[:, 0] < cfg.min_distance)
    primary_valid = torch.where(promote, valid[:, 1], valid[:, 0])
    h = torch.where(promote, height[:, 1], height[:, 0])
    d = torch.where(promote, distance[:, 1], distance[:, 0])
    b1 = primary_valid & (d >= cfg.min_distance) & (d <= cfg.max_distance)
    # Retain a single high face slightly behind the base during rear-leg
    # follow-through. Unlike stairs, do not promote a fictitious next riser.
    high_candidates = valid & (height >= cfg.high_ledge_threshold)
    high_candidates &= (distance >= cfg.passed_distance) & (distance <= cfg.max_distance)
    high_ledge = high_candidates.any(dim=1)
    high_index = high_candidates.long().argmax(dim=1, keepdim=True)
    h = torch.where(high_ledge, height.gather(1, high_index).squeeze(1), h)
    d = torch.where(high_ledge, distance.gather(1, high_index).squeeze(1), d)
    b1 |= high_ledge
    if cfg.require_forward_command:
        b1 &= (command_x > cfg.forward_command_threshold) | high_ledge
    b2 = ~promote & valid[:, 1] & b1 & ~high_ledge
    zero = torch.zeros(len(points), device=points.device, dtype=points.dtype)
    return torch.stack((b1.to(points.dtype), torch.where(b1,h,zero), torch.where(b1,d,zero),
                        b2.to(points.dtype), torch.where(b2,height[:,1],zero), torch.where(b2,distance[:,1],zero)), 1)


def small_feature_noise(features, cfg, strength=1.0):
    """Original signed additive H/D Gaussian form, without a custom sigma cap.

    Unlike the original advanced-index in-place clamps, assigning the results
    actually writes the limits back. The original source remains untouched.
    """
    value = features.clone().reshape(-1, 2, 3)
    if cfg.randomization and cfg.feature_noise_enabled:
        h_noise = torch.randn_like(value[..., 1])*cfg.feature_height_noise_std*strength
        d_noise = torch.randn_like(value[..., 2])*cfg.feature_distance_noise_std*strength
        value[..., 1] = (value[..., 1] + h_noise).clamp(-cfg.max_height, cfg.max_height)
        lower = torch.where(value[..., 1] >= cfg.high_ledge_threshold,
                            cfg.passed_distance, 0.0)
        value[..., 2] = torch.maximum(value[..., 2] + d_noise, lower)
    value[..., 1:] *= value[..., 0:1]
    return value.flatten(1)


class Elevation6D:
    def __init__(self, num_envs, device, cfg, extractor=None):
        validate_cfg(cfg)
        self.cfg = cfg
        self.extractor = extractor
        self.last_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)
        self.fresh = torch.ones(num_envs, device=device, dtype=torch.bool)
        self.calibration = torch.zeros(num_envs, 4, device=device)
        self.features = torch.zeros(num_envs, 6, device=device)
        self.raw_features = torch.zeros_like(self.features)
        self.tracked = torch.zeros(num_envs, 2, 3, device=device)
        self.count = torch.zeros(num_envs, 2, device=device, dtype=torch.long)
        self.invalid_count = torch.zeros_like(self.count)
        self.sampled_map = torch.full((num_envs, 21, 15, 3), torch.nan, device=device)
        self.ring = torch.full((num_envs, cfg.map_latency_steps+1, 21, 15, 3), torch.nan, device=device)
        self.feature_ring = torch.zeros(num_envs, cfg.latency_steps+1, 6, device=device)
        self.index = torch.zeros(num_envs, device=device, dtype=torch.long)

    def reset(self, ids):
        self.fresh[ids] = True
        self.last_step[ids] = -1
        self.features[ids] = 0
        self.raw_features[ids] = 0
        self.tracked[ids] = 0
        self.count[ids] = 0
        self.invalid_count[ids] = 0
        self.ring[ids] = torch.nan
        self.sampled_map[ids] = torch.nan
        self.feature_ring[ids] = 0
        self.index[ids] = 0

    def update(self, points, root_xy, yaw, command_x, step, stage=0):
        # Legacy sample/hold uses local-map samples, not reprojected world maps.
        del root_xy, yaw
        dirty = self.last_step != step
        if not dirty.any():
            return self.features
        cfg = self.cfg
        ids = dirty.nonzero(as_tuple=False).flatten()
        new = ids[self.fresh[ids]]
        if len(new):
            scales = points.new_tensor([cfg.xy_bias_max, cfg.xy_bias_max, cfg.height_bias_max, cfg.yaw_bias_max])
            self.calibration[new] = (2*torch.rand(len(new), 4, device=points.device)-1)*scales
            self.fresh[new] = False
        sample_ids = ids[(self.index[ids] % cfg.update_period_steps) == 0]
        if sample_ids.numel():
            self.sampled_map[sample_ids] = corrupt_points(points[sample_ids], cfg, self.calibration[sample_ids], noise_strength(stage))
        write = self.index[ids] % self.ring.shape[1]
        self.ring[ids, write] = self.sampled_map[ids]
        read = (write-cfg.map_latency_steps) % self.ring.shape[1]
        delayed = self.ring[ids, read]
        feature = extract_features(delayed, cfg, command_x[ids], self.extractor)
        self.raw_features[ids] = feature
        data = feature.reshape(-1, 2, 3)
        valid = data[..., 0].bool()
        self.count[ids] = torch.where(valid, self.count[ids]+1, 0).clamp(max=cfg.confirmation_frames)
        self.invalid_count[ids] = torch.where(valid, 0, self.invalid_count[ids]+1).clamp(max=cfg.hysteresis_frames+1)
        confirmed = valid & (self.count[ids] >= cfg.confirmation_frames)
        held = (self.tracked[ids, :, 0] > .5) & (self.invalid_count[ids] <= cfg.hysteresis_frames)
        bits = confirmed | held
        track = self.tracked[ids].clone()
        track[..., 1:] = torch.where(valid[..., None], data[..., 1:], track[..., 1:])
        track[..., 0] = bits.to(points.dtype)
        track[..., 1:] *= bits[..., None]
        self.tracked[ids] = track
        raw = track.flatten(1)
        if cfg.randomization:
            hold = torch.rand(len(ids), device=points.device) < cfg.frame_hold_probability
            raw = torch.where(hold[:, None], self.features[ids], raw)
        noisy = small_feature_noise(raw, cfg, noise_strength(stage))
        feature_write = self.index[ids] % self.feature_ring.shape[1]
        self.feature_ring[ids, feature_write] = noisy
        feature_read = (feature_write-cfg.latency_steps) % self.feature_ring.shape[1]
        actor = self.feature_ring[ids, feature_read].reshape(-1,2,3).clone()
        actor[...,1:] *= actor[...,0:1]
        # A high ledge is a single observed edge. Clear stale slot-2 values
        # retained by hysteresis after a terrain transition.
        high = (actor[:, 0, 0] > .5) & (actor[:, 0, 1] >= cfg.high_ledge_threshold)
        actor[high, 1, :] = 0
        self.features[ids] = actor.flatten(1)
        self.index[ids] += 1
        self.last_step[ids] = step
        return self.features


def randomized_actor_perception(env):
    from isaaclab.managers import SceneEntityCfg
    from .tasks.manager_based.locomotion.velocity.mdp.perceptive_spatial import _elevation_points_yaw
    if not hasattr(env, '_one_policy_elevation'):
        env._one_policy_elevation = Elevation6D(env.num_envs, env.device, env.cfg.one_policy_elevation)
    robot = env.scene['robot']
    points = _elevation_points_yaw(env, SceneEntityCfg('v10_pgtt_scanner'), robot)
    w, x, y, z = robot.data.root_quat_w.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    stage = getattr(getattr(env, '_one_policy_schedule', None), 'stage', 0)
    command_x = env.command_manager.get_command('base_velocity')[:, 0]
    return env._one_policy_elevation.update(points, robot.data.root_pos_w[:, :2], yaw, command_x,
                                            int(env.common_step_counter), stage)
