"""Training-only, terrain-gated stair and level-transition constraints.

These signals use simulator contacts and terrain labels for rewards/termination;
they do not alter the deployable V11 actor observations or action interface.
"""
from __future__ import annotations

import math
import torch


def ascending_stair_mask(terrain_types, ascending_ids, command_x, threshold=0.05):
    ids = torch.as_tensor(tuple(ascending_ids), device=terrain_types.device, dtype=terrain_types.dtype)
    return (terrain_types[:, None] == ids[None, :]).any(dim=1) & (command_x > threshold)


def supported_wheels(forces, threshold=5.0):
    """Count upward contact, not just the magnitude of a wall impact."""
    return (forces[..., 2] >= threshold) & (forces[..., 2] >= 0.5 * forces.norm(dim=-1))


def contact_point_riser_forces(forces, points, normals, counts, starts, root, yaw,
                              riser_x, riser_y, lower_z, upper_z, valid_faces,
                              *, capacity=32, tolerance=0.02, normal_cosine=0.70,
                              half_width=0.29):
    """Sum measured normal-force magnitudes on the two observed vertical faces.

    PhysX returns normal forces (N), positions and normals per contact patch.
    Horizontal tread normals and side-facing normals cannot pass this mask.
    Invalid/overflowed buffers fail explicitly, never masquerade as zero force.
    """
    counts, starts = counts.reshape(-1).long(), starts.reshape(-1).long()
    if counts.numel() != root.shape[0]:
        raise RuntimeError("Expected one filtered terrain body per front-wheel sensor")
    offsets = torch.arange(capacity, device=counts.device)[None, :]
    occupied = offsets < counts[:, None]
    indices = starts[:, None] + offsets
    if ((counts > capacity) | (counts < 0)).any() or (
        occupied & ((indices < 0) | (indices >= forces.numel()))
    ).any():
        raise RuntimeError("Front-wheel contact buffer overflow; increase contact_buffer_size")
    indices = indices.clamp(0, forces.numel() - 1)
    force = forces.reshape(-1)[indices]
    point, normal = points[indices], normals[indices]
    finite = torch.isfinite(point).all(-1) & torch.isfinite(normal).all(-1) & torch.isfinite(force)
    if (occupied & ~finite).any():
        raise RuntimeError("Non-finite measured front-wheel contact data")
    point, normal, force = torch.nan_to_num(point), torch.nan_to_num(normal), torch.nan_to_num(force)
    dx, dy = point[..., 0] - root[:, None, 0], point[..., 1] - root[:, None, 1]
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    x, y = c * dx + s * dy, -s * dx + c * dy
    # Contact normal acts on the wheel: the ascent face pushes against forward travel.
    normal_forward = c * normal[..., 0] + s * normal[..., 1]
    facing = (normal_forward <= -normal_cosine) & (normal[..., 2].abs() < 0.30)
    on_face = (
        ((x[..., None] - riser_x[:, None, :]).abs() <= tolerance)
        & ((y[..., None] - riser_y[:, None, :]).abs() <= half_width)
        & (point[..., 2, None] >= lower_z[:, None, :] - 0.005)
        & (point[..., 2, None] <= upper_z[:, None, :] + 0.005)
        & valid_faces[:, None, :]
    ).any(-1)
    selected = occupied & facing & on_face
    normal_force = torch.where(selected, force.clamp_min(0), 0).sum(-1)
    return normal_force, selected.sum(-1)


def measured_riser_contacts(env, risers, active):
    """Read current physics-step contact patches, retaining per-wheel diagnostics."""
    robot, cfg = env.scene["robot"], env.cfg.multi_terrain_guard
    w, x, y, z = robot.data.root_quat_w.unbind(-1)
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    output, contact_counts = [], []
    for side in ("fl", "fr"):
        sensor = env.scene.sensors[f"stair_{side}_contact"]
        # Initializes the public physics view and updates sensor timestamps.
        _ = sensor.data
        force, point, normal, _, count, start = sensor.contact_physx_view.get_contact_data(dt=env.cfg.sim.dt)
        fn, n = contact_point_riser_forces(
            force, point, normal, count, start, robot.data.root_pos_w, yaw,
            risers["riser_x"], risers["riser_y"], risers["riser_lower_world"],
            risers["riser_lower_world"] + risers["riser_height"],
            risers["valid"] & active[:, None], capacity=cfg.contact_buffer_size,
            tolerance=cfg.face_position_tolerance, normal_cosine=cfg.face_normal_cosine,
            half_width=env.cfg.v11_perception.tread_corridor_half_width + env.cfg.v11_perception.wheel_radius,
        )
        output.append(fn); contact_counts.append(n)
    force = torch.stack(output, -1)
    env._stair_contact_sample = {"force_n": force, "contacts": torch.stack(contact_counts, -1),
                                 "step": int(env.common_step_counter)}
    return force >= env.cfg.v11_perception.contact_force_threshold


class StairProgress:
    """Per-episode ascent funnel; reset individually, sample once per control step.

    A lift requires prior support and a >=1 cm rise while unsupported. Completion
    is V11's geometric clearance/crossing/tread-support event, not loss of contact.
    Counts are episode outcomes/event counts, never frame counts pretending to be steps.
    """
    def __init__(self, n, device):
        self.first_side = torch.full((n,), -1, device=device, dtype=torch.long)
        self.first_target = torch.zeros((n, 2), device=device)
        self.grounded = torch.zeros((n, 2), device=device, dtype=torch.bool)
        self.ground_z = torch.zeros((n, 2), device=device)
        self.seen = torch.zeros((n, 4), device=device, dtype=torch.bool)
        self.landings = torch.zeros((n, 2), device=device)
        self.multi_seconds = torch.zeros(n, device=device)
        self.multi_max_seconds = torch.zeros(n, device=device)
        self.skip_seen = torch.zeros(n, device=device, dtype=torch.bool)
        self.samples = torch.zeros(n, device=device)
        self.force_sum = torch.zeros((n, 2), device=device)
        self.force_peak = torch.zeros((n, 2), device=device)
        self.force_samples = torch.zeros(n, device=device)

    def reset(self, ids):
        for name, value in vars(self).items():
            value[ids] = -1 if name == "first_side" else 0

    def update(self, landing, support, bottom_z, active, dirty, lift_frames, skip_frames,
               dt, min_height, force_n=None):
        enabled = active & dirty
        front_support = support[:, :2]
        self.ground_z = torch.where(enabled[:, None] & front_support, bottom_z[:, :2], self.ground_z)
        self.grounded |= enabled[:, None] & front_support
        lifted = enabled[:, None] & self.grounded & ~front_support & (bottom_z[:, :2] - self.ground_z >= min_height)
        first = (self.first_side < 0) & lifted.any(-1)
        # 2 denotes simultaneous first lifts; don't silently assign ties to FL.
        side = torch.where(lifted.all(-1), 2, lifted.long().argmax(-1))
        self.first_side = torch.where(first, side, self.first_side)
        target = landing["reference_riser_world_xy"]
        self.first_target = torch.where(first[:, None], target, self.first_target)
        same_target = (target - self.first_target).norm(dim=-1) < 0.10
        chosen = (torch.arange(2, device=active.device)[None, :] == self.first_side[:, None]) | (self.first_side[:, None] == 2)
        valid_first = (self.first_side >= 0) & same_target
        landed_first = landing["landing_event"] & ((landing["current_completed_side"] == self.first_side) | (self.first_side == 2))
        stages = torch.stack((first, (landing["clearance"] & chosen).any(-1) & valid_first,
                              (landing["crossing"] & chosen).any(-1) & valid_first,
                              landed_first & valid_first), -1)
        self.seen |= stages & enabled[:, None]
        for index in range(2):
            self.landings[:, index] += (enabled & landing["landing_event"] &
                                        (landing["current_completed_side"] == index)).float()
        self.multi_seconds += ((lift_frames > 0) & enabled).float() * dt
        self.multi_max_seconds = torch.where(enabled, torch.maximum(self.multi_max_seconds, lift_frames * dt), self.multi_max_seconds)
        self.skip_seen |= enabled & (skip_frames > 0)
        self.samples += enabled.float()
        if force_n is not None:
            self.force_sum += force_n * enabled[:, None]
            self.force_peak = torch.where(enabled[:, None], torch.maximum(self.force_peak, force_n), self.force_peak)
            self.force_samples += enabled.float()

    def episode_metrics(self, ids):
        result = {f"stair_first_{name}_count": self.seen[ids, i].float()
                  for i, name in enumerate(("lift", "clearance", "crossing", "landing"))}
        for i, side in enumerate(("fl", "fr")):
            result[f"stair_first_lift_{side}_count"] = (self.first_side[ids] == i).float()
            result[f"stair_landing_{side}_count"] = self.landings[ids, i]
            result[f"stair_face_{side}_mean_n"] = self.force_sum[ids, i] / self.force_samples[ids].clamp_min(1)
            result[f"stair_face_{side}_peak_n"] = self.force_peak[ids, i]
        result.update(stair_first_lift_both_count=(self.first_side[ids] == 2).float(),
                      stair_multi_support_loss_s=self.multi_seconds[ids],
                      stair_multi_support_loss_max_s=self.multi_max_seconds[ids],
                      stair_skip_candidate_count=self.skip_seen[ids].float(),
                      stair_active_samples=self.samples[ids],
                      stair_face_valid_samples=self.force_samples[ids])
        return result


def stair_safety_values(support, wheel_y, target_active, front_x, target_x,
                        *, min_width=0.25, step_width=0.30, skip_margin=0.03):
    """Return same-level-independent width, multi-lift and overstep signals."""
    if support.ndim != 2 or support.shape[1] != 4 or wheel_y.shape != support.shape:
        raise ValueError("Expected FL/FR/HL/HR support and lateral positions [N, 4]")
    if front_x.shape != (support.shape[0], 2):
        raise ValueError("Expected front wheel coordinates [N, 2]")
    depth = torch.as_tensor(step_width, device=front_x.device)
    if min_width <= 0 or (depth <= 0).any() or skip_margin < 0 or (depth <= skip_margin).any():
        raise ValueError("Invalid stair width or skip geometry")
    widths = torch.stack((wheel_y[:, 0] - wheel_y[:, 1], wheel_y[:, 2] - wheel_y[:, 3]), dim=1)
    narrow = ((min_width - widths).clamp_min(0.0) / min_width).square().mean(dim=1).clamp(0, 1)
    simultaneous_lift = (~support).sum(dim=1) >= 2
    # An uncompleted locked edge remains the target; reaching the next edge
    # while that target is unresolved is evidence of a possible skipped riser.
    overstep = target_active & (front_x.max(dim=1).values > target_x + depth - skip_margin)
    return narrow, simultaneous_lift, overstep


def rear_posture_cost(rear_x, hip_x, rear_knee, default_knee,
                      *, free_reach=0.18, reach_scale=0.15, knee_slack=0.20, knee_scale=0.20):
    """Penalize rearward reach and straightening beyond the neutral knee pose."""
    reach = (hip_x - rear_x - free_reach).clamp_min(0.0) / reach_scale
    straightening = (rear_knee - default_knee - knee_slack).clamp_min(0.0) / knee_scale
    return (reach.square() + straightening.square()).mean(dim=1).clamp(0, 1)


def update_recovery_state(seen, frames, remaining, uneven, flat, *, confirm_frames, recovery_frames):
    """Detect return to contact-confirmed level ground after uneven terrain."""
    if confirm_frames < 1 or recovery_frames < 1:
        raise ValueError("Recovery durations must be positive")
    seen = seen | uneven
    frames_next = torch.where(seen & flat, frames + 1, torch.zeros_like(frames))
    event = (frames < confirm_frames) & (frames_next >= confirm_frames) & seen
    remaining = torch.where(event, torch.full_like(remaining, recovery_frames), (remaining - 1).clamp_min(0))
    return seen, frames_next, remaining


def _state(env):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state

    now = int(env.common_step_counter)
    cached = getattr(env, "_multi_terrain_guard", None)
    if cached is not None and (cached["last_step"] == now).all():
        return cached
    base = v11_state(env)
    asset = env.scene["robot"]
    sensor = env.scene.sensors["contact_forces"]
    if cached is None:
        body_ids, sensor_ids = [], []
        for name in ("fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"):
            bodies, bn = asset.find_bodies(name)
            contacts, cn = sensor.find_bodies(name)
            if len(bodies) != 1 or bn != [name] or len(contacts) != 1 or cn != [name]:
                raise RuntimeError(f"Cannot resolve {name} for terrain guards")
            body_ids.append(bodies[0]); sensor_ids.append(contacts[0])
        hips, hip_names = asset.find_bodies(["hl_hipy", "hr_hipy"], preserve_order=True)
        knees, knee_names = asset.find_joints(["hl_knee_joint", "hr_knee_joint"], preserve_order=True)
        if hip_names != ["hl_hipy", "hr_hipy"] or knee_names != ["hl_knee_joint", "hr_knee_joint"]:
            raise RuntimeError("Cannot resolve rear hip/knee names for descent guard")
        cached = {"bodies": body_ids, "sensors": sensor_ids, "hips": hips, "knees": knees,
                  "last_step": torch.full((env.num_envs,), -1, device=env.device, dtype=torch.long),
                  "last_episode_length": env.episode_length_buf.clone(),
                  "lift_frames": torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
                  "skip_frames": torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
                  "episode_violation": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
                  "descent_completions": torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
                  "seen": torch.zeros(env.num_envs, device=env.device, dtype=torch.bool),
                  "flat_frames": torch.zeros(env.num_envs, device=env.device, dtype=torch.long),
                  "recovery_frames": torch.zeros(env.num_envs, device=env.device, dtype=torch.long)}
        env._multi_terrain_guard = cached
    dirty = cached["last_step"] != now
    reset = dirty & (env.episode_length_buf < cached["last_episode_length"])
    for name in ("lift_frames", "skip_frames", "episode_violation", "descent_completions", "seen", "flat_frames", "recovery_frames"):
        cached[name][reset] = 0
    if not hasattr(env, "_stair_progress"):
        env._stair_progress = StairProgress(env.num_envs, env.device)
    env._stair_progress.reset(reset)
    cached["last_episode_length"][dirty] = env.episode_length_buf[dirty]
    wheels = asset.data.body_pos_w[:, cached["bodies"]]
    hips = asset.data.body_pos_w[:, cached["hips"]]
    forces = sensor.data.net_forces_w[:, cached["sensors"]]
    support = supported_wheels(forces, env.cfg.multi_terrain_guard.support_force)
    root = asset.data.root_pos_w
    w, x, y, z = asset.data.root_quat_w.unbind(dim=-1)
    yaw = torch.atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z))
    c, s = torch.cos(yaw)[:, None], torch.sin(yaw)[:, None]
    def local_xy(points):
        dx = points[..., 0] - root[:, None, 0]
        dy = points[..., 1] - root[:, None, 1]
        return c*dx + s*dy, -s*dx + c*dy
    wheel_x, wheel_y = local_xy(wheels)
    hip_x, _ = local_xy(hips)
    commands = env.command_manager.get_command("base_velocity")
    cfg = env.cfg.multi_terrain_guard
    terrain_types = env.scene.terrain.terrain_types
    ascent = ascending_stair_mask(terrain_types, env.cfg.v11_perception.ascending_stair_terrain_type_ids,
                                   commands[:, 0], env.cfg.v11_perception.forward_command_threshold)
    stair_ids = tuple(env.cfg.v11_perception.stair_terrain_type_ids)
    ascent_ids = set(env.cfg.v11_perception.ascending_stair_terrain_type_ids)
    descending_ids = tuple(i for i in stair_ids if i not in ascent_ids)
    descent = ascending_stair_mask(terrain_types, descending_ids, commands[:, 0],
                                   env.cfg.v11_perception.forward_command_threshold)
    cached["descent_completions"] += (dirty & descent & base["descent"]["completion_event"]).long()
    landing = base["landing"]
    active_ascent = ascent & landing["target_active"]
    depth_table = getattr(env.cfg, "one_policy_stair_depths", None)
    depth = (torch.as_tensor(depth_table, device=env.device)[terrain_types]
             if depth_table is not None else cfg.step_width)
    width, multi_lift, skip = stair_safety_values(
        support, wheel_y, landing["target_active"], wheel_x[:, :2], landing["target_riser_x"],
        min_width=cfg.min_width, step_width=depth, skip_margin=cfg.skip_margin)
    # Debounce transient contact loss rather than imposing an FL/FR sequence.
    cached["lift_frames"][dirty] = torch.where(active_ascent & multi_lift, cached["lift_frames"] + 1,
                                         torch.zeros_like(cached["lift_frames"]))[dirty]
    cached["skip_frames"][dirty] = torch.where(active_ascent & skip, cached["skip_frames"] + 1,
                                         torch.zeros_like(cached["skip_frames"]))[dirty]
    frames = max(1, math.ceil(cfg.violation_time_s / env.step_dt))
    cached["episode_violation"] |= (cached["skip_frames"] >= frames)
    if cfg.terminate_on_multi_lift:
        cached["episode_violation"] |= cached["lift_frames"] >= frames
    rear = rear_posture_cost(wheel_x[:, 2:], hip_x, asset.data.joint_pos[:, cached["knees"]],
                             asset.data.default_joint_pos[:, cached["knees"]],
                             free_reach=cfg.rear_free_reach, reach_scale=cfg.rear_reach_scale,
                             knee_slack=cfg.knee_slack, knee_scale=cfg.knee_scale)
    bottom_z = wheels[..., 2] - float(env.cfg.v11_perception.wheel_radius)
    sample = getattr(env, "_stair_contact_sample", None)
    force_n = sample["force_n"] if sample is not None and sample["step"] == now else None
    env._stair_progress.update(landing, support, bottom_z, active_ascent, dirty,
                               cached["lift_frames"], cached["skip_frames"], env.step_dt,
                               cfg.front_lift_min_height, force_n)
    spread = bottom_z.amax(dim=1) - bottom_z.amin(dim=1)
    edge_visible = base["valid"].any(dim=1)
    uneven = edge_visible | (spread > cfg.uneven_height)
    flat = support.all(dim=1) & (spread < cfg.flat_height_tolerance) & ~edge_visible
    seen, flat_frames, remaining = update_recovery_state(
        cached["seen"], cached["flat_frames"], cached["recovery_frames"], uneven, flat,
        confirm_frames=max(1, math.ceil(cfg.flat_confirmation_s / env.step_dt)),
        recovery_frames=max(1, math.ceil(cfg.recovery_duration_s / env.step_dt)))
    values = {"seen": seen, "flat_frames": flat_frames, "recovery_frames": remaining,
                   "ascent": active_ascent, "descent": descent & base["descent"]["target_active"],
                   "width_cost": width, "rear_cost": rear, "overstep": skip,
                   "completion_event": landing["landing_event"], "recovering": remaining > 0,
                   "clearance": root[:, 2] - bottom_z.mean(dim=1)}
    for key, value in values.items():
        if key not in cached:
            cached[key] = torch.zeros_like(value)
        cached[key][dirty] = value[dirty]
    cached["last_step"][dirty] = now
    return cached


def stair_width_cost(env):
    s = _state(env)
    return s["width_cost"] * s["ascent"].float()


def stair_step_reward(env):
    """Credit a physical riser completion, regardless of which front side leads."""
    s = _state(env)
    return (s["ascent"] & s["completion_event"] & ~s["overstep"]).float() / env.step_dt


def descent_rear_cost(env):
    s = _state(env)
    return s["rear_cost"] * s["descent"].float()


def invalid_stair_motion(env):
    s = _state(env)
    frames = max(1, math.ceil(env.cfg.multi_terrain_guard.violation_time_s / env.step_dt))
    multi_lift = (s["lift_frames"] >= frames) & env.cfg.multi_terrain_guard.terminate_on_multi_lift
    return s["ascent"] & (multi_lift | (s["skip_frames"] >= frames))


def level_recovery_cost(env):
    s = _state(env)
    cfg = env.cfg.multi_terrain_guard
    deficit = ((cfg.recovery_min_clearance - s["clearance"]).clamp_min(0.0) / cfg.recovery_height_scale).square()
    tilt = env.scene["robot"].data.projected_gravity_b[:, :2].square().sum(dim=1)
    return (deficit.clamp(0, 1) + tilt.clamp(0, 1)) * s["recovering"].float()


def transition_velocity_reward(env):
    s = _state(env)
    robot = env.scene["robot"]
    command = env.command_manager.get_command("base_velocity")
    xy_error = (robot.data.root_lin_vel_b[:, :2] - command[:, :2]).square().sum(dim=1)
    yaw_error = (robot.data.root_ang_vel_b[:, 2] - command[:, 2]).square()
    return torch.exp(-(xy_error + 0.25 * yaw_error) / 0.5) * s["recovering"].float()
