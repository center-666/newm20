"""Outcome-gated platform sequence for one shared policy.

Only reward/termination logic reads these phases. They never select actions,
networks or observations. All positive jump credit requires actual upper-tread
support and is paid at most once per episode.
"""
from __future__ import annotations

import torch

from kinematics import model_geometry
from spec import PLATFORM_HEIGHTS, PLATFORM_RELIEF, PLATFORM_SEQUENCE as CFG, column_names,TRANSITION_LAYOUTS
from local_terrain import local_context
from contact_rules import classify_riser_contact

PLATFORM_COUNTERS = ("platform_attempts", "front_supports", "rear_pushes", "rear_takeoffs", "front_drives",
                     "sequence_completions", "failed_jumps", "repeat_jumps", "premature_hops")


class PlatformSequence:
    def __init__(self, count, device):
        self.device = device
        self.count = count
        self.stage = torch.zeros(count, device=device, dtype=torch.long)
        self.attempts = torch.zeros_like(self.stage)
        self.timer = torch.zeros(count, device=device)
        self.approach_time = torch.zeros_like(self.timer)
        self.front_time = torch.zeros_like(self.timer)
        self.rear_time = torch.zeros_like(self.timer)
        self.front_reference = torch.zeros_like(self.timer)
        self.front_paid = torch.zeros(count, device=device, dtype=torch.bool)
        self.drive_paid = torch.zeros_like(self.front_paid)
        self.complete_paid = torch.zeros_like(self.front_paid)
        self.rear_push_seen = torch.zeros_like(self.front_paid)
        self.rear_takeoff_seen = torch.zeros_like(self.front_paid)
        self.front_work = torch.zeros_like(self.timer)
        self.front_pitch_use = torch.zeros_like(self.timer)
        self.rear_work = torch.zeros_like(self.timer)
        self.counts = torch.zeros((count, len(PLATFORM_COUNTERS)), device=device)
        self.relax = torch.zeros_like(self.front_paid)
        self.front_hip_relax = torch.zeros_like(self.front_paid)
        self.rear_hip_relax = torch.zeros_like(self.front_paid)

    def reset(self, ids):
        for value in vars(self).values():
            if torch.is_tensor(value) and value.ndim:
                value[ids] = 0

    def update(self, sample, dt):
        eligible = sample["eligible"]
        safe = sample["safe"]
        low, high = CFG["approach_distance_m"]
        window = eligible & safe & (sample["front_gap"] >= low) & (sample["front_gap"] <= high)
        self.approach_time = torch.where(window & (self.stage == 0), self.approach_time+dt, 0.0)
        active = (self.stage == 1) | (self.stage == 2) | (self.stage == 3)
        self.timer = torch.where(active, self.timer + dt, self.timer)
        start = window & sample["front_lift_onset"] & (self.stage == 0) & (self.attempts < 2)
        repeat = start & (self.attempts > 0)
        # Hopping too early/late and rear-first hopping receive no relaxation.
        premature = (eligible & (self.stage == 0) &
                     (sample["front_lift_onset"] | sample["rear_lift_onset"]) & ~start)
        self.attempts += start.long()
        self.stage = torch.where(start, 1, self.stage)
        self.timer = torch.where(start, 0.0, self.timer)
        self.front_work = torch.where(start, 0.0, self.front_work)
        self.front_pitch_use = torch.where(start, 0.0, self.front_pitch_use)
        self.rear_work = torch.where(start, 0.0, self.rear_work)
        self.rear_push_seen = torch.where(start, False, self.rear_push_seen)
        self.rear_takeoff_seen = torch.where(start, False, self.rear_takeoff_seen)
        # Anatomically directed hip-pitch lift is buffered while the front
        # legs rise. It is only paid after actual upper-platform support.
        self.front_pitch_use += (sample["front_pitch_lift_rate"].clamp(0,1) *
                                 (self.stage == 1) * dt)
        self.front_time = torch.where(sample["front_top_support"] & (self.stage >= 1),
                                      self.front_time + dt, 0.0)
        front_success = ((self.stage == 1) & (self.front_time >= CFG["front_support_s"]) & safe & eligible)
        front_event = front_success & ~self.front_paid
        self.front_paid |= front_success
        self.front_reference = torch.where(front_success, sample["front_path_x"], self.front_reference)
        self.stage = torch.where(front_success, 2, self.stage)
        self.timer = torch.where(front_success, 0.0, self.timer)
        # Credit active extension only under load and while the body advances.
        # No torque-magnitude or airborne leg-swing reward can be farmed.
        front_work = ((self.stage == 1) & window & sample["front_low_support"] &
                      (sample["path_speed"] > 0.03))
        self.front_work += sample["front_extension_work"].clamp(0, 1) * front_work * dt
        following = (self.stage == 2) | (self.stage == 3)
        push = (following & eligible & safe & sample["front_top_support"] & sample["rear_low_support"] &
                (sample["rear_extension_work"] > 0.05) & (sample["path_speed"] > 0.03))
        rear_event = push & ~self.rear_push_seen
        self.rear_push_seen |= push
        rear_takeoff = following & self.rear_push_seen & sample["rear_lift_onset"] & sample["front_top_support"]
        rear_takeoff_event = rear_takeoff & ~self.rear_takeoff_seen
        self.rear_takeoff_seen |= rear_takeoff
        self.rear_work += sample["rear_extension_work"].clamp(0, 1) * push * dt
        front_advance = sample["front_path_x"] - self.front_reference
        drive = (following & sample["front_top_support"] &
                 (front_advance >= CFG["front_advance_m"]) & self.rear_takeoff_seen & eligible & safe)
        drive_event = drive & ~self.drive_paid
        self.drive_paid |= drive
        self.stage = torch.where(drive, 3, self.stage)
        self.rear_time = torch.where(sample["rear_top_support"] & sample["front_top_support"] & safe,
                                     self.rear_time + dt, 0.0)
        completion = ((self.stage == 3) & self.rear_takeoff_seen & eligible & safe &
                      (self.rear_time >= CFG["stable_finish_s"]))
        completion_event = completion & ~self.complete_paid
        self.complete_paid |= completion
        # Stage 4 is finished; 5 is a resolved failed follow, without more jump
        # reward/relaxation. A failed front reach can rearm after full support.
        self.stage = torch.where(completion, 4, self.stage)
        active = (self.stage == 1) | (self.stage == 2) | (self.stage == 3)
        returned = sample["all_low_support"] & (self.timer > 0.20)
        timeout = (((self.stage == 1) & (self.timer > CFG["front_attempt_timeout_s"])) |
                   (((self.stage == 2) | (self.stage == 3)) & (self.timer > CFG["rear_follow_timeout_s"])))
        failed = active & (~eligible | ~safe | timeout | returned)
        front_failure = failed & (self.stage == 1)
        self.stage = torch.where(failed, 5, self.stage)
        self.stage = torch.where(front_failure & sample["all_low_support"] & (self.attempts < 2), 0, self.stage)
        self.stage = torch.where((self.stage == 5) & ~self.front_paid &
                                 sample["all_low_support"] & (self.attempts < 2), 0, self.stage)
        self.relax = eligible & safe & ((self.stage == 1) | (self.stage == 2) | (self.stage == 3) |
                                        (window & (self.stage == 0) & (self.attempts < 2) & (self.approach_time <= 0.75)))
        self.front_hip_relax = self.relax
        self.rear_hip_relax = self.relax & ((self.stage == 2) | (self.stage == 3))
        values = (start, front_event, rear_event, rear_takeoff_event, drive_event, completion_event, failed, repeat, premature)
        for index, value in enumerate(values):
            self.counts[:, index] += value.float()
        # Motion/extension quality earns NOTHING before a successful support
        # result. Its total bonus is bounded to 0.5/1.0 per episode.
        clean_first_attempt = self.attempts == 1
        reward = ((front_event*(CFG["front_support_bonus"] + 0.5*self.front_work.clamp(0, 1) +
                              0.5*(self.front_pitch_use/0.5).clamp(0,1)) +
                  drive_event*CFG["front_drive_bonus"] +
                  completion_event*(CFG["rear_completion_bonus"] + self.rear_work.clamp(0, 1)))*clean_first_attempt -
                  failed*CFG["failed_jump_penalty"] - repeat*CFG["repeat_jump_penalty"] -
                  premature*CFG["failed_jump_penalty"])
        return reward / dt


def _runtime(env):
    state = getattr(env, "_teacher_platform_runtime", None)
    if state is not None:
        return state
    robot = env.scene["robot"]
    contact = env.scene.sensors["contact_forces"]
    names = [f"{leg}_wheel" for leg in ("fl", "fr", "hl", "hr")]
    wheel_ids, wheel_names = robot.find_bodies(names, preserve_order=True)
    sensor_ids, sensor_names = contact.find_bodies(names, preserve_order=True)
    if tuple(wheel_names) != tuple(names) or tuple(sensor_names) != tuple(names):
        raise RuntimeError("M20 platform reward requires FL,FR,HL,HR wheel ordering.")
    joint_names = [f"{leg}_{joint}_joint" for leg in ("fl", "fr", "hl", "hr") for joint in ("hipy", "knee")]
    joint_ids, actual_joints = robot.find_joints(joint_names, preserve_order=True)
    if tuple(actual_joints) != tuple(joint_names):
        raise RuntimeError("M20 hip/knee ordering does not match reference kinematics.")
    gen = env.scene.terrain.cfg.terrain_generator
    columns = column_names({k: v.proportion for k,v in gen.sub_terrains.items()}, gen.num_cols)
    geometry = model_geometry()
    state = {
        "sequence": PlatformSequence(env.num_envs, env.device), "step": -1,
        "high_up_columns": torch.tensor(["stairs_up_high_platform" in name or
            (name in TRANSITION_LAYOUTS and TRANSITION_LAYOUTS[name]["pair"][1] == "platform_up") for name in columns], device=env.device),
        "high_columns":torch.tensor(["high_platform" in name or
            (name in TRANSITION_LAYOUTS and "platform" in TRANSITION_LAYOUTS[name]["pair"][1]) for name in columns],device=env.device),
        "transition_axes":torch.tensor([TRANSITION_LAYOUTS[name]["axis"] if name in TRANSITION_LAYOUTS and
            "platform" in TRANSITION_LAYOUTS[name]["pair"][1] else -1 for name in columns],device=env.device),
        "wheel_ids": wheel_ids, "sensor_ids": sensor_ids, "joint_ids": joint_ids,
        "previous_clearance": torch.zeros((env.num_envs, 4), device=env.device),
        "leg_upper": geometry["legs"]["fl"]["upper_m"],
        "leg_lower": geometry["legs"]["fl"]["lower_m"],
        "radius": geometry["legs"]["fl"]["wheel_radius_m"],
    }
    env._teacher_platform_runtime = state
    return state


def platform_update(env):
    runtime = _runtime(env)
    if runtime["step"] == env.common_step_counter:
        return runtime
    robot = env.scene["robot"]
    data = robot.data
    terrain = env.scene.terrain
    wheels = data.body_pos_w[:, runtime["wheel_ids"], :]
    velocity = data.body_lin_vel_w[:, runtime["wheel_ids"], :]
    # Current contact is used for support. Historical peak support must not
    # keep a wheel 'grounded' after it has actually left the surface.
    forces = env.scene.sensors["contact_forces"].data.net_forces_w[:, runtime["sensor_ids"], :]
    command_term = env.command_manager.get_term("base_velocity")
    command = env.command_manager.get_command("base_velocity")
    heading = data.heading_w
    forward = torch.stack((heading.cos(), heading.sin()), -1)
    lateral = torch.stack((-heading.sin(), heading.cos()), -1)
    path_speed = (data.root_lin_vel_w[:, :2]*forward).sum(-1)
    # Lateral command error owns detour penalties. A valid earlier turn or
    # side-step must not lock platform posture relief to a stale world path.
    deviation = torch.zeros(env.num_envs,device=env.device)
    high_up = runtime["high_up_columns"][terrain.terrain_types]
    heights = torch.tensor(PLATFORM_HEIGHTS, device=env.device)[terrain.terrain_levels]
    context = local_context(env)
    eligible = (high_up & context["platform_wheels"].any(-1) & (heights >= 0.50) &
                (command[:,0] > 0.12) & (command[:,1].abs() < 0.1))
    heading_servo = getattr(command_term, "is_heading_env", torch.zeros_like(eligible))
    eligible &= heading_servo | (command[:,2].abs() < 0.15)
    origin = terrain.env_origins
    # Determine the actual outward face intersected by the fixed world path,
    # including random spawn offset. Keep that same face after crossing it.
    platform_cfg = terrain.cfg.terrain_generator.sub_terrains.get("single_stairs_up_high_platform")
    half = float(platform_cfg.approach_platform_width)/2 if platform_cfg is not None else 1.0
    reference = data.root_pos_w[:,:2] - origin[:, :2]
    direction_sign = torch.where(forward >= 0, 1.0, -1.0)
    distances = (direction_sign*half-reference) / torch.where(forward.abs() > 1e-5, forward, 1e-5)
    distances = torch.where(forward.abs() > 1e-5, distances, torch.full_like(distances, 1e6))
    axis = distances.argmin(-1)
    transition_axis = runtime["transition_axes"][terrain.terrain_types]
    axis = torch.where(transition_axis>=0,transition_axis,axis)
    normal = torch.zeros_like(forward).scatter_(1, axis[:,None], direction_sign.gather(1,axis[:,None]))
    positive_normal = torch.zeros_like(forward).scatter_(1,axis[:,None],1.0)
    normal = torch.where((transition_axis>=0)[:,None],positive_normal,normal)
    eligible &= (forward*normal).sum(-1)>0.50
    local = wheels[..., :2]-origin[:,None,:2]
    plane_coordinate = (local*normal[:,None,:]).sum(-1)
    beyond = plane_coordinate >= half+runtime["radius"]
    bottom = wheels[...,2]-runtime["radius"]
    ground = origin[:,2,None]
    target = ground+heights[:,None]
    high = runtime["high_columns"][terrain.terrain_types]
    lower = torch.where(high_up[:,None],ground,ground-heights[:,None]).expand(-1,4)
    upper = torch.where(high_up[:,None],target,ground).expand(-1,4)
    face_xy = origin[:,None,:2]+half*normal[:,None,:]
    edge = dict(valid=high[:,None].expand(-1,4),xy=face_xy.expand(-1,4,-1),
                normal=normal[:,None,:].expand(-1,4,-1),lower=lower,upper=upper)
    contact_state = classify_riser_contact(wheels,forces,edge,high_up,high,runtime["radius"])
    contact = forces[...,2] >= 12.0
    stationary_z = velocity[...,2].abs() < 0.30
    top = beyond & contact_state["tread_support"] & stationary_z
    low = contact_state["ground_support"]
    # Debounced lift onsets based on actual ground clearance, reset each episode.
    clearance = bottom-ground
    lifted = (clearance > 0.04) & (runtime["previous_clearance"] <= 0.04)
    front_lift = lifted[:,:2].any(-1)
    rear_lift = lifted[:,2:].any(-1)
    runtime["previous_clearance"] = clearance.clone()
    knee_ids = runtime["joint_ids"][1::2]
    hip_ids = runtime["joint_ids"][0::2]
    hip = data.joint_pos[:,hip_ids]
    hip_velocity = data.joint_vel[:,hip_ids]
    knee = data.joint_pos[:,knee_ids]
    knee_velocity = data.joint_vel[:,knee_ids]
    upper, lower = runtime["leg_upper"], runtime["leg_lower"]
    length = (upper**2+lower**2+2*upper*lower*knee.cos()).clamp(min=1e-6).sqrt()
    extension_rate = -upper*lower*knee.sin()*knee_velocity/length
    # Positive actuator work together with actual loaded leg extension.
    joint_power = (data.applied_torque[:,runtime["joint_ids"]]*data.joint_vel[:,runtime["joint_ids"]]).reshape(env.num_envs,4,2).sum(-1)
    # The knee Jacobian tends to zero at full extension, so a locked straight
    # leg cannot earn work credit by increasing torque without actual motion.
    extension_work = ((extension_rate/(upper+lower)).clamp(0,1)*
                      (joint_power/150).clamp(0,1)*contact.float()).clamp(0,1)
    hip_pitch_lift_rate = ((upper*hip.sin()+lower*(hip+knee).sin())*hip_velocity/(upper+lower)).clamp(0,1)
    gravity = data.projected_gravity_b
    roll = torch.atan2(-gravity[:,1], -gravity[:,2])
    pitch = torch.asin(gravity[:,0].clamp(-1,1))
    # Ground-truth bounds: pitch can grow to reach the platform; roll and
    # inversion are never relaxed. A 20 s episode cannot keep this gate open.
    safe = ((roll.abs() < 0.70) & (pitch.abs() < 1.30) & (gravity[:,2] < 0) & (deviation < 0.40) &
            ~contact_state["face"].any(-1))
    sample = {
        "eligible": eligible, "safe": safe,
        "front_gap": (half-plane_coordinate[:,:2]-runtime["radius"]).mean(-1),
        "front_lift_onset": front_lift, "rear_lift_onset": rear_lift,
        "front_top_support": top[:,:2].all(-1), "rear_top_support": top[:,2:].all(-1),
        "front_low_support": low[:,:2].any(-1), "rear_low_support": low[:,2:].any(-1),
        "all_low_support": low.all(-1),
        "front_path_x": (wheels[:,:2,:2].mean(1)*forward).sum(-1), "path_speed": path_speed,
        "front_extension_work": extension_work[:,:2].mean(-1),
        "front_pitch_lift_rate": hip_pitch_lift_rate[:,:2].mean(-1),
        "rear_extension_work": extension_work[:,2:].mean(-1),
    }
    runtime["reward"] = runtime["sequence"].update(sample, env.step_dt)
    runtime["sample"] = sample
    runtime["top_support"] = top
    runtime["contact"] = contact_state
    runtime["normal"] = normal
    runtime["step"] = env.common_step_counter
    return runtime


def platform_sequence_reward(env):
    return platform_update(env)["reward"]


def relaxation(env, key):
    sequence = platform_update(env)["sequence"]
    gate = sequence.front_hip_relax if key == "front_hip_pitch" else (
        sequence.rear_hip_relax if key == "rear_hip_pitch" else sequence.relax)
    return torch.where(gate, PLATFORM_RELIEF[key], 1.0)


def reset_platform(env, env_ids):
    runtime = getattr(env, "_teacher_platform_runtime", None)
    if runtime is None:
        return
    runtime["sequence"].reset(env_ids)
    runtime["previous_clearance"][env_ids] = 0


def platform_bad_orientation(env):
    gravity = env.scene["robot"].data.projected_gravity_b
    normal_failure = (gravity[:,2] > 0) | (gravity[:,:2].abs() > 0.7).any(-1)
    runtime = platform_update(env)
    roll = torch.atan2(-gravity[:,1], -gravity[:,2])
    pitch = torch.asin(gravity[:,0].clamp(-1,1))
    transient_failure = (roll.abs() > 0.70) | (pitch.abs() > 1.30) | (gravity[:,2] >= 0)
    return torch.where(runtime["sequence"].relax, transient_failure, normal_failure)
