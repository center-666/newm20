"""Bidirectional stair path/collision shaping and transient platform relief."""
from __future__ import annotations

import importlib
import torch

from platform_rewards import platform_update, relaxation
from spec import REWARD_WEIGHTS, column_names
from contact_rules import landing_impact_cost,nearest_surface,surface_support
from local_terrain import local_context,ROUGH,FLAT
from command_geometry import tracking_components,heading_error,heading_cost


def old_rewards():
    return importlib.import_module("rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards")


def stair_mask(env):
    context = local_context(env)
    return context["stair_wheels"].any(-1)|context["platform_wheels"].any(-1)


def path_components(env, command_name):
    robot = env.scene["robot"]
    command = env.command_manager.get_command(command_name)
    velocity = robot.data.root_lin_vel_b[:,:2]
    active,along,cross_speed,_ = tracking_components(command,velocity)
    # A body-frame velocity task does not impose a fixed world path after a
    # turn or an intentional lateral/reverse command.
    return active,torch.zeros_like(along),along,cross_speed


def signed_forward_progress(env, command_name, target_speed_fraction=0.65,
                            command_threshold=0.12, asset_cfg=None):
    """Higher bounded progress, with negative retreat credit and no idle bonus."""
    command = env.command_manager.get_command(command_name)
    from tracking_diagnostics import tracking_update
    tracking_update(env)
    straight, error, speed, _ = path_components(env, command_name)
    requested = command[:,:2].norm(dim=-1)
    target = (requested*target_speed_fraction).clamp(min=0.05)
    score = (speed/target).clamp(-1.0,1.0)
    # Signed command projection applies equally to forward, reverse and side
    # stepping. Vector tracking separately penalizes orthogonal deviations.
    # Strong stair/platform progression does not impose the same push/airtime
    # incentive on random rough ground. PPO still trains one shared actor.
    factor = torch.where(stair_mask(env),1.0,
        REWARD_WEIGHTS["nonstair_forward_progress"]/REWARD_WEIGHTS["forward_progress"])
    return score*straight*(requested > command_threshold)*factor


def stair_speed_tracking(env,command_name,speed_scale=0.25):
    """Extra bounded forward-speed tracking for stairs AND platforms."""
    command = env.command_manager.get_command(command_name)
    straight,_,speed,_ = path_components(env,command_name)
    velocity_error = (env.scene["robot"].data.root_lin_vel_b[:,:2]-command[:,:2]).square().sum(-1)
    score = torch.exp(-velocity_error/speed_scale**2)
    # No standing reward from an almost-zero command or from wheelspin.
    return score*straight*stair_mask(env)*(speed > 0.03)


def lateral_detour_cost(env, command_name):
    command = env.command_manager.get_command(command_name)
    _,_,_,deviation = tracking_components(command,env.scene["robot"].data.root_lin_vel_b)
    cost = 1.0-torch.exp(-((deviation-0.05).clamp(min=0)/0.20).square())
    return cost*stair_mask(env)


def ascent_heading_cost(env,command_name="base_velocity"):
    return heading_cost(heading_error(env,command_name))*local_context(env)["ascending"]


def ascent_yaw_rate_cost(env,command_name="base_velocity"):
    command = env.command_manager.get_command(command_name)
    error = env.scene["robot"].data.root_ang_vel_b[:,2]-command[:,2]
    cost = 1-torch.exp(-((error.abs()-0.05).clamp(min=0)/0.25).square())
    return cost*local_context(env)["ascending"]


def ascent_yaw_acceleration_cost(env,command_name="base_velocity"):
    yaw = env.scene["robot"].data.root_ang_vel_b[:,2]
    state = getattr(env,"_teacher_yaw_acceleration",None)
    if state is None:
        state = dict(step=-1,previous=yaw.clone(),value=torch.zeros_like(yaw))
        env._teacher_yaw_acceleration = state
    if state["step"] != env.common_step_counter:
        target = env.command_manager.get_term(command_name).command_yaw_acceleration
        excess = (((yaw-state["previous"])/env.step_dt-target).abs()-1.0).clamp(min=0)
        state.update(step=env.common_step_counter,previous=yaw.clone(),value=1-torch.exp(-(excess/3.0).square()))
    return state["value"]*local_context(env)["ascending"]


def command_velocity_deficit(env,command_name,min_speed_fraction=0.65,speed_scale=0.35,
                            command_threshold=0.12,asset_cfg=None):
    command = env.command_manager.get_command(command_name)
    active,_,speed,_ = path_components(env,command_name)
    shortfall = (command[:,:2].norm(dim=-1)*min_speed_fraction-speed).clamp(min=0)
    return (1-torch.exp(-(shortfall/speed_scale).square()))*active


def command_yaw_error_cost(env,command_name="base_velocity"):
    error = env.scene["robot"].data.root_ang_vel_b[:,2]-env.command_manager.get_command(command_name)[:,2]
    return 1-torch.exp(-(error/0.40).square())


def local_velocity_hold(env,command_name="base_velocity"):
    velocity = env.scene["robot"].data.root_lin_vel_b
    command = env.command_manager.get_command(command_name)
    error = (velocity[:,:2]-command[:,:2]).square().sum(-1)
    return torch.exp(-error/0.35**2)*stair_mask(env)


def wheel_face_collision(env, command_name, contact_sensor_cfg,
                         force_threshold=50.0, force_scale=150.0):
    """High-platform wall load; tread/ground support use separate categories."""
    runtime = platform_update(env)
    contact = runtime["contact"]
    normal_force = contact["face_normal_force"]
    cost = (((normal_force-force_threshold).clamp(min=0)/force_scale).square()*contact["face"]).mean(-1)
    # Ordinary stairs have their own per-riser ledger, avoiding duplicate
    # horizontal impact costs. This legacy-wide term remains for high platforms.
    high = runtime["high_columns"][env.scene.terrain.terrain_types]
    return 2.0*torch.tanh(cost/2.0)*high


def _landing_contact(env):
    state = getattr(env,"_teacher_landing_contact",None)
    if state is None:
        from platform_rewards import _runtime
        platform = _runtime(env)
        state = dict(step=-1,wheel_ids=platform["wheel_ids"],sensor_ids=platform["sensor_ids"],
            previous_support=torch.zeros((env.num_envs,4),dtype=torch.bool,device=env.device),
            previous_downward_speed=torch.zeros((env.num_envs,4),device=env.device))
        env._teacher_landing_contact = state
    if state["step"] == env.common_step_counter:
        return state
    robot = env.scene["robot"]
    wheels = robot.data.body_pos_w[:,state["wheel_ids"],:]
    forces = env.scene.sensors["contact_forces"].data.net_forces_w[:,state["sensor_ids"],:]
    hits = env.scene.sensors["height_scanner"].data.ray_hits_w
    surface,known = nearest_surface(wheels,hits)
    support = surface_support(wheels,forces,surface,known)
    downward_speed = (-robot.data.body_lin_vel_w[:,state["wheel_ids"],2]).clamp(min=0)
    impact_speed = torch.maximum(downward_speed,state["previous_downward_speed"])
    force_cost,speed_cost,touchdown = landing_impact_cost(forces,support,state["previous_support"],impact_speed)
    state.update(step=env.common_step_counter,force_cost=force_cost,speed_cost=speed_cost,touchdown=touchdown,
                 previous_support=support.clone(),previous_downward_speed=downward_speed.clone())
    return state


def support_landing_force_cost(env,terrain_sensor_cfg,contact_sensor_cfg,force_threshold=260.0,
        force_scale=350.0,terrain_threshold=0.045,terrain_scale=0.025):
    """Only a high-force, high-speed touchdown; no steady-load collision cost."""
    return _landing_contact(env)["force_cost"]


def support_landing_speed_cost(env,sensor_cfg,asset_cfg=None,speed_threshold=0.45):
    return _landing_contact(env)["speed_cost"]


def reset_landing_contact(env,ids):
    state = getattr(env,"_teacher_landing_contact",None)
    if state is not None:
        state["previous_support"][ids] = False
        state["previous_downward_speed"][ids] = 0


def platform_vertical_cost(env, asset_cfg=None):
    kwargs = {} if asset_cfg is None else {"asset_cfg":asset_cfg}
    return old_rewards().lin_vel_z_l2(env, **kwargs) * relaxation(env,"vertical_velocity")


def platform_orientation_cost(env, asset_cfg=None):
    gravity = env.scene[asset_cfg.name if asset_cfg else "robot"].data.projected_gravity_b
    # Sagittal pitch component is relieved; lateral roll component stays full.
    return gravity[:,1].square()+gravity[:,0].square()*relaxation(env,"pitch_orientation")


def platform_angular_cost(env, asset_cfg=None):
    angular = env.scene[asset_cfg.name if asset_cfg else "robot"].data.root_ang_vel_b
    return angular[:,0].square()+angular[:,1].square()*relaxation(env,"pitch_rate")


def platform_base_height_cost(env, target_height, asset_cfg=None, sensor_cfg=None):
    return old_rewards().base_height_l2(env,target_height,asset_cfg,sensor_cfg)*relaxation(env,"base_height")


def platform_action_rate_cost(env):
    delta = (env.action_manager.action-env.action_manager.prev_action).square()
    # Wheel actions retain their original regularity and torque limits.
    return (delta[:,:12].sum(-1)*relaxation(env,"leg_action_rate")+delta[:,12:].sum(-1)) * old_rewards().get_gait_level_tensor(env)


def platform_joint_position_cost(env, command_name, asset_cfg, stand_still_scale,
                                 velocity_threshold, command_threshold):
    robot = env.scene[asset_cfg.name]
    ids = asset_cfg.joint_ids
    selected_names = robot.joint_names[ids] if isinstance(ids,slice) else [robot.joint_names[index] for index in ids]
    error = (robot.data.joint_pos[:,ids]-robot.data.default_joint_pos[:,ids]).square()
    front = relaxation(env,"front_hip_pitch")
    rear = relaxation(env,"rear_hip_pitch")
    multipliers = []
    for name in selected_names:
        if name in ("fl_hipy_joint","fr_hipy_joint"):
            multipliers.append(front)
        elif name in ("hl_hipy_joint","hr_hipy_joint"):
            multipliers.append(rear)
        else:
            multipliers.append(torch.ones_like(front))
    # Scale squared deviations quadratically to multiply each selected joint's
    # contribution to the original L2 norm by the requested relief factor.
    value = (error*torch.stack(multipliers,-1).square()).sum(-1).sqrt()
    command = env.command_manager.get_command(command_name).norm(dim=1)
    moving = (command > command_threshold) | (robot.data.root_lin_vel_b[:,:2].norm(dim=1) > velocity_threshold)
    return torch.where(moving,value,stand_still_scale*value)


def platform_power_cost(env, asset_cfg=None):
    kwargs = {} if asset_cfg is None else {"asset_cfg":asset_cfg}
    return old_rewards().joint_power(env,**kwargs)*relaxation(env,"leg_power")


def platform_symmetry_cost(env, asset_cfg, mirror_joints):
    context = local_context(env)
    command = context["command"]
    straight = (command[:,1].abs()<0.1)&(command[:,2].abs()<0.15)
    homogeneous = (context["under"] == context["under"][:,:1]).all(-1)&~context["transition"]
    return old_rewards().joint_mirror(env,asset_cfg,mirror_joints)*relaxation(env,"leg_symmetry")*straight*homogeneous


def local_action_mirror_cost(env,action_term_name,mirror_joint_names):
    context = local_context(env)
    command = context["command"]
    gate = ((command[:,1].abs()<0.1)&(command[:,2].abs()<0.15)&~context["transition"])
    return old_rewards().action_term_mirror(env,action_term_name,mirror_joint_names)*gate


def platform_foot_clearance_cost(env, command_name, terrain_sensor_cfg, asset_cfg,
        allowed_clearance=0.22, clearance_scale=0.08, command_threshold=0.12,
        terrain_threshold=0.04, terrain_scale=0.02):
    kwargs = dict(command_name=command_name,terrain_sensor_cfg=terrain_sensor_cfg,
        asset_cfg=asset_cfg,clearance_scale=clearance_scale,command_threshold=command_threshold,
        terrain_threshold=terrain_threshold,terrain_scale=terrain_scale)
    context = local_context(env)
    wheels = context["wheels"]
    surface,known = nearest_surface(wheels,env.scene.sensors[terrain_sensor_cfg.name].data.ray_hits_w)
    limit = torch.where(platform_update(env)["sequence"].relax,0.95,allowed_clearance)
    excess = ((wheels[...,2]-surface-limit[:,None]).clamp(min=0)/clearance_scale).square().clamp(max=4)
    # Rough terrain has a separate local-rock-relative clearance loss.
    scope = (context["under"] != ROUGH)&known
    return (excess*scope).sum(-1)/scope.sum(-1).clamp(min=1)


def platform_wheel_symmetry_cost(env, terrain_sensor_cfg, asset_cfg,
        pair_indices=((0,1),(2,3),(0,3),(1,2)), diff_tolerance=0.08, diff_scale=0.10,
        terrain_threshold=0.04, terrain_scale=0.02):
    context = local_context(env)
    wheels = context["wheels"]
    surface,known = nearest_surface(wheels,env.scene.sensors[terrain_sensor_cfg.name].data.ray_hits_w)
    clearance = wheels[...,2]-surface
    costs = []
    for left,right in ((0,1),(2,3)):
        same = (context["under"][:,left] == context["under"][:,right])&known[:,left]&known[:,right]
        costs.append(((clearance[:,left]-clearance[:,right]).abs()-diff_tolerance).clamp(min=0).square()/diff_scale**2*same)
    return torch.stack(costs,-1).mean(-1)*relaxation(env,"leg_symmetry")
