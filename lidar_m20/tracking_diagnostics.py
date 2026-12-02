"""Pooled command/mixed-terrain metrics and tracking-first curriculum."""
from __future__ import annotations

import torch

from command_geometry import heading_error,tracking_components
from local_terrain import local_context,MODE_NAMES,reset_local_context

REGIONS = ("interior","preview_only","transition")
FIELDS = ("samples","vx_error_sq","vy_error_sq","yaw_error_sq","off_command_speed",
          "ascent_samples","ascent_heading_abs","ascent_heading_over_5deg","uncommanded_yaw")


def tracking_update(env):
    state = getattr(env,"_teacher_tracking",None)
    if state is None:
        state = dict(step=-1,counts=torch.zeros((env.num_envs,len(MODE_NAMES),len(REGIONS),len(FIELDS)),device=env.device),
            totals={},transition_seen=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device),
            transition_completed=torch.zeros(env.num_envs,dtype=torch.bool,device=env.device))
        env._teacher_tracking = state
    if state["step"] == env.common_step_counter:return state
    context = local_context(env)
    command = context["command"]
    robot = env.scene["robot"].data
    error = robot.root_lin_vel_b[:,:2]-command[:,:2]
    yaw_error = robot.root_ang_vel_b[:,2]-command[:,2]
    angle = heading_error(env).abs()
    _,_,_,detour = tracking_components(command,robot.root_lin_vel_b)
    ascent = context["ascending"].float()
    values = torch.stack((torch.ones_like(angle),error[:,0].square(),error[:,1].square(),yaw_error.square(),detour,
        ascent,angle*ascent,(angle>0.0872665).float()*ascent,
        (yaw_error.abs()>0.25).float()*ascent),-1)
    region = torch.where(context["transition"],2,torch.where(context["preview_only"],1,0))
    state["counts"][torch.arange(env.num_envs,device=env.device),context["modes"],region] += values
    state["transition_seen"] |= context["transition"]
    # Crossing is a diagnostic, not a forced destination in a velocity task.
    state["transition_completed"] |= state["transition_seen"]&~context["transition"]&~context["preview_only"]
    state["step"] = env.common_step_counter
    return state


def flush_tracking_metrics(env,ids):
    state = getattr(env,"_teacher_tracking",None)
    if state is None:return
    pooled = state["counts"][ids].sum(0).cpu().tolist()
    for mode,regions in enumerate(pooled):
        for region,counts in enumerate(regions):
            if not counts[0]:continue
            key = f"{MODE_NAMES[mode]}/{REGIONS[region]}"
            total = state["totals"].setdefault(key,[0.0]*len(FIELDS))
            for i,value in enumerate(counts):total[i] += value
    state["counts"][ids] = 0
    state["transition_seen"][ids] = False
    state["transition_completed"][ids] = False
    state["step"] = -1
    reset_local_context(env,ids)
    acceleration = getattr(env,"_teacher_yaw_acceleration",None)
    if acceleration is not None:
        acceleration["previous"][ids] = 0
        acceleration["value"][ids] = 0


def tracking_report(env):
    state = getattr(env,"_teacher_tracking",None)
    if state is None:return {}
    result = {}
    for key,values in state["totals"].items():
        n,x,y,yaw,detour,up,angle,over5,spin = values
        result[key] = dict(control_samples=n,vx_rmse=(x/n)**0.5,vy_rmse=(y/n)**0.5,
            yaw_rate_rmse=(yaw/n)**0.5,off_command_speed_mean=detour/n,ascent_samples=up,
            ascent_heading_error_deg=angle/up*180/3.141592653589793 if up else None,
            ascent_heading_over_5deg_fraction=over5/up if up else None,
            uncommanded_ascent_yaw_fraction=spin/up if up else None)
    return result


def tracking_curriculum(env,env_ids):
    """Twenty eligible episodes at each row; no global-forward distance test."""
    ids = torch.as_tensor(env_ids,device=env.device,dtype=torch.long)
    terrain = env.scene.terrain
    state = getattr(env,"_teacher_tracking",None)
    if state is None or ids.numel()==0:return terrain.terrain_levels.float().mean()
    summed = state["counts"][ids].sum((1,2))
    samples = summed[:,0].clamp(min=1)
    xy = (summed[:,1:3].sum(-1)/samples).sqrt()
    yaw = (summed[:,3]/samples).sqrt()
    ascent_n = summed[:,5]
    head_ok = (ascent_n < 1)|(summed[:,6]/ascent_n.clamp(min=1)<0.0872665)
    clean = ~env.termination_manager.terminated[ids]
    ledger_runtime = getattr(env,"_teacher_riser_runtime",None)
    requested_crossing = torch.zeros_like(clean)
    physically_passed = torch.ones_like(clean)
    if ledger_runtime is not None:
        ledger = ledger_runtime["ledger"]
        requested_crossing = ledger.encountered[ids].any((1,2))
        physically_passed = ledger.crossed[ids].any(-1).all(-1)&~ledger.collided[ids].any((1,2))
    platform_runtime = getattr(env,"_teacher_platform_runtime",None)
    if platform_runtime is not None:
        seq = platform_runtime["sequence"]
        attempted = seq.attempts[ids]>0
        requested_crossing |= attempted
        physically_passed &= ~attempted|(seq.stage[ids]==4)
    # Maneuver-only episodes do not promote a staircase they never crossed.
    context = local_context(env)
    columns = context["names"]
    challenging = torch.tensor(["stairs" in name or "platform" in name for name in columns],device=env.device)[terrain.terrain_types[ids]]
    eligible = (samples>=50)&(~challenging|requested_crossing)
    good = (xy<0.18)&(yaw<0.25)&head_ok&clean&(~requested_crossing|physically_passed)
    history = getattr(env,"_teacher_curriculum",None)
    if history is None:
        history = dict(total=torch.zeros(env.num_envs,device=env.device),success=torch.zeros(env.num_envs,device=env.device))
        env._teacher_curriculum = history
    history["total"][ids] += eligible.float()
    history["success"][ids] += (good&eligible).float()
    ready = history["total"][ids]>=20
    rate = history["success"][ids]/history["total"][ids].clamp(min=1)
    up = ready&(rate>=0.8)
    down = ready&(rate<0.3)
    # Isaac's update_env_origins randomly wraps max-level overflow. Retain the
    # mastered top row instead of silently returning it to a random low row.
    up &= terrain.terrain_levels[ids] < terrain.cfg.terrain_generator.num_rows-1
    down &= terrain.terrain_levels[ids] > 0
    terrain.update_env_origins(ids,up,down)
    reset_ids = ids[ready]
    history["total"][reset_ids] = 0
    history["success"][reset_ids] = 0
    return terrain.terrain_levels.float().mean()
