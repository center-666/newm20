"""Keep rough-ground adaptation distinct from stair/high-platform lifting.

Only ground-truth rough columns receive these losses. The policy receives no
terrain ID; it must learn the distinction from the same perfect height map.
Small clearance adjustments needed to clear a nearby rock remain unpenalized.
"""
from __future__ import annotations

import torch

from spec import ROUGH_GUARD as CFG, column_names
from local_terrain import local_context


def rough_behavior_cost(wheels,hits,support,enabled,air_time,dt):
    wheel_scope = enabled[:,None].expand(wheels.shape[:2]) if enabled.ndim == 1 else enabled
    valid = torch.isfinite(hits).all(-1)
    hits = torch.nan_to_num(hits)
    distance = (wheels[:,:,None,:2]-hits[:,None,:,:2]).square().sum(-1)
    nearby = (distance <= CFG["nearby_surface_radius_m"]**2) & valid[:,None,:]
    highest = torch.where(nearby,hits[:,None,:,2],-torch.inf).amax(-1)
    known = nearby.any(-1)
    # Wheel-bottom clearance is relative to local surrounding collision
    # geometry. Climbing onto a 12 cm rock is not a 12 cm false stair lift.
    clearance = wheels[:,:,2]-0.09-highest
    excess = ((clearance-CFG["extra_clearance_m"]).clamp(min=0)/CFG["clearance_scale_m"])
    excess = torch.where(known & wheel_scope,excess,0.0)
    high_lift = excess.square().clamp(max=2.0).sum(-1)/wheel_scope.sum(-1).clamp(min=1)
    lifted = (clearance > CFG["extra_clearance_m"]) & known & wheel_scope
    airborne = ~support.any(-1) & known.all(-1) & wheel_scope.all(-1)
    air_time = torch.where(airborne,air_time+dt,0.0)
    # Brief loss of contact on uneven stones remains possible. A sustained
    # all-wheel jump is penalized on rough ground, not encouraged by progress.
    jump = ((air_time-CFG["all_airborne_grace_s"]).clamp(min=0)/0.20).clamp(max=1.0)
    return high_lift,jump,dict(clearance=clearance,known=known,lifted=lifted,airborne=airborne,air_time=air_time)


def rough_update(env,terrain_sensor_cfg,contact_sensor_cfg,wheel_asset_cfg):
    state = getattr(env,"_teacher_rough_guard",None)
    if state is None:
        generator = env.scene.terrain.cfg.terrain_generator
        names = column_names({name:cfg.proportion for name,cfg in generator.sub_terrains.items()},generator.num_cols)
        state = {"step":-1,"names":names,
            "rough_columns":torch.tensor(["rough" in name for name in names],device=env.device),
            "air_time":torch.zeros(env.num_envs,device=env.device),
            "lift_latched":torch.zeros((env.num_envs,4),dtype=torch.bool,device=env.device),
            "counts":torch.zeros((env.num_envs,5),device=env.device),"totals":{}}
        env._teacher_rough_guard = state
    if state["step"] == env.common_step_counter:
        return state
    enabled = local_context(env)["rough_wheels"]
    robot = env.scene[wheel_asset_cfg.name]
    wheels = robot.data.body_pos_w[:,wheel_asset_cfg.body_ids,:]
    hits = env.scene.sensors[terrain_sensor_cfg.name].data.ray_hits_w
    support = env.scene.sensors[contact_sensor_cfg.name].data.net_forces_w[:,contact_sensor_cfg.body_ids,2] >= 12.0
    high_lift,jump,debug = rough_behavior_cost(wheels,hits,support,enabled,state["air_time"],env.step_dt)
    onset = debug["lifted"] & ~state["lift_latched"]
    state["lift_latched"] |= debug["lifted"]
    state["lift_latched"] &= (debug["clearance"] > CFG["rearm_clearance_m"]) & enabled & debug["known"]
    state["air_time"] = debug["air_time"]
    values = (enabled.any(-1).float(),debug["lifted"].float().sum(-1),onset.float().sum(-1),
              debug["airborne"].float(),jump)
    state["counts"] += torch.stack(values,-1)
    state.update(step=env.common_step_counter,high_lift=high_lift,jump=jump)
    return state


def rough_high_lift_cost(env,terrain_sensor_cfg,contact_sensor_cfg,wheel_asset_cfg):
    return rough_update(env,terrain_sensor_cfg,contact_sensor_cfg,wheel_asset_cfg)["high_lift"]


def rough_jump_cost(env,terrain_sensor_cfg,contact_sensor_cfg,wheel_asset_cfg):
    return rough_update(env,terrain_sensor_cfg,contact_sensor_cfg,wheel_asset_cfg)["jump"]


def flush_rough_metrics(env,ids,columns):
    state = getattr(env,"_teacher_rough_guard",None)
    if state is None:
        return
    values = torch.cat((columns[ids,None].float(),state["counts"][ids]),-1).cpu().tolist()
    for column,steps,lifted,events,airborne,jump in values:
        if not steps:
            continue
        name = state["names"][int(column)]
        for group in ("all",name):
            totals = state["totals"].setdefault(group,[0.0]*5)
            for index,value in enumerate((steps,lifted,events,airborne,jump)):
                totals[index] += value
    state["counts"][ids] = 0
    state["air_time"][ids] = 0
    state["lift_latched"][ids] = False


def rough_report(env):
    state = getattr(env,"_teacher_rough_guard",None)
    if state is None:
        return {}
    return {group:dict(control_steps=steps,excess_lift_events=events,
        excess_lift_wheel_fraction=lifted/(4*steps) if steps else None,
        all_airborne_fraction=airborne/steps if steps else None,
        sustained_jump_cost_mean=jump/steps if steps else None)
        for group,(steps,lifted,events,airborne,jump) in state["totals"].items()}
