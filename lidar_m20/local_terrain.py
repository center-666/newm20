"""Training-only terrain labels at each wheel and its commanded contact horizon.

Visibility one metre away is a preview label, not an actionable stair gate.
No label is added to the Actor/Critic input or used to select an action model.
"""
from __future__ import annotations

import torch

from spec import LOCAL_TERRAIN,TRANSITION_LAYOUTS,column_names

FLAT,ROUGH,SLOPE,STAIR,PLATFORM = range(5)
FAMILY_NAMES = ("flat","rough","slope","stair","platform")
MODE_NAMES = ("stand","forward","reverse","lateral","turn","combined")


def family_code(name):
    if "platform" in name:return PLATFORM
    if "stairs" in name:return STAIR
    if "rough" in name:return ROUGH
    if "slope" in name:return SLOPE
    return FLAT


def labels_at(local_points,names,columns,configs):
    """Actual support-region labels, independent of the observed ray majority."""
    result = torch.zeros(local_points.shape[:-1],dtype=torch.long,device=local_points.device)
    for column,name in enumerate(names):
        mask = columns == column
        if not mask.any():continue
        points = local_points[mask]
        cfg = configs[name]
        if name in TRANSITION_LAYOUTS:
            s = points[...,cfg.axis]
            left,right = cfg.pair
            label = torch.where(s < cfg.boundary_m,family_code(left),family_code(right))
            if "stairs" in right:
                label = torch.where(s >= cfg.boundary_m+cfg.steps*cfg.tread_m,FLAT,label)
            result[mask] = label
        else:
            label = torch.full(points.shape[:-1],family_code(name),device=points.device,dtype=torch.long)
            if "stairs" in name:
                radial = points[...,:2].abs().amax(-1)
                half = float(getattr(cfg,"approach_platform_width",getattr(cfg,"platform_width",2.0)))/2
                if "high_platform" in name:
                    high_side = radial >= half if "stairs_up" in name else radial < half
                    label = torch.where(high_side,PLATFORM,FLAT)
                elif "single_stairs" in name:
                    label = torch.where((radial-half).abs() <= LOCAL_TERRAIN["engagement_m"],STAIR,FLAT)
                else:
                    label = torch.where(radial <= half,FLAT,label)
            result[mask] = label
    return result


def command_motion(command,heading,wheel_positions,root_positions):
    """Body command translated to world wheel motion, including yaw sweeps."""
    c,s = heading.cos(),heading.sin()
    planar = torch.stack((c*command[:,0]-s*command[:,1],s*command[:,0]+c*command[:,1]),-1)
    relative = wheel_positions[...,:2]-root_positions[:,None,:2]
    rotation = command[:,2,None,None]*torch.stack((-relative[...,1],relative[...,0]),-1)
    wheel_velocity = planar[:,None,:]+rotation
    speed = wheel_velocity.norm(dim=-1)
    direction = wheel_velocity/speed.clamp(min=1e-6)[...,None]
    return planar,wheel_velocity,direction,speed


def command_modes(command):
    speed = command[:,:2].norm(dim=-1)
    turn = command[:,2].abs() > 0.15
    mode = torch.full_like(speed,5,dtype=torch.long)
    mode = torch.where((command[:,0] > 0.12)&(command[:,1].abs()<=0.10)&~turn,1,mode)
    mode = torch.where((command[:,0] < -0.12)&(command[:,1].abs()<=0.10)&~turn,2,mode)
    mode = torch.where((command[:,0].abs()<=0.10)&(command[:,1].abs()>0.12)&~turn,3,mode)
    mode = torch.where((speed<=0.10)&turn,4,mode)
    return torch.where((speed<=0.10)&~turn,0,mode)


def local_context(env):
    cache = getattr(env,"_teacher_local_context",None)
    if cache is not None and cache["step"] == env.common_step_counter:return cache
    robot = env.scene["robot"]
    names = ("fl_wheel","fr_wheel","hl_wheel","hr_wheel")
    if cache is None:
        ids,found = robot.find_bodies(list(names),preserve_order=True)
        if tuple(found) != names:raise RuntimeError("Local terrain requires FL/FR/HL/HR ordering")
        gen = env.scene.terrain.cfg.terrain_generator
        cache = dict(ids=ids,names=column_names({k:v.proportion for k,v in gen.sub_terrains.items()},gen.num_cols))
    terrain = env.scene.terrain
    gen = terrain.cfg.terrain_generator
    wheels = robot.data.body_pos_w[:,cache["ids"],:]
    command = env.command_manager.get_command("base_velocity")
    heading = robot.data.heading_w
    planar,velocity,direction,speed = command_motion(command,heading,wheels,robot.data.root_pos_w)
    local = wheels-terrain.env_origins[:,None,:]
    under = labels_at(local,cache["names"],terrain.terrain_types,gen.sub_terrains)
    near_points = local.clone();near_points[...,:2] += direction*LOCAL_TERRAIN["engagement_m"]
    near = labels_at(near_points,cache["names"],terrain.terrain_types,gen.sub_terrains)
    preview_points = local.clone();preview_points[...,:2] += direction*LOCAL_TERRAIN["preview_m"]
    preview = labels_at(preview_points,cache["names"],terrain.terrain_types,gen.sub_terrains)
    moving = speed > 0.03
    stair = ((under == STAIR)|(near == STAIR))&moving
    high = ((under == PLATFORM)|(near == PLATFORM))&moving
    # Rear wheels can still be on gravel while front wheels begin a stair.
    rough = (under == ROUGH)&~stair&~high
    transition = (under != near).any(-1)|(under != under[:,:1]).any(-1)
    preview_only = (preview != under).any(-1)&~transition
    ascending = torch.zeros(env.num_envs,dtype=torch.bool,device=env.device)
    for column,name in enumerate(cache["names"]):
        column_mask = terrain.terrain_types == column
        if name in TRANSITION_LAYOUTS:
            cfg = gen.sub_terrains[name]
            target = cfg.pair[1]
            if "stairs" not in target and "platform" not in target:continue
            sign = -1.0 if target == "stairs_down" else 1.0
            rise = velocity[...,cfg.axis]*sign > 0.03
        elif "stairs" in name:
            axis = local[...,:2].abs().argmax(-1)
            outward = torch.where(local[...,:2].gather(-1,axis[...,None]).squeeze(-1)>=0,1.0,-1.0)
            rise = velocity.gather(-1,axis[...,None]).squeeze(-1)*outward*(1 if "stairs_up" in name else -1) > 0.03
        else:continue
        ascending |= column_mask & ((stair|high)&rise).any(-1)
    cache.update(step=env.common_step_counter,command=command,modes=command_modes(command),
        wheels=wheels,world_command=planar,wheel_velocity=velocity,wheel_direction=direction,wheel_speed=speed,
        under=under,near=near,preview=preview,stair_wheels=stair,platform_wheels=high,rough_wheels=rough,
        transition=transition,preview_only=preview_only,ascending=ascending)
    env._teacher_local_context = cache
    return cache


def reset_local_context(env,ids):
    # Values are recomputed at the next control step after terrain/root reset.
    cache = getattr(env,"_teacher_local_context",None)
    if cache is not None:cache["step"] = -1
