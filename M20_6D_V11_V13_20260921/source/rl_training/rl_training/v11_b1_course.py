"""Static first-tread geometries and episode-only B1 curriculum transitions.

Actor receives the existing ray-derived 6D. Curriculum ground truth never
enters observations. Difficulty changes teleport only during normal resets.
"""
import numpy as np
import torch
import trimesh


def height_for_row(row, rows, limits):
    return limits[0]+(limits[1]-limits[0])*row/max(1,rows-1)


def mesh(difficulty,cfg):
    rows=int(cfg.curriculum_rows)
    row=min(rows-1,max(0,int(float(difficulty)*rows)))
    h=height_for_row(row,rows,cfg.step_height_range)
    sx,sy=cfg.size
    faces=[cfg.face_x]+[cfg.face_x+cfg.first_width+(i-1)*cfg.step_width for i in range(1,cfg.steps)]
    if faces[-1]+cfg.step_width+.8>=sx:raise ValueError('Insufficient B1 recovery deck')
    ground=trimesh.creation.box((sx,sy,.20));ground.apply_translation((sx/2,sy/2,-.10))
    meshes=[ground]
    # Each overlapping slab adds exactly one riser; B2+ remain 30 cm apart.
    for i,face in enumerate(faces):
        box=trimesh.creation.box((sx-face,sy,h));box.apply_translation(((sx+face)/2,sy/2,(i+.5)*h));meshes.append(box)
    return meshes,np.array([cfg.face_x-cfg.origin_distance,sy/2,0.])


def cfg(env):return getattr(env.cfg,'b1_entry_course',None)


def enabled(env):
    c=cfg(env)
    return c is not None and c.enabled and bool(c.column_groups)


def state(env):
    s=getattr(env,'_b1_entry_course',None)
    if s is not None:return s
    c=cfg(env);n=env.num_envs;device=env.device;types=env.scene.terrain.terrain_types
    groups=torch.tensor(c.column_groups,device=device,dtype=types.dtype)
    mask=(types[:,None,None]==groups[None]).any((1,2))
    z=lambda:torch.zeros(n,device=device)
    b=lambda:torch.zeros(n,device=device,dtype=torch.bool)
    distribution=torch.tensor(c.initial_stage_distribution,device=device,dtype=torch.float)
    if distribution.numel()!=len(c.widths) or not torch.isfinite(distribution).all() or (distribution<0).any() or distribution.sum()<=0:
        raise ValueError('B1 initial-stage distribution must match widths and have positive mass')
    initial_stage=torch.zeros(n,device=device,dtype=torch.long)
    reserved_ids=mask.nonzero(as_tuple=False).flatten()
    if reserved_ids.numel():
        position=(torch.arange(reserved_ids.numel(),device=device,dtype=torch.float)+.5)/reserved_ids.numel()
        initial_stage[reserved_ids]=torch.searchsorted(
            (distribution/distribution.sum()).cumsum(0),position,right=False,
        ).clamp_max(len(c.widths)-1)
    stages=len(c.widths)
    s=dict(reserved=mask,stage=initial_stage,
        lane=torch.arange(n,device=device)%groups.shape[1],groups=groups,
        episodes=torch.zeros(n,device=device,dtype=torch.long),wins=z(),
        B1=b(),B2=b(),premature_B2=b(),b1_count=torch.zeros(n,2,device=device,dtype=torch.long),
        b2_count=torch.zeros(n,2,device=device,dtype=torch.long),
        samples=z(),speed_error=z(),speed_ratio=z(),steps=z(),last_step=torch.full((n,),-1,device=device,dtype=torch.long),
        chain_error=z(),chain_ratio=z(),chain_samples=z(),
        owned_chain=b(),owned_B1=b(),follower_lift=b(),follower_landing=b(),
        follower_B1=b(),follower_B2=b(),follower_other=b(),repeat_count=z(),over_two_count=z(),
        after_samples=z(),after_error=z(),after_ratio=z(),
        stage_completed=torch.zeros(stages,device=device),
        stage_owner_B1=torch.zeros(stages,device=device),
        stage_follower_lift=torch.zeros(stages,device=device),
        stage_follower_landing=torch.zeros(stages,device=device),
        stage_follower_B1=torch.zeros(stages,device=device),
        stage_follower_B2=torch.zeros(stages,device=device),
        stage_follower_other=torch.zeros(stages,device=device),
        stage_repeat_count=torch.zeros(stages,device=device),
        stage_over_two_count=torch.zeros(stages,device=device),
        stage_chain_success=torch.zeros(stages,device=device),
        height_cursor=torch.zeros(stages,device=device,dtype=torch.long),
        episode_height=torch.zeros(n,device=device,dtype=torch.long),
        stage_height_completed=torch.zeros((stages,11),device=device),
        stage_height_owner_B1=torch.zeros((stages,11),device=device),
        stage_height_chain_success=torch.zeros((stages,11),device=device),
        completed_total=z(),success_total=z())
    env._b1_entry_course=s
    return s


def reserved(env):
    if not enabled(env):return torch.zeros_like(env.scene.terrain.terrain_types,dtype=torch.bool)
    return state(env)['reserved']


def update_evidence(s,ids,contact1,contact2,velocity,command,dt,confirmation):
    """Require chronological physical B1 then B2 support and actual forward motion."""
    previous=s['B1'][ids].clone()
    n1=torch.where(contact1,s['b1_count'][ids]+1,0)
    n2=torch.where(contact2&previous[:,None],s['b2_count'][ids]+1,0)
    s['b1_count'][ids]=n1;s['b2_count'][ids]=n2
    first=(n1*dt>=confirmation).any(1)
    s['premature_B2'][ids]|=contact2.any(1)&~previous&~first
    s['B1'][ids]|=first
    newly_second=(n2*dt>=confirmation).any(1)&~s['B2'][ids]
    moving=command>.05
    collect=moving&~s['B2'][ids]
    s['samples'][ids]+=collect.float()
    s['speed_error'][ids]+=torch.where(collect,(velocity-command).abs(),0.)
    s['speed_ratio'][ids]+=torch.where(collect,velocity/command.clamp_min(.05),0.)
    for target,source in [('chain_error','speed_error'),('chain_ratio','speed_ratio'),('chain_samples','samples')]:
        s[target][ids]=torch.where(newly_second,s[source][ids],s[target][ids])
    s['B2'][ids]|=newly_second


def update(env,ids):
    if not enabled(env):return
    s=state(env);c=cfg(env);ids=ids[s['reserved'][ids]]
    step=int(env.common_step_counter);ids=ids[s['last_step'][ids]!=step]
    if not ids.numel():return
    robot=env.scene['robot'];sensor=env.scene.sensors['contact_forces']
    if 'wheels' not in s:
        s['wheels']=[];s['contacts']=[]
        for name in ['fl_wheel','fr_wheel']:
            i,names=robot.find_bodies(name);j,cn=sensor.find_bodies(name)
            if names!=[name] or cn!=[name]:raise RuntimeError('B1 course wheel mapping')
            s['wheels'].append(i[0]);s['contacts'].append(j[0])
    wheel=robot.data.body_pos_w[ids][:,s['wheels']]-env.scene.env_origins[ids,None,:]
    force=sensor.data.net_forces_w[ids][:,s['contacts']]
    loaded=(force[...,2]>5.)&(force[...,2]>.5*force.norm(dim=-1))
    widths=torch.tensor(c.widths,device=env.device)[s['stage'][ids]]
    h=height_for_row(env.scene.terrain.terrain_levels[ids].float(),env.scene.terrain.cfg.terrain_generator.num_rows,c.step_height_range)
    face=c.origin_distance;radius=float(env.cfg.v11_perception.wheel_radius);margin=radius+float(env.cfg.v11_perception.front_margin)
    bottom=wheel[...,2]-radius
    common=loaded&(wheel[...,1].abs()<.6)&torch.isfinite(wheel).all(-1)
    on1=common&(wheel[...,0]>=face+margin)&(wheel[...,0]<=face+widths[:,None]-margin)&((bottom-h[:,None]).abs()<=.04)
    on2=common&(wheel[...,0]>=face+widths[:,None]+margin)&(wheel[...,0]<=face+widths[:,None]+c.step_width-margin)&((bottom-2*h[:,None]).abs()<=.04)
    command=env.command_manager.get_command('base_velocity')[ids,0]
    update_evidence(s,ids,on1,on2,robot.data.root_lin_vel_w[ids,0],command,float(env.step_dt),c.confirmation_s)
    stride = getattr(env, '_v11_stride', None)
    if stride is not None:
        s['owned_chain'][ids] |= stride['second_event'][ids]
        s['owned_B1'][ids] |= stride['owner_B1_seen'][ids]
        s['follower_lift'][ids] |= stride['follower_lift_seen'][ids]
        s['follower_landing'][ids] |= stride['follower_landing_seen'][ids]
        s['follower_B1'][ids] |= stride['follower_B1_seen'][ids]
        s['follower_B2'][ids] |= stride['follower_B2_seen'][ids]
        s['follower_other'][ids] |= stride['follower_other_seen'][ids]
        s['repeat_count'][ids] += stride['repeat'][ids].float()
        s['over_two_count'][ids] += stride['over_two_count'][ids].float()
        moving = s['owned_chain'][ids] & (command > .05)
        speed = robot.data.root_lin_vel_w[ids, 0]
        s['after_samples'][ids] += moving
        s['after_error'][ids] += torch.where(moving, (speed-command).abs(), 0.)
        s['after_ratio'][ids] += torch.where(moving, speed/command.clamp_min(.05), 0.)
    s['steps'][ids]+=1;s['last_step'][ids]=step


def advance_stage(stage,episodes,wins,success,window,promote,demote,last_stage):
    episodes=episodes+1;wins=wins+success.float();ready=episodes>=window
    rate=wins/episodes.clamp_min(1)
    up=ready&(stage<last_stage)&(rate>=promote);down=ready&(stage>0)&(rate<=demote)
    new=(stage+up.long()-down.long()).clamp(0,last_stage)
    return new,torch.where(ready,0,episodes),torch.where(ready,0.,wins)


def curriculum(env,ids):
    if not enabled(env):return
    s=state(env);c=cfg(env);ids=ids[s['reserved'][ids]]
    if not ids.numel():return
    # Sample only completed, fully observed episodes. Random RSL initial
    # episode ages and manual resets do not count toward curriculum success.
    ended=(env.termination_manager.terminated[ids]|env.termination_manager.time_outs[ids])
    full=(s['steps'][ids]==env.episode_length_buf[ids])&(s['steps'][ids]>0)
    ids=ids[ended&full]
    if not ids.numel():return
    count=s['chain_samples'][ids];speed_ok=(count*env.step_dt>=c.min_tracking_seconds)
    speed_ok &= (s['chain_error'][ids]/count.clamp_min(1)<=c.speed_error_mps)&(s['chain_ratio'][ids]/count.clamp_min(1)>=c.speed_ratio_min)
    stage_before=s['stage'][ids].clone()
    warmup_success=s['owned_B1'][ids]&~env.termination_manager.terminated[ids]
    narrow_success=s['owned_chain'][ids]&speed_ok&~env.termination_manager.terminated[ids]
    success=torch.where(stage_before==0,warmup_success,narrow_success)
    if getattr(env, '_v11_stride', None) is not None:
        samples = s['after_samples'][ids]
        moving = samples*env.step_dt >= c.min_tracking_seconds
        moving &= s['after_error'][ids]/samples.clamp_min(1) <= c.speed_error_mps
        moving &= s['after_ratio'][ids]/samples.clamp_min(1) >= c.speed_ratio_min
        narrow_success=s['owned_chain'][ids]&moving&~env.termination_manager.terminated[ids]
        success=torch.where(stage_before==0,warmup_success,narrow_success)
    for stage_index in range(len(c.widths)):
        selected=stage_before==stage_index
        row=s['episode_height'][ids].clamp(0,s['stage_height_completed'].shape[1]-1)
        rows=selected.nonzero(as_tuple=False).flatten()
        if rows.numel():
            r=row[rows]
            s['stage_height_completed'][stage_index].scatter_add_(
                0,r,torch.ones_like(r,dtype=torch.float))
            s['stage_height_owner_B1'][stage_index].scatter_add_(
                0,r,s['owned_B1'][ids[rows]].float())
            s['stage_height_chain_success'][stage_index].scatter_add_(
                0,r,narrow_success[rows].float())
        s['stage_completed'][stage_index]+=selected.float().sum()
        s['stage_owner_B1'][stage_index]+=(selected&s['owned_B1'][ids]).float().sum()
        s['stage_follower_lift'][stage_index]+=(selected&s['follower_lift'][ids]).float().sum()
        s['stage_follower_landing'][stage_index]+=(selected&s['follower_landing'][ids]).float().sum()
        s['stage_follower_B1'][stage_index]+=(selected&s['follower_B1'][ids]).float().sum()
        s['stage_follower_B2'][stage_index]+=(selected&s['follower_B2'][ids]).float().sum()
        s['stage_follower_other'][stage_index]+=(selected&s['follower_other'][ids]).float().sum()
        s['stage_repeat_count'][stage_index]+=(selected.float()*s['repeat_count'][ids]).sum()
        s['stage_over_two_count'][stage_index]+=(selected.float()*s['over_two_count'][ids]).sum()
        s['stage_chain_success'][stage_index]+=(selected&narrow_success).float().sum()
    s['completed_total'][ids]+=1;s['success_total'][ids]+=success.float()
    promote=torch.where(stage_before==0,float(c.warmup_B1_promote_rate),float(c.narrow_chain_promote_rate))
    demote=torch.where(stage_before==0,0.,float(c.narrow_chain_demote_rate))
    stage,episodes,wins=advance_stage(s['stage'][ids],s['episodes'][ids],s['wins'][ids],success,
        c.episode_window,promote,demote,len(c.widths)-1)
    s['stage'][ids]=stage;s['episodes'][ids]=episodes;s['wins'][ids]=wins
    # No height change: narrow B1 at the same physical step height first.
    terrain=env.scene.terrain;terrain.terrain_types[ids]=s['groups'][stage,s['lane'][ids]]
    terrain.env_origins[ids]=terrain.terrain_origins[terrain.terrain_levels[ids],terrain.terrain_types[ids]]
    env.scene.env_origins[ids]=terrain.env_origins[ids]


def reset(env,ids,**kwargs):
    if not enabled(env):return
    s=state(env);c=cfg(env);ids=ids[s['reserved'][ids]]
    if not ids.numel():return
    terrain=env.scene.terrain
    terrain.terrain_types[ids]=s['groups'][s['stage'][ids],s['lane'][ids]]
    rows=int(terrain.cfg.terrain_generator.num_rows)
    for stage_index in range(len(c.widths)):
        selected=s['stage'][ids]==stage_index
        count=int(selected.sum())
        if not count:continue
        row=(s['height_cursor'][stage_index]+torch.arange(count,device=env.device))%rows
        s['height_cursor'][stage_index]=(s['height_cursor'][stage_index]+count)%rows
        terrain.terrain_levels[ids[selected]]=row
        s['episode_height'][ids[selected]]=row
    terrain.env_origins[ids]=terrain.terrain_origins[terrain.terrain_levels[ids],terrain.terrain_types[ids]]
    env.scene.env_origins[ids]=terrain.env_origins[ids]
    robot=env.scene['robot'];root=robot.data.default_root_state[ids].clone()
    count=ids.numel();distance=torch.empty(count,device=env.device).uniform_(*c.approach_range)
    lateral=torch.empty(count,device=env.device).uniform_(*c.lateral_range)
    yaw=torch.empty(count,device=env.device).uniform_(*c.yaw_range)
    root[:,:3]+=env.scene.env_origins[ids];root[:,0]+=c.origin_distance-distance;root[:,1]+=lateral
    root[:,3:7]=torch.stack((torch.cos(yaw/2),yaw*0,yaw*0,torch.sin(yaw/2)),1)
    # Existing joint/material/gain events still run; do not force a leg order.
    # Root starts at rest on the pad; the velocity COMMAND distribution is untouched.
    root[:,7:]=0.
    robot.write_root_pose_to_sim(root[:,:7],ids);robot.write_root_velocity_to_sim(root[:,7:],ids)
    for key in ('B1','B2','premature_B2','b1_count','b2_count','samples','speed_error','speed_ratio',
                'steps','chain_error','chain_ratio','chain_samples','owned_chain','after_samples','after_error','after_ratio'):s[key][ids]=0
    s['last_step'][ids]=-1


def end_of_deck(env):
    if not enabled(env):return torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    c=cfg(env);local=env.scene['robot'].data.root_pos_w-env.scene.env_origins
    length=env.scene.terrain.cfg.terrain_generator.size[0]-c.face_x+c.origin_distance
    return reserved(env)&(local[:,0]>length-.65)


def out_of_lane(env):
    if not enabled(env):return torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    local=env.scene['robot'].data.root_pos_w-env.scene.env_origins
    return reserved(env)&((local[:,1].abs()>1.2)|(local[:,0]<-.6))


def metrics(env):
    if not enabled(env):return {}
    s=state(env);c=cfg(env);mask=s['reserved'];den=mask.sum().clamp_min(1)
    out={'B1Course/active_envs':mask.sum().float(),'B1Course/completed_episodes':s['completed_total'].sum()}
    for i,width in enumerate(c.widths):
        m=mask&(s['stage']==i);out[f'B1Course/stage_{round(width*100)}cm/env_fraction']=m.sum()/den
        n=s['stage_completed'][i].clamp_min(1)
        prefix=f'B1Course/attribution_{round(width*100)}cm'
        out[prefix+'/completed_episodes']=s['stage_completed'][i]
        out[prefix+'/owner_B1_rate']=s['stage_owner_B1'][i]/n
        out[prefix+'/opposite_takeoff_rate']=s['stage_follower_lift'][i]/s['stage_owner_B1'][i].clamp_min(1)
        out[prefix+'/opposite_landing_rate']=s['stage_follower_landing'][i]/s['stage_follower_lift'][i].clamp_min(1)
        out[prefix+'/opposite_B1_rate']=s['stage_follower_B1'][i]/s['stage_owner_B1'][i].clamp_min(1)
        out[prefix+'/opposite_B2_rate']=s['stage_follower_B2'][i]/s['stage_owner_B1'][i].clamp_min(1)
        out[prefix+'/opposite_other_rate']=s['stage_follower_other'][i]/s['stage_owner_B1'][i].clamp_min(1)
        out[prefix+'/repeat_events_per_episode']=s['stage_repeat_count'][i]/n
        out[prefix+'/over_two_events_per_episode']=s['stage_over_two_count'][i]/n
        out[prefix+'/speed_qualified_chain_rate']=s['stage_chain_success'][i]/n
        for row in range(s['stage_height_completed'].shape[1]):
            height_n=s['stage_height_completed'][i,row].clamp_min(1)
            height_prefix=f'{prefix}/height_row_{row:02d}'
            out[height_prefix+'/completed_episodes']=s['stage_height_completed'][i,row]
            out[height_prefix+'/owner_B1_rate']=s['stage_height_owner_B1'][i,row]/height_n
            out[height_prefix+'/speed_qualified_chain_rate']=s['stage_height_chain_success'][i,row]/height_n
    narrow_den=s['stage_completed'][1:].sum().clamp_min(1)
    out['B1Course/narrow_40_30_speed_qualified_chain_rate']=s['stage_chain_success'][1:].sum()/narrow_den
    return out
