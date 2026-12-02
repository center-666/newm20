"""Task-local high-platform branches for the V11 mixed-terrain policy."""
from __future__ import annotations
import inspect
import torch
from . import v11_high_platform_core as core
from .v11_edge_geometry import abrupt_edge_mask
from .tasks.manager_based.locomotion.velocity.mdp.commands import UniformThresholdVelocityCommand


def mask(env):
    types=env.scene.terrain.terrain_types
    return types>=env.cfg.single_platform.first_column


def state(env):
    step=int(env.common_step_counter);s=getattr(env,'_single_platform',None)
    if s is not None and (s['step']==step).all():return s
    cfg=env.cfg.single_platform
    robot=env.scene['robot'];sensor=env.scene.sensors['contact_forces'];n=env.num_envs;device=env.device
    if s is None:
        ids=[];contacts=[]
        for name in ('fl_wheel','fr_wheel','hl_wheel','hr_wheel'):
            i,names=robot.find_bodies(name);j,cn=sensor.find_bodies(name)
            assert names==cn==[name],name
            ids.append(i[0]);contacts.append(j[0])
        leg_names=[f'{side}_{joint}_joint' for side in ('fl','fr','hl','hr') for joint in ('hipy','knee')]
        legs,names=robot.find_joints(leg_names,preserve_order=True);assert names==leg_names
        rear_hips,names=robot.find_bodies(['hl_hipy','hr_hipy'],preserve_order=True)
        assert names==['hl_hipy','hr_hipy']
        s=dict(ids=ids,contacts=contacts,legs=legs,step=torch.full((n,),-1,dtype=torch.long,device=device),
            rear_hips=rear_hips,transfer_age=torch.zeros(n,device=device),
            clean_active=torch.zeros(n,4,dtype=torch.bool,device=device),
            clean_minimum=torch.zeros(n,4,device=device),clean_crossed=torch.zeros(n,4,dtype=torch.bool,device=device),
            clean_violation=torch.zeros(n,4,dtype=torch.bool,device=device),
            wall_seen=torch.zeros(n,dtype=torch.bool,device=device),
            first_front_clean=torch.zeros(n,dtype=torch.bool,device=device),
            first_front_seen=torch.zeros(n,dtype=torch.bool,device=device),
            ledge_index=torch.zeros(n,dtype=torch.long,device=device),
            first_ledge_top=torch.zeros(n,dtype=torch.bool,device=device),first_ledge_recovered=torch.zeros(n,dtype=torch.bool,device=device),
            paid=torch.zeros(n,6,dtype=torch.bool,device=device),events=torch.zeros(n,6,dtype=torch.bool,device=device),
            front_frames=torch.zeros(n,device=device),top_frames=torch.zeros(n,device=device),
            restore_progress_frames=torch.zeros(n,dtype=torch.long,device=device),restore_frames=torch.zeros(n,device=device),
            front=torch.zeros(n,dtype=torch.bool,device=device),top=torch.zeros(n,dtype=torch.bool,device=device),
            recovered=torch.zeros(n,dtype=torch.bool,device=device),success=torch.zeros(n,dtype=torch.bool,device=device),
            route_reward_paid=torch.zeros(n,dtype=torch.bool,device=device),quality_success=torch.zeros(n,dtype=torch.bool,device=device),
            success_event=torch.zeros(n,dtype=torch.bool,device=device),recover_x=torch.zeros(n,device=device),
            previous=torch.zeros(n,4,3,device=device),previous_valid=torch.zeros(n,dtype=torch.bool,device=device),
            active=torch.zeros(n,4,dtype=torch.bool,device=device),minimum=torch.zeros(n,4,device=device),
            crossed=torch.zeros(n,4,dtype=torch.bool,device=device),
            front_clear_paid=torch.zeros(n,2,dtype=torch.bool,device=device),
            front_support_frames=torch.zeros(n,2,device=device),front_support_paid=torch.zeros(n,2,dtype=torch.bool,device=device),
            front_clear_event=torch.zeros(n,2,dtype=torch.bool,device=device),front_support_event=torch.zeros(n,2,dtype=torch.bool,device=device),
            rear_support_frames=torch.zeros(n,2,device=device),rear_support_paid=torch.zeros(n,2,dtype=torch.bool,device=device),
            rear_support_event=torch.zeros(n,2,dtype=torch.bool,device=device),
            best_front_progress=torch.zeros(n,2,2,device=device),
            front_phi=torch.zeros(n,2,2,device=device),rear_phi=torch.zeros(n,2,2,device=device),
            style_valid=torch.zeros(n,dtype=torch.bool,device=device),
            wall_latched=torch.zeros(n,4,dtype=torch.bool,device=device),
            wall_release=torch.zeros(n,4,dtype=torch.long,device=device),
            wheel_vx=torch.zeros(n,4,device=device),
            rear_stall_age=torch.zeros(n,2,device=device),rear_stall_cost=torch.zeros(n,device=device),
            wall_impact=torch.zeros(n,dtype=torch.bool,device=device),wall_squeeze=torch.zeros(n,device=device),
            stable_frames=torch.zeros(n,dtype=torch.long,device=device),stable_start=torch.zeros(n,device=device),
            stable_paid=torch.zeros(n,dtype=torch.bool,device=device),stable_event=torch.zeros(n,dtype=torch.bool,device=device),
            best_rear_progress=torch.zeros(n,2,2,device=device),rear_progress_valid=torch.zeros(n,dtype=torch.bool,device=device),
            rear_lift_progress=torch.zeros(n,device=device),rear_reach_progress=torch.zeros(n,device=device),
            potential_valid=torch.zeros(n,dtype=torch.bool,device=device),lift_potential_delta=torch.zeros(n,device=device),
            reach_potential_delta=torch.zeros(n,device=device),
            _height_values=torch.tensor(cfg.height_levels,device=device),
            _stage_reward_weights=torch.tensor(cfg.stage_reward_weights,device=device),
            episode_count=torch.zeros(len(cfg.height_levels),device=device),success_count=torch.zeros(len(cfg.height_levels),device=device),
            windows=[[] for _ in cfg.height_levels],frontier=0)
        env._single_platform=s
    elif '_height_values' not in s:
        s['_height_values']=torch.tensor(cfg.height_levels,device=device)
        s['_stage_reward_weights']=torch.tensor(cfg.stage_reward_weights,device=device)
    cfg=env.cfg.single_platform;m=mask(env);dirty=s['step']!=step
    route=route_state(env)
    observed=dirty&m&(env.episode_length_buf>0)&(route['counted_step']!=step)
    route['episode_steps'][observed]+=1
    route['counted_step'][observed]=step
    terrain=env.scene.terrain
    levels=tuple(cfg.height_levels);level_count=len(levels)
    level=core.terrain_height_index(terrain.terrain_levels,terrain.cfg.terrain_generator.num_rows,level_count)
    original_height=s['_height_values'][level]
    double=m&(terrain.terrain_types>=getattr(cfg,'double_platform_first_column',100))
    gap=float(getattr(cfg,'double_platform_face_gap',3.5))
    raw_root=robot.data.root_pos_w-env.scene.env_origins
    # Advance based on route position, never wait indefinitely for a reward.
    # The recovery deck is traversed with the first ledge's flat-posture costs.
    switch=dirty&double&(s['ledge_index']==0)&(raw_root[:,0]>=cfg.approach_distance+gap-1.0)
    if switch.any():
        ids=switch.nonzero(as_tuple=False).flatten()
        first_top=s['top'][ids].clone();first_recovery=s['stable_paid'][ids].clone()
        front_phi=s['front_phi'][ids].clone();rear_phi=s['rear_phi'][ids].clone();style=s['style_valid'][ids].clone()
        clear_ledge_state(s,ids)
        # Carry potential across target switches so a new face cannot mint free shaping.
        s['front_phi'][ids]=front_phi;s['rear_phi'][ids]=rear_phi;s['style_valid'][ids]=style
        s['ledge_index'][ids]=1;s['first_ledge_top'][ids]=first_top;s['first_ledge_recovered'][ids]=first_recovery
    second=double&(s['ledge_index']==1)
    height=torch.where(second,original_height.clamp_max(getattr(cfg,'double_platform_second_height_cap',.35)),original_height)
    offset=torch.zeros_like(raw_root);offset[:,0]=second.float()*gap;offset[:,2]=second.float()*original_height
    relative=robot.data.body_pos_w[:,s['ids']]-env.scene.env_origins[:,None,:]-offset[:,None,:]
    bottom=relative.clone();bottom[...,2]-=.09
    forces=sensor.data.net_forces_w[:,s['contacts']]
    face=cfg.approach_distance
    end=height.new_full(height.shape,cfg.tile_length-cfg.face_x+face)-offset[:,0]
    end=torch.where(double&~second,height.new_full(height.shape,face+gap),end)
    phi,progress=core.retry_potential(
        relative[:,:2],height,face,s['front_phi'],s['style_valid'],s['front_support_paid'],
        m[:,None].expand(-1,2),gamma=cfg.potential_gamma,margin=cfg.lift_clearance_m)
    s['front_phi'][dirty]=phi[dirty]
    s['potential_valid'][dirty]=True
    s['lift_potential_delta'][dirty]=progress[dirty,0]
    s['reach_potential_delta'][dirty]=progress[dirty,1]
    supported=core.support_on_top(bottom,forces,height,face,end,cfg.support_force_n,cfg.support_height_tolerance_m)
    active,minimum,crossed=core.swept_cross(s['previous'],bottom,height,face,.09,s['previous_valid'],
                                         s['active'].clone(),s['minimum'].clone(),s['crossed'].clone())
    for key,value in (('active',active),('minimum',minimum),('crossed',crossed)):
        s[key][dirty]=value[dirty]
    clear_paid,front_clear=core.one_shot_events(s['front_clear_paid'],s['crossed'][:,:2]&m[:,None])
    s['front_clear_event'][dirty]=front_clear[dirty]
    s['front_clear_paid'][dirty]=clear_paid[dirty]
    support_frames,support_paid,front_support,front_confirmed=core.confirmed_support_credit(
        supported[:,:2],s['front_support_frames'],s['front_support_paid'],m,env.step_dt,cfg.front_support_confirmation_s)
    s['front_support_frames'][dirty]=support_frames[dirty]
    s['front_support_event'][dirty]=front_support[dirty]
    s['front_support_paid'][dirty]=support_paid[dirty]
    rear_frames,rear_paid,rear_support,rear_confirmed=core.confirmed_support_credit(
        supported[:,2:],s['rear_support_frames'],s['rear_support_paid'],m,env.step_dt,cfg.front_support_confirmation_s)
    s['rear_support_frames'][dirty]=rear_frames[dirty]
    s['rear_support_paid'][dirty]=rear_paid[dirty]
    s['rear_support_event'][dirty]=rear_support[dirty]
    wheel_support_confirmed=torch.cat((front_confirmed,rear_confirmed),1)
    age,stall,pending=core.rear_transfer_stall(s['front_support_paid'].any(1),rear_confirmed,
        relative[:,2:,0],s['previous'][:,2:,0],s['rear_stall_age'],m&s['previous_valid'],env.step_dt)
    s['rear_stall_age'][dirty]=age[dirty];s['rear_stall_cost'][dirty]=stall[dirty]
    front_ok=supported[:,:2].all(1)&m
    s['front_frames'][dirty]=torch.where(front_ok,s['front_frames']+1,0.)[dirty]
    s['front'] |= (s['front_frames']*env.step_dt>=.06)&m
    rear_active=core.rear_follow_enabled(supported[:,:2],s['front_support_paid'],s['top'],m)
    rear_phi,rear_progress=core.retry_potential(relative[:,2:],height,face,
        s['rear_phi'],s['style_valid'],s['rear_support_paid'],rear_active[:,None].expand(-1,2),
        gamma=cfg.potential_gamma,margin=cfg.lift_clearance_m)
    s['rear_phi'][dirty]=rear_phi[dirty]
    s['rear_progress_valid'][dirty] |= rear_active[dirty]
    s['rear_lift_progress'][dirty]=rear_progress[dirty,0]
    s['rear_reach_progress'][dirty]=rear_progress[dirty,1]
    top_ok=supported.all(1)&m
    s['top_frames'][dirty]=torch.where(top_ok,s['top_frames']+1,0.)[dirty]
    newly_top=(s['top_frames']*env.step_dt>=.20)&m&~s['top']
    s['top'] |= (s['top_frames']*env.step_dt>=.20)&m
    recovery_frames=core.advance_top_recovery_frames(s['top'],newly_top,s['restore_progress_frames'])
    s['restore_progress_frames'][dirty]=recovery_frames[dirty]
    root=raw_root-offset
    # Separate first-front support memory (paid) from current physical support.
    # Wheel sidewall contact is not a lower-floor support measurement.
    loaded=(forces[...,2]>cfg.support_force_n)&(forces[...,2]>forces[...,:2].norm(dim=-1))
    ground=(bottom[...,2].abs()<cfg.support_height_tolerance_m)&(bottom[...,0]<face-.09)
    loaded &= ground | supported
    rear_ground_loaded=loaded[:,2:]&ground[:,2:]
    front_anchored=s['front_support_paid'].any(1)&supported[:,:2].any(1)
    hips=robot.data.body_pos_w[:,s['rear_hips']]-env.scene.env_origins[:,None,:]-offset[:,None,:]
    rear_wheels=relative[:,2:]
    reach_cost,rearward_reach=core.rear_ground_reach_cost(robot.data.root_quat_w,hips,rear_wheels,
        rear_ground_loaded,front_anchored,cfg.rear_ground_reach_m,cfg.rear_ground_reach_scale_m)
    s['rear_ground_reach_cost']=reach_cost*m
    s['rear_ground_reach_m']=rearward_reach*m
    pitch_active=front_anchored&rear_ground_loaded.any(1)&~s['top']&m
    pitch_reward,pitch=core.front_transfer_pitch_reward(robot.data.root_quat_w,pitch_active,
        cfg.front_transfer_pitch_target_rad,cfg.front_transfer_pitch_scale_rad)
    s['front_transfer_pitch_reward']=pitch_reward
    s['front_transfer_pitch_rad']=pitch
    transfer,transfer_phase=core.transfer_phase(s['front_support_paid'],rear_confirmed,loaded[:,2:],s['top'],m)
    completed_transfer_duration=torch.where(newly_top,s['transfer_age'],0.)
    s['transfer_age'][dirty]=torch.where(transfer,s['transfer_age']+env.step_dt,0.)[dirty]
    height_cost,support_clearance,support_valid,height_floor=core.transfer_support_height(
        root,bottom,loaded,supported[:,:2],transfer,
        getattr(cfg,'transfer_single_front_min_m',.35),getattr(cfg,'transfer_double_front_min_m',.38),
        getattr(cfg,'transfer_height_scale_m',.10))
    ramp=(s['transfer_age']/max(getattr(cfg,'transfer_height_ramp_s',.15),env.step_dt)).clamp(0,1)
    s['transfer_height_cost']=height_cost*ramp*float(getattr(cfg,'transfer_height_enabled',False))
    gravity=robot.data.projected_gravity_b
    pose=(robot.data.joint_pos[:,s['legs']]-robot.data.default_joint_pos[:,s['legs']]).abs()
    joint_excess=(pose-.35).clamp_min(0).square().mean(1)
    clearance=root[:,2]-height
    # Restore, then verify command tracking and forward travel ON the deck.
    recovery_support=supported.sum(1)>=2
    good_pose=s['top']&recovery_support&(clearance>=.45)&(gravity[:,2]<-.97)&(joint_excess<.03)
    s['restore_frames'][dirty]=torch.where(good_pose,s['restore_frames']+1,0.)[dirty]
    recovered=(s['restore_frames']*env.step_dt>=.40)&m
    new_recovered=recovered&~s['recovered']
    s['recover_x'][new_recovered]=root[new_recovered,0]
    s['recovered'] |= recovered
    speed=robot.data.root_lin_vel_b[:,0]
    command_speed=env.command_manager.get_command('base_velocity')[:,0]
    quality_success=m&s['recovered']&good_pose&(root[:,0]-s['recover_x']>=.50)&((speed-command_speed).abs()<.20)
    s['quality_success'][dirty] |= quality_success[dirty]
    stable_motion=(robot.data.root_lin_vel_b[:,1].abs()<.15)&(robot.data.root_ang_vel_b[:,2].abs()<.30)
    stable_motion &= robot.data.root_lin_vel_w[:,0]>.1
    sf,sx,sp,se=core.stable_recovery_event(good_pose&s['recovered']&stable_motion,root[:,0],speed,command_speed,
        s['stable_frames'],s['stable_start'],s['stable_paid'],m,env.step_dt)
    for key,val in (('stable_frames',sf),('stable_start',sx),('stable_paid',sp),('stable_event',se)):
        s[key][dirty]=val[dirty]
    # Origin is fixed during an episode. Previous validity excludes reset jumps.
    vx=(relative[...,0]-s['previous'][...,0])/env.step_dt
    hold,release,impact,squeeze=core.wall_contact_cost(relative,forces,height,face,vx,s['wheel_vx'],
        s['previous_valid'],s['wall_latched'],s['wall_release'],m,env.step_dt,
        force_threshold=cfg.wall_force_threshold_n,speed_threshold=cfg.wall_approach_speed_mps,
        margin=cfg.lift_clearance_m)
    for key,val in (('wall_latched',hold),('wall_release',release),('wall_impact',impact),('wall_squeeze',squeeze),('wheel_vx',vx)):
        s[key][dirty]=val[dirty]
    ca,cm,cc=core.swept_cross(s['previous'],bottom,height,face,.09,s['previous_valid'],
        s['clean_active'].clone(),s['clean_minimum'].clone(),s['clean_crossed'].clone(),margin=cfg.lift_clearance_m)
    for key,val in (('clean_active',ca),('clean_minimum',cm),('clean_crossed',cc)):
        s[key][dirty]=val[dirty]
    px=s['previous'][...,0];cx=bottom[...,0]
    sweep=s['previous_valid'][:,None]&(cx>px)&(px<=face+.09)&(cx>=face-.09)&m[:,None]
    s['clean_violation'][dirty] |= (sweep&(cm<cfg.lift_clearance_m))[dirty]
    s['wall_seen'][dirty] |= (hold.any(1)|impact|(squeeze>0))[dirty]&m[dirty]
    first_now=s['front_support_event'].any(1)&~s['first_front_seen']&m
    first_clean,clean_top=core.clean_ascent_quality(s['front_support_event'],s['clean_crossed'],
        s['clean_violation'],s['wall_seen'],s['top'],m)
    s['first_front_clean'][dirty] |= (first_now&first_clean)[dirty]
    s['first_front_seen'][dirty] |= first_now[dirty]
    # Wheel-only proxy: not a claim that torso/links never touched terrain.
    s['wheel_clean_top_now']=clean_top
    s['style_valid'][dirty]=True
    distance=robot.data.root_pos_w[:,0]-route['start_xy'][:,0]
    goal=torch.where(double,height.new_tensor(getattr(cfg,'double_platform_goal_distance',5.3)),height.new_tensor(cfg.tile_length*cfg.distance_up_tile_fraction))
    complete=~double | (second&s['first_ledge_top']&s['first_ledge_recovered']&s['top'])
    success=core.route_passed(distance,goal,m&complete&torch.isfinite(command_speed))
    # Pay reaching the route goal once. Terminal outcome uses current net
    # displacement, so crossing then retreating cannot exempt a failed route.
    event=success&~s['route_reward_paid']
    s['success'][dirty]=success[dirty]
    s['success_event'][dirty]=event[dirty]
    s['route_reward_paid'][dirty]|=event[dirty]
    near=(face-root[:,0]<.9)&(root[:,0]<face+.5)
    # Retain six-slot bookkeeping for metrics compatibility; only the final
    # physical four-wheel support bonus remains. No mandatory lift trajectory.
    qualify=torch.zeros_like(s['paid'])
    qualify[:,5]=s['top']&top_ok
    paid,events=core.pair_stage_events(s['paid'],qualify)
    s['paid'][dirty]=paid[dirty];s['events'][dirty]=events[dirty]
    phase=core.platform_phase(s['front'],s['top'],s['recovered'],near,m)
    restore_scale=core.top_recovery_scale(s['restore_progress_frames'],env.step_dt)
    lateral=robot.data.root_pos_w[:,1]-route['start_xy'][:,1]
    s['deck_direction_cost']=core.platform_deck_direction_cost(lateral,robot.data.root_ang_vel_b[:,2],
        m&s['top'],cfg.deck_direction_lateral_free_m,cfg.deck_direction_lateral_scale_m,
        cfg.deck_direction_yaw_free_rad_s,cfg.deck_direction_yaw_scale_rad_s)
    pose_cost=((.45-clearance).clamp_min(0)/.15).square()+joint_excess/.25+gravity[:,:2].square().sum(1)
    values=dict(mask=m,height=height,level=level,phase=phase,supported=supported,root=root,
                pose_cost=pose_cost.clamp_max(4)*s['top'].float(),restore_scale=restore_scale,
                front_lost=s['front']&~supported[:,:2].any(1)&~s['top'],good_pose=good_pose,
                physical_support_confirmed=wheel_support_confirmed,
                support_rejected_by_legacy_sweep=wheel_support_confirmed&~s['crossed'],
                lift_potential_delta=s['lift_potential_delta'],reach_potential_delta=s['reach_potential_delta'])
    for key,value in values.items():s[key]=value
    s['previous'][dirty]=bottom[dirty];s['previous_valid'][dirty]=True;s['step'][dirty]=step
    metrics={}
    metrics['HighPlatform/style/rear_ground_reach_cost']=s['rear_ground_reach_cost'].sum()/m.sum().clamp_min(1)
    metrics['HighPlatform/style/rear_ground_reach_m']=(rearward_reach*rear_ground_loaded.any(1)).sum()/rear_ground_loaded.any(1).sum().clamp_min(1)
    metrics['HighPlatform/style/front_transfer_pitch_rad']=pitch.sum()/pitch_active.sum().clamp_min(1)
    metrics['HighPlatform/style/front_transfer_pitch_reward']=pitch_reward.sum()/pitch_active.sum().clamp_min(1)
    metrics['HighPlatform/style/deck_direction_cost']=s['deck_direction_cost'].sum()/m.sum().clamp_min(1)
    metrics['HighPlatform/style/rear_ground_support_fraction']=rear_ground_loaded.any(1).sum()/m.sum().clamp_min(1)
    perception=getattr(env,'_single_platform_features',None)
    if perception is None:
        raw=torch.zeros_like(m);perception_confirmed=raw;matched=raw
        height_match=raw.float();height_error=raw.float()
    else:
        raw=perception['raw'][:,0]>.5
        perception_confirmed=perception['last'][:,0]>.5
        height_error=(perception['last'][:,1]-height).abs()
        matched=perception_confirmed
        height_match=(height_error<=.015)&matched
    front_physical=wheel_support_confirmed[:,:2]
    rear_physical=wheel_support_confirmed[:,2:]
    metric_names=(
        'active','front','four','restored','success','quality_success','world_forward_speed',
        'command_forward_speed','front_bottom_height','front_edge_distance','front_clear_events',
        'front_support_events','rear_support_events','front_physical','front_legacy_rejected',
        'rear_physical','rear_legacy_rejected','four_physical','four_legacy_accepted',
        'lift_progress','reach_progress','rear_lift_progress','rear_reach_progress','rear_follow_active',
        'rear_supported_wheels','raw_candidate','perception_confirmed','height_matched','height_match','height_error')
    metric_values=torch.stack((
        m.float(),s['front'].float(),s['top'].float(),s['recovered'].float(),s['success'].float(),
        s['quality_success'].float(),robot.data.root_lin_vel_w[:,0],command_speed,
        bottom[:,:2,2].mean(1),face-relative[:,:2,0].mean(1),
        s['front_clear_event'].float().sum(1),s['front_support_event'].float().sum(1),
        s['rear_support_event'].float().sum(1),front_physical.float().sum(1),
        (front_physical&~s['crossed'][:,:2]).float().sum(1),rear_physical.float().sum(1),
        (rear_physical&~s['crossed'][:,2:]).float().sum(1),top_ok.float(),
        (top_ok&s['crossed'].all(1)).float(),s['lift_potential_delta'],s['reach_potential_delta'],
        s['rear_lift_progress'],s['rear_reach_progress'],rear_active.float(),
        supported[:,2:].float().sum(1),raw.float(),perception_confirmed.float(),matched.float(),
        height_match.float(),torch.where(matched,height_error,0.),
    ),1)
    metric_values=torch.where(m[:,None],metric_values,0.)
    grouped=core.grouped_sums(level,metric_values,level_count)
    metric_index={name:i for i,name in enumerate(metric_names)}
    for index,h in enumerate(levels):
        row=grouped[index];denom=row[metric_index['active']].clamp_min(1);prefix=f'HighPlatform/{round(h*100)}cm'
        for name,key in [('active_envs','active'),('front_support','front'),('four_support','four'),
                         ('restored','restored'),('success','success')]:
            value=row[metric_index[key]]
            metrics[prefix+'/'+name+'_envs_or_fraction']=value if name=='active_envs' else value/denom
        metrics[prefix+'/completed_episodes_total']=s['episode_count'][index].clone()
        metrics[prefix+'/successful_episodes_total']=s['success_count'][index].clone()
        for metric,name in (('outcome/route_pass_now_fraction','success'),
                            ('outcome/quality_success_seen_fraction','quality_success')):
            metrics[prefix+'/'+metric]=row[metric_index[name]]/denom
        for name,key in (('motion/world_forward_speed_mps','world_forward_speed'),
                         ('motion/command_forward_speed_mps','command_forward_speed'),
                         ('motion/front_bottom_height_m','front_bottom_height'),
                         ('motion/front_edge_distance_m','front_edge_distance')):
            metrics[prefix+'/'+name]=row[metric_index[key]]/denom
        for name,key in (('front_edge_clear_events','front_clear_events'),
                         ('front_top_support_events','front_support_events'),
                         ('rear_top_support_events','rear_support_events')):
            metrics[prefix+'/'+name]=row[metric_index[key]]
        for pair in ('front','rear'):
            for suffix in ('physical','legacy_rejected'):
                metrics[prefix+'/support_audit/'+pair+'_'+suffix+'_wheels']=row[
                    metric_index[pair+'_'+suffix]]
        metrics[prefix+'/support_audit/four_physical_support_envs']=row[metric_index['four_physical']]
        metrics[prefix+'/support_audit/four_legacy_accepted_envs']=row[metric_index['four_legacy_accepted']]
        for name,key in (('lift_signed_potential_delta','lift_progress'),('reach_signed_potential_delta','reach_progress'),
                         ('rear_lift_signed_potential_delta','rear_lift_progress'),('rear_reach_signed_potential_delta','rear_reach_progress')):
            metrics[prefix+'/credit/'+name]=row[metric_index[key]]/denom
        metrics[prefix+'/rear_follow_active_envs']=row[metric_index['rear_follow_active']]
        metrics[prefix+'/rear_supported_wheels']=row[metric_index['rear_supported_wheels']]
        if perception is not None:
            metrics[prefix+'/6d/raw_candidate_fraction']=row[metric_index['raw_candidate']]/denom
            metrics[prefix+'/6d/confirmed_fraction']=row[metric_index['perception_confirmed']]/denom
            matched_count=row[metric_index['height_matched']].clamp_min(1)
            metrics[prefix+'/6d/height_match_fraction']=row[metric_index['height_match']]/matched_count
            metrics[prefix+'/6d/height_error_mean_m']=row[metric_index['height_error']]/matched_count
    for i in range(5):metrics[f'HighPlatform/phase_{i}_fraction']=((phase==i)&m).sum()/m.sum().clamp_min(1)
    route=route_state(env)
    level_denominator=m.sum().clamp_min(1)
    active_levels=torch.where(m,route['levels'],torch.full_like(route['levels'],-1))
    max_level=active_levels.max().clamp_min(0)
    metrics['HighPlatform/curriculum/max_level_height_m']=s['_height_values'][max_level]
    metrics['HighPlatform/curriculum/level_index_mean']=torch.where(m,route['levels'],0).sum()/level_denominator
    progress=robot.data.root_pos_w[:,0]-route['start_xy'][:,0]
    metrics['HighPlatform/curriculum/forward_net_distance_m']=torch.where(m,progress,0.).sum()/level_denominator
    metrics['HighPlatform/curriculum/promotion_distance_m']=height.new_tensor(cfg.tile_length*cfg.distance_up_tile_fraction)
    for name,value in route.get('distance_metrics',{}).items():
        metrics['HighPlatform/distance_curriculum/'+name]=value
    metrics['HighPlatform/gate/non_platform_env_count']=height.new_tensor(route.get('non_platform_env_count',0))
    if route.get('non_platform_mean_level') is not None:
        metrics['HighPlatform/gate/non_platform_mean_level']=height.new_tensor(route['non_platform_mean_level'])
    metrics['HighPlatform/gate/required_mean_level']=height.new_tensor(cfg.platform_gate_mean_level)
    metrics['HighPlatform/gate/unlocked']=height.new_tensor(float(route['unlocked']))
    metrics['HighPlatform/events/front_clear']=s['front_clear_event'].sum().float()
    metrics['HighPlatform/events/front_support']=s['front_support_event'].sum().float()
    metrics['HighPlatform/events/rear_support']=s['rear_support_event'].sum().float()
    metrics['HighPlatform/events/four_support']=(events[:,5]&m).float().sum()
    for name,value in (('wall_impact_events',s['wall_impact'].float()),
                       ('wall_squeeze_cost',s['wall_squeeze']),('stable_recovery_events',s['stable_event'].float()),
                       ('stable_recovery_seen',s['stable_paid'].float()),('good_pose_now',good_pose.float()),
                       ('rear_transfer_stall',s['rear_stall_cost'])):
        metrics['HighPlatform/style/'+name]=torch.where(m,value,0.).sum()/m.sum().clamp_min(1)
    metrics['HighPlatform/double/active_envs']=double.sum().float()
    metrics['HighPlatform/double/second_stage_fraction']=(second&double).sum()/double.sum().clamp_min(1)
    metrics['HighPlatform/double/first_recovered_fraction']=(s['first_ledge_recovered']&double).sum()/double.sum().clamp_min(1)
    # Phase-conditioned diagnostics; no pitch-rate cost or quality gate in B.
    roll=torch.atan2(-gravity[:,1],-gravity[:,2])
    omega=robot.data.root_ang_vel_b
    pitch_rate=(torch.cos(roll)*omega[:,1]-torch.sin(roll)*omega[:,2]).abs()
    rear_length=(robot.data.body_pos_w[:,s['ids'][2:]]-robot.data.body_pos_w[:,s['rear_hips']]).norm(dim=-1)
    torque=getattr(robot.data,'applied_torque',None)
    limits=getattr(robot.data,'joint_effort_limits',None)
    torque_valid=torque is not None and limits is not None
    if torque_valid:
        selected=torque[:,s['legs'][4:]];limit=limits[:,s['legs'][4:]]
        torque_rows=torch.isfinite(selected).all(1)&torch.isfinite(limit).all(1)&(limit>0).all(1)
        near_limit=(selected.abs()>=.98*limit).float().mean(1)
    else:
        torque_rows=torch.zeros_like(m);near_limit=torch.zeros_like(height)
    metrics['HighPlatform/transfer/first_front_events']=((s['front_support_event'].any(1))&(s['transfer_age']<=env.step_dt+1e-6)&m).sum().float()
    first_event=s['front_support_event'].any(1)&(s['transfer_age']<=env.step_dt+1e-6)&m
    metrics['HighPlatform/transfer/first_front_episode_time_s']=torch.where(first_event,env.episode_length_buf*env.step_dt,0.).sum()/first_event.sum().clamp_min(1)
    metrics['HighPlatform/transfer/completed_duration_s']=completed_transfer_duration.sum()/newly_top.sum().clamp_min(1)
    for label,phase_mask in (
        ('single_front',transfer&(supported[:,:2].sum(1)==1)),
        ('double_front',transfer&supported[:,:2].all(1)),
        ('front_support_lost',transfer&~supported[:,:2].any(1)),
        ('rear_swing',transfer&(transfer_phase==2)),('four_recovery',m&s['top'])):
        den=phase_mask.sum().clamp_min(1);prefix='HighPlatform/transfer/'+label+'/'
        good=phase_mask&support_valid;ngood=good.sum().clamp_min(1)
        metrics[prefix+'env_count']=phase_mask.sum().float()
        metrics[prefix+'support_geometry_valid_fraction']=good.sum()/den
        metrics[prefix+'support_height_m']=torch.where(good,support_clearance,0.).sum()/ngood
        metrics[prefix+'support_height_min_m']=torch.where(good.any(),torch.where(good,support_clearance,torch.inf).amin(),0.)
        # Infrequent cross-environment quantile; trajectory P05 remains an
        # offline evaluation metric, not an average of these batch quantiles.
        if step % int(getattr(cfg,'transfer_diagnostic_interval_steps',250)) == 0:
            samples=support_clearance[good]
            metrics[prefix+'support_height_batch_p05_m']=torch.quantile(samples,.05) if samples.numel() else height.new_tensor(0.)
        metrics[prefix+'height_cost']=torch.where(phase_mask,s['transfer_height_cost'],0.).sum()/den
        metrics[prefix+'pitch_rate_max_rad_s']=torch.where(phase_mask,pitch_rate,0.).amax()
        metrics[prefix+'elapsed_mean_s']=torch.where(phase_mask,s['transfer_age'],0.).sum()/den
        metrics[prefix+'rear_leg_length_min_m']=torch.where(phase_mask.any(),torch.where(phase_mask[:,None],rear_length,torch.inf).amin(),0.)
        tv=phase_mask&torque_rows
        metrics[prefix+'rear_torque_valid_fraction']=tv.sum()/den
        metrics[prefix+'rear_torque_near_limit_fraction']=torch.where(tv,near_limit,0.).sum()/tv.sum().clamp_min(1)
        metrics[prefix+'wall_impact_events']=(s['wall_impact']&phase_mask).sum().float()
        for j,name in enumerate(('hl_hipy','hl_knee','hr_hipy','hr_knee')):
            values=robot.data.joint_pos[:,s['legs'][4+j]]
            metrics[prefix+name+'_rad']=torch.where(phase_mask,values,0.).sum()/den
    s['metrics']=metrics
    return s


def clear_ledge_state(s,high):
    for key in ('transfer_age','transfer_height_cost','clean_active','clean_minimum','clean_crossed',
                'wall_seen','first_front_clean','first_front_seen','wheel_clean_top_now','clean_violation'):
        if key in s:s[key][high]=0
    for key in ('paid','events','front_frames','top_frames','restore_progress_frames','restore_frames','front','top',
                'recovered','success','success_event','recover_x','previous','previous_valid','active','minimum','crossed',
                'route_reward_paid','quality_success',
                'front_clear_paid','front_support_frames','front_support_paid','front_clear_event','front_support_event',
                'rear_support_frames','rear_support_paid','rear_support_event',
                'best_front_progress','lift_potential_delta','reach_potential_delta'):
        s[key][high]=0
    for key in ('best_rear_progress','rear_progress_valid','rear_lift_progress','rear_reach_progress'):
        s[key][high]=0
    for key in ('front_phi','rear_phi','style_valid','wall_latched','wall_release','wheel_vx',
                'wall_impact','wall_squeeze','stable_frames','stable_start','stable_paid','stable_event',
                'rear_stall_age','rear_stall_cost'):
        s[key][high]=0
    for key in ('rear_ground_reach_cost','rear_ground_reach_m','front_transfer_pitch_reward',
                'front_transfer_pitch_rad','deck_direction_cost'):
        if key in s:s[key][high]=0
    s['potential_valid'][high]=False
    s['step'][high]=-1


def reset(env,env_ids,**kwargs):
    from .tasks.manager_based.locomotion.velocity.mdp.events import v10_reset_root_state_stair_conditioned
    ids=torch.as_tensor(env_ids,device=env.device,dtype=torch.long)
    route=route_state(env)
    reserved=ids[route['reserved'][ids]]
    terrain=env.scene.terrain
    if not route['unlocked']:
        stair_ids=route['stair_type_ids']
        terrain.terrain_types[reserved]=stair_ids[reserved%len(stair_ids)]
        terrain.env_origins[reserved]=terrain.terrain_origins[terrain.terrain_levels[reserved],terrain.terrain_types[reserved]]
    else:
        terrain.terrain_types[reserved]=route['original_types'][reserved]
    m=mask(env);other=ids[~m[ids]]
    if getattr(getattr(env.cfg,'b1_entry_course',None),'enabled',False):
        from . import v11_b1_course as course
        special=course.reserved(env)
        course.reset(env,other[special[other]],**kwargs)
        other=other[~special[other]]
    if other.numel():v10_reset_root_state_stair_conditioned(env,other,**kwargs)
    high=ids[m[ids]]
    if not high.numel():return
    s=getattr(env,'_single_platform',None)
    terrain=env.scene.terrain
    selected=route['levels'][high]
    rows=terrain.cfg.terrain_generator.num_rows
    terrain.terrain_levels[high]=core.terrain_row_for_height_index(selected,rows,len(env.cfg.single_platform.height_levels))
    terrain.env_origins[high]=terrain.terrain_origins[terrain.terrain_levels[high],terrain.terrain_types[high]]
    env.scene.env_origins[high]=terrain.env_origins[high]
    robot=env.scene['robot'];root=robot.data.default_root_state[high].clone()
    root[:,:3]+=env.scene.env_origins[high]
    root[:,1]+=(torch.rand(len(high),device=env.device)-.5)*.20
    root[:,3:7]=root.new_tensor([1.,0.,0.,0.]);root[:,7:]=0.
    route['start_xy'][high]=root[:,:2]
    # The first randomly shortened RSL rollout is excluded from curriculum.
    route['episode_steps'][high]=0
    route['counted_step'][high]=-1
    robot.write_root_pose_to_sim(root[:,:7],high);robot.write_root_velocity_to_sim(root[:,7:],high)
    if s:
        clear_ledge_state(s,high)
        s['ledge_index'][high]=0
        s['first_ledge_top'][high]=False
        s['first_ledge_recovered'][high]=False
    feature=getattr(env,'_single_platform_features',None)
    if feature:
        for key in ('count','raw','last'):
            feature[key][high]=0
        feature['step'][high]=-1


def route_state(env):
    s=getattr(env,'_platform_route',None)
    if s is None:
        types=env.scene.terrain.terrain_types
        s=dict(original_types=types.clone(),reserved=(types>=env.cfg.single_platform.first_column),
            stair_type_ids=torch.tensor(env.cfg.v11_perception.ascending_stair_terrain_type_ids,device=env.device),
            unlocked=env.cfg.single_platform.start_immediately,stair_window=[],
            levels=torch.zeros_like(types),
            start_xy=env.scene.env_origins[:,:2].clone(),
            episode_steps=torch.zeros_like(types),counted_step=torch.full_like(types,-1))
        high=s['reserved'].nonzero(as_tuple=False).flatten()
        cfg=env.cfg.single_platform
        s['levels'][high]=core.initial_platform_levels(torch.rand(len(high),device=env.device),
            len(cfg.height_levels),cfg.max_init_platform_level)
        env._platform_route=s
    if env.cfg.single_platform.start_immediately:s['unlocked']=True
    elif 'stair_type_ids' not in s:
        s['stair_type_ids']=torch.tensor(env.cfg.v11_perception.ascending_stair_terrain_type_ids,device=env.device)
    return s


def curriculum(env,env_ids,**kwargs):
    from .tasks.manager_based.locomotion.velocity.mdp.curriculums import v11_teacher_gated_terrain_levels
    from .tasks.manager_based.locomotion.velocity.mdp.rewards import update_gait_level_from_terrain_mean
    ids=torch.as_tensor(env_ids,device=env.device,dtype=torch.long);m=mask(env)
    route=route_state(env);cfg=env.cfg.single_platform
    other=ids[~m[ids]]
    if getattr(getattr(env.cfg,'b1_entry_course',None),'enabled',False):
        from . import v11_b1_course as course
        special=course.reserved(env)
        course.curriculum(env,other[special[other]])
        other=other[~special[other]]
    if other.numel():v11_teacher_gated_terrain_levels(env,other,**kwargs)
    terrain=env.scene.terrain
    non_platform=~mask(env)
    route['non_platform_env_count']=int(non_platform.sum())
    route['non_platform_mean_level']=float(terrain.terrain_levels[non_platform].float().mean()) if non_platform.any() else None
    if env.common_step_counter>0 and route['non_platform_mean_level'] is not None:
        route['unlocked'] |= route['non_platform_mean_level']>=cfg.platform_gate_mean_level
    s=getattr(env,'_single_platform',None)
    high=ids[m[ids]]
    if s and high.numel() and env.common_step_counter>0:
        high=high[(env.termination_manager.terminated|env.termination_manager.time_outs)[high]
                  &(env.episode_length_buf[high]>0)]
    if s and high.numel() and env.common_step_counter>0:
        level_count=len(cfg.height_levels)
        ended=torch.stack((s['level'][high].float(),s['success'][high].float()),1).detach().cpu().tolist()
        per_level=[[] for _ in range(level_count)]
        for row,success in ended:
            per_level[int(row)].append(bool(success))
        for index,results in enumerate(per_level):
            if results:
                s['episode_count'][index]+=len(results)
                s['success_count'][index]+=sum(results)
                s['windows'][index]=(s['windows'][index]+results)[-64:]
        # Use actual physical displacement before resetting the robot/origin.
        distance=env.scene['robot'].data.root_pos_w[high,0]-route['start_xy'][high,0]
        command=env.command_manager.get_command('base_velocity')[high,0]
        eligible=route['episode_steps'][high]==env.episode_length_buf[high]
        random_level=torch.randint(level_count,(len(high),),device=env.device)
        double=terrain.terrain_types[high]>=getattr(cfg,'double_platform_first_column',100)
        goal=torch.where(double,distance.new_tensor(getattr(cfg,'double_platform_goal_distance',5.3)),distance.new_tensor(cfg.tile_length*cfg.distance_up_tile_fraction))
        curriculum_distance=torch.where(double&~s['success'][high],torch.minimum(distance,goal),distance)
        updated,up,down,recycle,down_limit=core.distance_curriculum(
            s['level'][high],curriculum_distance,command,env.max_episode_length_s,eligible,
            level_count,goal,random_level)
        route['levels'][high]=updated
        route['distance_metrics']={
            'ended_samples':distance.new_tensor(len(high)),
            'eligible_samples':eligible.sum().float(),
            'excluded_partial_samples':(~eligible).sum().float(),
            'move_up_fraction':up.sum()/eligible.sum().clamp_min(1),
            'move_down_fraction':down.sum()/eligible.sum().clamp_min(1),
            'max_level_recycle_fraction':recycle.sum()/eligible.sum().clamp_min(1),
            'last_reset_forward_distance_m':distance.mean(),
            'last_reset_demotion_distance_m':down_limit.mean()}
        s['frontier']=int(route['levels'][route['reserved']].max()) if route['reserved'].any() else 0
    mean=env.scene.terrain.terrain_levels[~m].float().mean() if (~m).any() else env.scene.terrain.terrain_levels.float().sum()*0
    update_gait_level_from_terrain_mean(mean)
    return mean


class PlatformVelocityCommand(UniformThresholdVelocityCommand):
    def _resample_command(self,env_ids):
        super()._resample_command(env_ids)
        ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long)
        high=ids[mask(self._v6_env)[ids]]
        if not hasattr(self,'_platform_speed'):
            self._platform_speed=torch.zeros(self.num_envs,device=self.device)
        cfg=self._v6_env.cfg.single_platform
        self._platform_speed[high]=torch.empty(len(high),device=self.device).uniform_(*cfg.forward_command_range_mps)
        self.vel_command_b[high,0]=self._platform_speed[high]
        self.vel_command_b[high,1:]=0.
        self.is_standing_env[high]=False
        self.is_heading_env[high]=False

    def _update_command(self):
        super()._update_command()
        m=mask(self._v6_env)
        if hasattr(self,'_platform_speed'):
            self.vel_command_b[m,0]=self._platform_speed[m]
            self.vel_command_b[m,1:]=0.


def perception(env):
    from isaaclab.managers import SceneEntityCfg
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_actor_perception
    from .tasks.manager_based.locomotion.velocity.mdp.perceptive_spatial import _elevation_points_yaw,extract_three_risers_points
    ordinary=v11_actor_perception(env)
    step=int(env.common_step_counter);s=getattr(env,'_single_platform_features',None)
    if s is None:
        n=env.num_envs;device=env.device
        s=dict(count=torch.zeros(n,device=device),raw=torch.zeros(n,6,device=device),last=torch.zeros(n,6,device=device),
               step=torch.full((n,),-1,device=device,dtype=torch.long))
        env._single_platform_features=s
    if (s['step']==step).all():
        return torch.where(s['last'][:,0:1]>.5,s['last'],ordinary)
    points=_elevation_points_yaw(env,SceneEntityCfg('v10_pgtt_scanner'),env.scene['robot'])
    cfg=env.cfg.single_platform
    feature=core.high_ledge_features(points,extract_three_risers_points,
        abrupt_mask=abrupt_edge_mask(points,.03,min_height=cfg.perception_min_height_m,max_height=cfg.perception_max_height_m),
        min_height=cfg.perception_min_height_m,max_height=cfg.perception_max_height_m,
        max_distance=cfg.perception_max_distance_m)
    dirty=s['step']!=step
    count,confirmed=core.confirm_ledge_feature(s['count'],feature)
    s['count'][dirty]=count[dirty]
    s['raw'][dirty]=feature[dirty]
    feature=confirmed
    s['last'][dirty]=feature[dirty];s['step'][dirty]=step
    # No privileged terrain identity in Actor. Geometry picks the single high face.
    return torch.where(s['last'][:,0:1]>.5,s['last'],ordinary)


def stage_reward(env):
    s=state(env)
    return (s['events'].float()*s['_stage_reward_weights']).sum(1)/env.step_dt


def route_progress_reward(env):
    s=state(env);robot=env.scene['robot'];cfg=env.cfg.single_platform
    command=env.command_manager.get_command('base_velocity')[:,0]
    reward=core.platform_route_progress(robot.data.root_lin_vel_w[:,0],robot.data.root_lin_vel_w[:,1],
        command,(s['phase']==1)|(s['phase']==2),s['pose_cost'])
    # A continuous reward: RewardManager applies dt, unlike one-shot events.
    return reward*s['mask'].float()


def _front_potential_reward(env,key):
    s=state(env)
    index=0 if key=='lift_potential_delta' else 1
    return _potential_reward(env,s,key,'front_phi',index)



def front_lift_potential_reward(env):return _front_potential_reward(env,'lift_potential_delta')


def front_reach_potential_reward(env):
    return _front_potential_reward(env,'reach_potential_delta')


def front_clear_reward(env):
    s=state(env)
    return s['front_clear_event'].float().sum(1)/env.step_dt


def front_top_support_reward(env):
    s=state(env)
    return s['front_support_event'].float().sum(1)/env.step_dt


def rear_top_support_reward(env):
    s=state(env)
    return s['rear_support_event'].float().sum(1)/env.step_dt


def rear_lift_progress_reward(env):
    s=state(env);return _potential_reward(env,s,'rear_lift_progress','rear_phi',0)


def rear_reach_progress_reward(env):
    s=state(env);return _potential_reward(env,s,'rear_reach_progress','rear_phi',1)


def success_reward(env):return state(env)['success_event'].float()/env.step_dt
def success_done(env):return state(env)['success']


def failure_settlement(env):
    s=state(env);failed=s['mask']&(env.termination_manager.terminated|env.termination_manager.time_outs)&~s['success']
    return core.failure_cost(failed,env.cfg.single_platform.failure_penalty)/env.step_dt


def recovery_cost(env):return state(env)['pose_cost']*state(env)['mask'].float()
def front_loss_cost(env):return state(env)['front_lost'].float()


def heading_cost(env):
    cfg=env.cfg.single_platform
    m=mask(env)
    cost,_=core.platform_heading_cost(env.scene['robot'].data.root_quat_w,m,
        cfg.heading_scale_rad,cfg.heading_free_angle_rad)
    return cost


def rear_ground_reach_cost(env):
    return state(env)['rear_ground_reach_cost']


def front_transfer_pitch_reward(env):
    return state(env)['front_transfer_pitch_reward']


def deck_direction_cost(env):
    return state(env)['deck_direction_cost']


def bounds(env):
    s=state(env);root=env.scene['robot'].data.root_pos_w-env.scene.env_origins;cfg=env.cfg.single_platform
    return s['mask']&((root[:,1].abs()>1.2)|(root[:,0]<-.7)|(root[:,0]>cfg.tile_length-cfg.face_x+cfg.approach_distance-.3))


def reward_dispatch(original,name):
    """Named importable wrapper, signature preserved for Isaac manager validation."""
    def wrapped(env,**kwargs):
        value=original(env,**kwargs);s=state(env);m=s['mask'];phase=s['phase']
        factor=core.reward_scale(name,phase,s['pose_cost'],s['restore_scale'])
        if name in ('track_lin_vel_xy_exp','track_ang_vel_z_exp'):
            robot=env.scene['robot'];command=env.command_manager.get_command('base_velocity')[:,0]
            linear,yaw=core.platform_velocity_reward(robot.data.root_lin_vel_b[:,0],
                robot.data.root_lin_vel_b[:,1],robot.data.root_ang_vel_b[:,2],command,
                (phase==1)|(phase==2),torch.zeros_like(s['pose_cost']),env.cfg.single_platform.tracking_sigma)
            value=torch.where(m,linear if name=='track_lin_vel_xy_exp' else yaw,value)

        if name in ('hipy_joint_pos_penalty','knee_joint_pos_penalty'):
            from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_phase_relaxed_front_joint_pos_penalty
            restored=v11_phase_relaxed_front_joint_pos_penalty(env,**dict(kwargs,sensor_cfg=None,active_scale=1.,descent_rear_active_scale=1.))
            value=torch.where(m,restored,value)
        if name in ('track_lin_vel_xy_exp','track_ang_vel_z_exp','action_rate_l2','action_smooth_l2',
                    'joint_torques_l2','joint_acc_l2','joint_acc_wheel_l2','lin_vel_z_l2','ang_vel_xy_l2',
                    'flat_orientation_l2','hipy_joint_pos_penalty','knee_joint_pos_penalty','joint_pos_limits'):
            s.setdefault('metrics',{})['HighPlatform/scales/'+name]=factor[m].mean() if m.any() else factor.sum()*0
        scaled=value*torch.where(m,factor,1.)
        return scaled
    wrapped.__signature__=inspect.signature(original)
    wrapped.__name__=wrapped.__qualname__='platform_reward_'+name
    globals()[wrapped.__name__]=wrapped
    return wrapped


def termination_dispatch(original,name):
    def wrapped(env,**kwargs):
        value=original(env,**kwargs);m=mask(env)
        if name=='bad_orientation_2':
            g=env.scene['robot'].data.projected_gravity_b
            pitch=torch.asin(g[:,0].clamp(-1,1));roll=torch.atan2(-g[:,1],-g[:,2])
            bad=(g[:,2]>=0)|(pitch.abs()>1.25)|(roll.abs()>.75)
            return torch.where(m,bad,value)
        return value&~m
    wrapped.__signature__=inspect.signature(original)
    wrapped.__name__=wrapped.__qualname__='platform_done_'+name
    globals()[wrapped.__name__]=wrapped
    return wrapped




def _potential_reward(env,s,key,phi,index):
    # RSL bootstraps timeouts: only true absorbing endings have zero potential.
    terminal=env.termination_manager.terminated & ~env.termination_manager.time_outs
    correction=env.cfg.single_platform.potential_gamma*s[phi][:,:,index].mean(1)*terminal*s['style_valid']
    return (s[key]-correction)*s['mask'].float()/env.step_dt


def wall_impact_cost(env):return state(env)['wall_impact'].float()/env.step_dt


def wall_squeeze_cost(env):return state(env)['wall_squeeze']


def stable_recovery_reward(env):return state(env)['stable_event'].float()/env.step_dt


def rear_transfer_stall_cost(env):return state(env)['rear_stall_cost']


def transfer_height_cost(env):return state(env)['transfer_height_cost']
