"""Single high ledge geometry, perception and pair-action contracts (no Isaac)."""
import math
import numpy as np
import torch
import trimesh

HEIGHTS=tuple(i/100 for i in range(25,76,5))
STAGE_WEIGHTS=(0.,0.,0.,0.,0.,2.)  # per-wheel support is separate; only four-support bonus remains here


def retry_potential(centers,height,face,previous,initialized,paid,enabled,gamma=.99,radius=.09,margin=.04):
    """Bounded signed potential shaping; descent pays back ascent, including retries.

    Output is per-wheel [lift, reach]. Paid supports freeze their potential;
    the reward wrapper applies the absorbing-terminal correction. Timeout
    transitions retain potential because the runner bootstraps them.
    """
    lift=((centers[...,2]-radius)/(height[:,None]+margin)).clamp(0,1)
    distance=face-centers[...,0]
    corridor=(distance>=-.2)&(distance<=1.)&(centers[...,1].abs()<1.1)
    lift=torch.where(corridor,lift,0.)
    reach=((centers[...,0]-(face-.6))/.8).clamp(0,1)*lift
    raw=torch.stack((lift,reach),-1)
    current=torch.where(paid[...,None],previous,torch.where(enabled[...,None],raw,0.))
    current=torch.nan_to_num(current,nan=0.,posinf=0.,neginf=0.)
    delta=(gamma*current-previous)*initialized[:,None,None]
    return current,delta.mean(1)


def transfer_support_height(root, bottom, loaded, front_on_top, active,
                            single_min=.35, double_min=.38, scale=.10):
    """Root height above an enclosing loaded contact triangle, NOT belly gap.

    Only 3+ finite supports, spanning front/rear, enclosing root xy. Choose
    the largest-area valid triangle; never extrapolate from swinging wheels.
    Floors are provisional B-experiment envelopes, not feasible-height proofs.
    """
    if not 0 < single_min <= double_min or scale <= 0:
        raise ValueError('Invalid platform transfer height envelope')
    finite=torch.isfinite(bottom).all(-1)
    loaded=loaded & finite
    safe=torch.nan_to_num(bottom,nan=0.,posinf=0.,neginf=0.)
    r=torch.nan_to_num(root,nan=0.,posinf=0.,neginf=0.)
    planes=[];areas=[];valids=[]
    for i,j,k in ((0,1,2),(0,1,3),(0,2,3),(1,2,3)):
        a,b,c=safe[:,i],safe[:,j],safe[:,k]
        u,v,w=b[:,:2]-a[:,:2],c[:,:2]-a[:,:2],r[:,:2]-a[:,:2]
        det=u[:,0]*v[:,1]-u[:,1]*v[:,0]
        denom=torch.where(det.abs()>1e-8,det,torch.ones_like(det))
        s=(w[:,0]*v[:,1]-w[:,1]*v[:,0])/denom
        t=(u[:,0]*w[:,1]-u[:,1]*w[:,0])/denom
        ok=loaded[:,i]&loaded[:,j]&loaded[:,k]&(det.abs()>.01)
        ok &= (s>=-1e-5)&(t>=-1e-5)&(s+t<=1+1e-5)
        planes.append(a[:,2]+s*(b[:,2]-a[:,2])+t*(c[:,2]-a[:,2]))
        areas.append(det.abs());valids.append(ok)
    valid=torch.stack(valids,1)
    area=torch.stack(areas,1)
    slot=torch.where(valid,area,torch.full_like(area,-1.)).argmax(1)
    plane=torch.stack(planes,1).gather(1,slot[:,None]).squeeze(1)
    good=valid.any(1)&torch.isfinite(root).all(1)&(front_on_top & loaded[:,:2]).any(1)&active
    clearance=torch.where(good,r[:,2]-plane,0.)
    count=(front_on_top & loaded[:,:2]).sum(1)
    lower=torch.where(count>=2,root.new_tensor(double_min),root.new_tensor(single_min))
    cost=((lower-clearance).clamp_min(0)/scale).square().clamp_max(1)
    return torch.where(good,cost,0.),clearance,good,lower


def transfer_phase(front_paid, rear_supported, rear_loaded, top, mask):
    """Memory arms transfer; current support alone describes unloading/swing."""
    active=mask & front_paid.any(1) & ~top
    phase=torch.zeros_like(top,dtype=torch.long)
    phase=torch.where(active,1,phase)
    phase=torch.where(active & (~rear_loaded).any(1),2,phase)
    phase=torch.where(active & rear_supported.all(1),3,phase)
    phase=torch.where(mask & top,4,phase)
    return active,phase


def clean_ascent_quality(front_support_event, wheel_crossed, wheel_clearance_violation,
                         wall_seen, four_wheel_top, platform_mask):
    """Separate confirmed support from wheel-only clean-ascent proxies."""
    if front_support_event.shape != wheel_crossed[:, :2].shape:
        raise ValueError('Front support and crossing evidence must align')
    if wheel_crossed.shape != wheel_clearance_violation.shape:
        raise ValueError('Per-wheel clean-ascent evidence must have matching shapes')
    first_support = front_support_event.any(1)
    first_clean = first_support & (
        (~front_support_event | (wheel_crossed[:, :2] & ~wheel_clearance_violation[:, :2])).all(1)
    ) & ~wall_seen
    clean_top = platform_mask & four_wheel_top & wheel_crossed.all(1) & ~wheel_clearance_violation.any(1) & ~wall_seen
    return first_clean, clean_top


def wall_contact_cost(centers,forces,height,face,velocity,previous_velocity,previous_valid,
                      latched,release_frames,mask,dt,force_threshold=40.,speed_threshold=.15,
                      release_s=.06,radius=.09,margin=.04):
    """Geometric wheel/riser contact proxy, not a contact-pair normal impulse.

    Positive costs. At most one impact event per control step per environment;
    each wheel rearms only after a sustained contact release. No gait labels.
    """
    near=(centers[...,0]-face).abs()<=radius+.04
    low=centers[...,2]<height[:,None]+radius+margin
    inside=(centers[...,1].abs()<1.1)&(centers[...,2]>=0.)
    normal=(-forces[...,0]).clamp_min(0)
    wall=near&low&inside&(normal>force_threshold)&(normal>forces[...,2].abs())&mask[:,None]
    approaching=torch.maximum(velocity,previous_velocity)>speed_threshold
    impact=wall&~latched&approaching&previous_valid[:,None]
    release=torch.where(wall,torch.zeros_like(release_frames),release_frames+1)
    hold=(latched|wall)&(release*dt<release_s)&mask[:,None]
    deficit=((height[:,None]+radius+margin-centers[...,2])/.10).clamp(0,1)
    pressure=(normal/force_threshold-1).clamp(0,1)
    squeeze=(wall.float()*deficit*pressure).amax(1)  # bounded [0,1], both styles same cap
    return hold,release,impact.any(1),squeeze


def stable_recovery_event(good,position_x,speed,command,frames,start_x,paid,mask,dt,
                          duration_s=.5,distance_m=.5,speed_error=.2):
    """Continuous good posture AND speed, with net deck travel; once per episode."""
    valid=good&mask&torch.isfinite(position_x)&torch.isfinite(speed)&((speed-command).abs()<speed_error)
    start=torch.where(valid&(frames==0),position_x,start_x)
    frames=torch.where(valid,frames+1,torch.zeros_like(frames))
    event=valid&~paid&(frames*dt>=duration_s)&(position_x-start>=distance_m)
    return frames,start,paid|event,event


def rear_transfer_stall(front_supported,rear_supported,rear_x,previous_x,age,mask,dt,grace_s=1.):
    """Small bounded cost for sustained stalled rear transfer, never a timeout termination.

    Per-wheel progress pauses the waiting clock; a previously acquired front
    support remains latched in caller state. Losing all front support cannot
    erase the waiting time and create a free retry cycle.
    """
    pending=mask[:,None]&front_supported[:,None]&~rear_supported
    forward=(rear_x-previous_x)/dt
    moving=forward>.05
    age=torch.where(pending,torch.where(moving,(age-dt).clamp_min(0),age+dt),torch.zeros_like(age))
    cost=(((age-grace_s)/grace_s).clamp(0,1)*pending).mean(1)
    return age,cost,pending


def platform_mesh(difficulty,cfg):
    heights=tuple(getattr(cfg,'height_levels',HEIGHTS))
    rows=getattr(cfg,'curriculum_rows',0)
    if rows:
        # Isaac randomizes difficulty within each row; keep physical mesh and
        # reward height identical for every sample of that row.
        row=min(rows-1,max(0,int(float(difficulty)*rows)))
        index=min(len(heights)-1,max(0,(row*len(heights))//rows))
    else:
        index=min(len(heights)-1,max(0,int(float(difficulty)*len(heights))))
    height=heights[index]
    sx,sy=cfg.size
    ground=trimesh.creation.box((sx,sy,.2));ground.apply_translation((sx/2,sy/2,-.1))
    # Exactly one rising edge. The deck continues to the far tile border.
    deck=trimesh.creation.box((sx-cfg.face_x,sy,height))
    deck.apply_translation(((sx+cfg.face_x)/2,sy/2,height/2))
    meshes=[ground,deck]
    gap=float(getattr(cfg,'second_face_gap',0.))
    if gap:
        face2=cfg.face_x+gap
        if not cfg.face_x<face2<sx-.7:raise ValueError('No second deck available')
        rise=min(height,float(cfg.second_height_cap))
        second=trimesh.creation.box((sx-face2,sy,rise))
        second.apply_translation(((sx+face2)/2,sy/2,height+rise/2))
        meshes.append(second)
    return meshes,np.array([cfg.face_x-cfg.approach_distance,sy/2,0.])


def terrain_height_index(terrain_levels, num_rows, level_count):
    return (terrain_levels*level_count//num_rows).clamp(0,level_count-1)


def terrain_row_for_height_index(index, num_rows, level_count):
    return (index*num_rows+level_count-1)//level_count


def grouped_sums(index, values, group_count):
    """Aggregate per-environment diagnostics by level in one device operation."""
    if index.ndim!=1 or values.ndim!=2 or values.shape[0]!=index.shape[0]:
        raise ValueError('Grouped diagnostics require [env] indices and [env, metric] values')
    if group_count<1:raise ValueError('group_count must be positive')
    result=torch.zeros((group_count,values.shape[1]),device=values.device,dtype=values.dtype)
    return result.index_add(0,index.to(torch.long),values)


def confirm_ledge_feature(count, feature):
    count=torch.where(feature[:,0]>.5,count+1,torch.zeros_like(count))
    confirmed=torch.where((count>=2)[:,None],feature,torch.zeros_like(feature))
    return count,confirmed


def bounded_front_progress(centers, height, face, best, initialized, enabled, radius=.09, margin=.04):
    """One finite progress budget per wheel/episode; no stationary or repeat credit.

    Scores use wheel-bottom height and clearance-qualified reach. A fixed height
    target prevents backing away from a moving target from earning lift credit.
    This is task shaping, not policy-invariant potential-based shaping.
    """
    lift=((centers[...,2]-radius)/(height[:,None]+margin)).clamp(0,1)
    distance=face-centers[...,0]
    lift=torch.where((distance>=-0.2)&(distance<=1.0)&(centers[...,1].abs()<1.1),lift,0.)
    reach=((centers[...,0]-(face-.6))/.8).clamp(0,1)*lift
    score=torch.stack((lift,reach),-1)
    delta=(score-best).clamp_min(0)*initialized[:,None,None]*enabled[:,:,None]
    updated=torch.maximum(best,score)
    return updated,delta.mean(1)


def bounded_rear_progress(centers,height,face,best,initialized,enabled,radius=.09,margin=.04):
    """Credit each rear wheel for new lift/reach while the front is supported."""
    lift=((centers[...,2]-radius)/(height[:,None]+margin)).clamp(0,1)
    distance=face-centers[...,0]
    lift=torch.where((distance>=-.2)&(distance<=1.5)&(centers[...,1].abs()<1.1),lift,0.)
    reach=((centers[...,0]-(face-.9))/1.1).clamp(0,1)*lift
    score=torch.stack((lift,reach),-1)
    delta=(score-best).clamp_min(0)*initialized[:,None,None]*enabled[:,:,None]
    updated=torch.where(enabled[:,:,None],torch.maximum(best,score),best)
    return updated,delta.mean(1)


def first_l1_landing_mask(wheel_x,target_x,next_x,next_valid,started,radius,front_margin):
    """Require the first credited wheel to land before the next stair edge."""
    limit=next_x[:,None]-float(radius)-float(front_margin)
    before_next=wheel_x<=limit
    return started[:,None] | ~next_valid[:,None] | before_next


def platform_velocity_reward(vx,vy,wz,command,climbing,pose_cost,tracking_sigma=.25):
    """Reference exponential xy tracking, independent of climb stage/ledger.

    Keep the smooth low-speed signal rather than subtracting a stationary
    baseline and clipping it. Yaw shaping is separate from linear tracking.
    """
    if tracking_sigma<=0:raise ValueError('tracking_sigma must be positive')
    linear=torch.exp(-((vx-command).square()+vy.square())/tracking_sigma)
    yaw=torch.exp(-wz.square()/.25)*torch.exp(-pose_cost)
    return linear,yaw


def platform_route_progress(world_vx,world_vy,command,climbing,pose_cost):
    """Progress toward the fixed platform face; wheel spin and yaw do not count."""
    speed=(world_vx/command.clamp_min(.05)).clamp(-1,1)
    return speed*torch.exp(-world_vy.square()/.10)*torch.where(climbing,.5,1.)*torch.exp(-pose_cost)


def initial_platform_levels(draw,level_count,max_init_level):
    """Uniform initial rows, sampled once; subsequent levels are distance driven."""
    if not 0<=max_init_level<level_count:raise ValueError('Invalid initial platform level')
    return (draw*(max_init_level+1)).long().clamp(0,max_init_level)


def route_passed(distance,promotion_distance,eligible):
    """Shared terminal-task and curriculum goal; evaluated at current position."""
    return eligible&torch.isfinite(distance)&(distance>promotion_distance)


def distance_curriculum(level,forward_distance,command_speed,episode_seconds,
                        eligible,level_count,promotion_distance,random_level):
    """Per-environment distance rule; success/support ledgers are not inputs.

    Adaptation for a one-sided wall: use signed net displacement along world
    +x, not planar norm (which would reward backing away or going sideways).
    The promotion test has priority when both distance inequalities hold.
    """
    valid=eligible&torch.isfinite(forward_distance)&torch.isfinite(command_speed)
    up=route_passed(forward_distance,promotion_distance,valid)
    down_threshold=command_speed.abs()*episode_seconds*.5
    down=valid&(forward_distance<down_threshold)&~up
    next_level=(level+up.long()-down.long()).clamp_min(0)
    recycle=up&(next_level>=level_count)
    next_level=torch.where(recycle,random_level,next_level).clamp(0,level_count-1)
    return next_level,up,down,recycle,down_threshold


def high_ledge_features(points, extractor, abrupt_mask, min_height=.248, max_height=.752, max_distance=1.5):
    p=points.flip(1);dz=p[:,1:,:,2]-p[:,:-1,:,2]
    finite=torch.isfinite(p).all(-1)
    dx=p[:,1:,:,0]-p[:,:-1,:,0]
    edge_y=(p[:,1:,:,1]+p[:,:-1,:,1])*.5
    # A 40 cm vertical face can fall on the final scanner cell: the generic
    # stair classifier intentionally refuses map-boundary edges lacking a
    # neighbor. Its height jump alone is far steeper than any supported ramp,
    # so admit that geometric single ledge with one-sided evidence.
    high_face=(finite[:,1:]&finite[:,:-1]&(dx.abs()>.04)&(dx.abs()<.16)
               &(edge_y.abs()<=.20)&(dz>=min_height)&(dz<=max_height))
    allowed=(abrupt_mask|(high_face)) & (dz>=min_height) & (dz<=max_height)
    pool=extractor(points,corridor_half_width=.2,h_min=min_height,d_end=-.30,
                   min_separation=.15,signed_edges=True,edge_mask=allowed)
    distance=pool['riser_distance'][:,0];height=pool['riser_height'][:,0]
    valid=pool['valid'][:,0] & (distance<=max_distance) & (distance>=-.30)
    z=torch.zeros_like(height)
    return torch.stack((valid.float(),torch.where(valid,height,z),torch.where(valid,distance,z),z,z,z),1)


def swept_cross(previous,current,height,face,radius,previous_valid,active,minimum,crossed,margin=.02):
    """Track each wheel-bottom swept clearance, not merely its final height."""
    px,cx=previous[...,0],current[...,0];dx=cx-px
    left,right=face-radius,face+radius
    forward=(dx>1e-6)&previous_valid[:,None]
    overlap=forward&(px<=right)&(cx>=left)
    t0=((left-px)/dx.clamp_min(1e-6)).clamp(0,1)
    t1=((right-px)/dx.clamp_min(1e-6)).clamp(0,1)
    a=previous+t0[...,None]*(current-previous);b=previous+t1[...,None]*(current-previous)
    clearance=torch.minimum(a[...,2],b[...,2])-height[:,None]
    begins=overlap&(px<=left)&(cx>left)
    active=active|begins;minimum=torch.where(begins,clearance,minimum)
    minimum=torch.where(overlap&active,torch.minimum(minimum,clearance),minimum)
    good=torch.isfinite(current).all(-1)&torch.isfinite(previous).all(-1)
    good &= (current[...,1].abs()<1.1)&(minimum>=margin)&(dx>=-1e-6)&(cx>=left)
    active &= good
    crossed |= overlap&active&(px<right)&(cx>=right)
    active &= ~(overlap&(cx>=right))
    return active,minimum,crossed


def support_on_top(bottom,forces,height,face,deck_end,min_force=15.,height_tolerance=.055):
    if isinstance(deck_end,torch.Tensor) and deck_end.ndim==1:deck_end=deck_end[:,None]
    inside=(bottom[...,0]>face+.12)&(bottom[...,0]<deck_end-.15)&(bottom[...,1].abs()<1.1)
    level=(bottom[...,2]-height[:,None]).abs()<height_tolerance
    vertical=(forces[...,2]>min_force)&(forces[...,2]>.5*forces.norm(dim=-1))
    return inside&level&vertical


def confirmed_support_credit(supported,frames,paid,mask,dt,confirmation_s):
    """Confirm physical deck support irrespective of the path used to get there.

    Riser contact alone or airborne clearance is not deck support. The caller
    supplies support_on_top geometry+force evidence. No swept-clearance ledger
    is consulted, so rolling/edge-contact climbs can earn support credit.
    """
    candidate=supported&mask[:,None]
    frames=torch.where(candidate,frames+1,torch.zeros_like(frames))
    confirmed=candidate&(frames*dt>=confirmation_s)
    event=confirmed&~paid
    return frames,paid|event,event,confirmed


def rear_follow_enabled(front_supported,front_paid,top,mask):
    # At least one confirmed front load path; never demand simultaneous pair
    # support or a prescribed order between the two rear wheels.
    return (front_supported&front_paid).any(1)&~top&mask


def pair_stage_events(paid,qualifies):
    """Six stage credits, once per episode; prerequisites enforced by caller."""
    events=qualifies&~paid
    return paid|events,events


def one_shot_events(paid,qualifies):
    events=qualifies&~paid
    return paid|events,events


def failure_cost(failed,penalty=1.):
    """Bounded terminal cost; preserve credits from verified partial progress."""
    return -failed.float()*float(penalty)


def platform_phase(front,top,recovered,near,mask):
    phase=torch.where(near,1,0)
    phase=torch.where(front,2,phase)
    phase=torch.where(top,3,phase)
    phase=torch.where(recovered,4,phase)
    return torch.where(mask,phase,torch.full_like(phase,-1))


def advance_top_recovery_frames(top, newly_top, frames):
    """Start recovery at top confirmation and keep it advancing after brief unloads."""
    return torch.where(top,torch.where(newly_top,torch.zeros_like(frames),frames+1),torch.zeros_like(frames))


def top_recovery_scale(frames,dt,duration_s=.50):
    if duration_s<=0:raise ValueError('duration_s must be positive')
    return (frames.to(torch.float32)*float(dt)/float(duration_s)).clamp(0,1)


def platform_heading_cost(quaternion, active, heading_scale=.5, free_angle=.10, target_yaw=0.):
    """Bounded route-yaw cost; ignore roll/pitch and leave other terrains alone.

    The platform mesh and its route progress use world +X (target_yaw=0).
    This is continuous, so RewardManager applies dt; it is not an event cost.
    """
    if heading_scale <= 0 or free_angle < 0:
        raise ValueError('Invalid platform heading envelope')
    w, x, y, z = quaternion.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y.square()+z.square()))
    error = torch.atan2(torch.sin(yaw-target_yaw), torch.cos(yaw-target_yaw))
    cost = ((error.abs()-free_angle).clamp_min(0)/heading_scale).square().clamp_max(1)
    return torch.where(active, cost, 0.), error


def rear_ground_reach_cost(quaternion, hips, wheels, rear_ground_loaded, front_anchored,
                           free_reach=.15, scale=.10):
    """Penalize only rear wheels dragging behind their hips while ground-loaded."""
    if free_reach < 0 or scale <= 0:
        raise ValueError('Invalid rear ground reach envelope')
    w,x,y,z=quaternion.unbind(-1)
    yaw=torch.atan2(2*(w*z+x*y),1-2*(y.square()+z.square()))
    delta=hips-wheels
    rearward=delta[...,0]*torch.cos(yaw)[:,None]+delta[...,1]*torch.sin(yaw)[:,None]
    excess=((rearward-free_reach).clamp_min(0)/scale).square().clamp_max(1)
    active=rear_ground_loaded&front_anchored[:,None]&torch.isfinite(rearward)
    return torch.where(active,excess,0.).amax(1),torch.where(active,rearward,0.).amax(1)


def front_transfer_pitch_reward(quaternion, active, target=-.25, scale=.20):
    """Weak preference for modest nose-up pitch. Positive pitch is nose-down in V11."""
    if abs(target) >= math.pi/2 or scale <= 0:
        raise ValueError('Invalid front-transfer pitch shaping')
    w,x,y,z=quaternion.unbind(-1)
    sin_pitch=(2*(w*y-z*x)).clamp(-1,1)
    pitch=torch.asin(sin_pitch)
    score=torch.exp(-((pitch-target)/scale).square())
    return torch.where(active,score,0.),torch.where(active,pitch,0.)


def platform_deck_direction_cost(lateral, yaw_rate, active, lateral_free=.10,
                                 lateral_scale=.35, yaw_free=.15, yaw_scale=.50):
    """Bounded lateral drift and yaw-rate cost on the recovered deck."""
    if lateral_free < 0 or lateral_scale <= 0 or yaw_free < 0 or yaw_scale <= 0:
        raise ValueError('Invalid platform deck direction envelope')
    lateral_cost=((lateral.abs()-lateral_free).clamp_min(0)/lateral_scale).square().clamp_max(1)
    yaw_cost=((yaw_rate.abs()-yaw_free).clamp_min(0)/yaw_scale).square().clamp_max(1)
    return .5*(lateral_cost+yaw_cost)*active.float()


def reward_scale(name, phase, pose_cost, restore_scale):
    """Pure scale contract for each named inherited reward; defaults are gated off."""
    climb=(phase==1)|(phase==2);top=phase>=3
    if name=='track_lin_vel_xy_exp':
        return torch.ones_like(pose_cost)
    if name=='track_ang_vel_z_exp':
        return torch.where(climb,.25,1.)*torch.where(top,torch.exp(-pose_cost),1.)
    if name in ('action_rate_l2','action_smooth_l2','lin_vel_z_l2','ang_vel_xy_l2'):
        return torch.where(climb,.10,torch.where(top,.10+.90*restore_scale,1.))
    if name in ('joint_torques_l2','joint_acc_l2','joint_acc_wheel_l2','contact_forces'):
        return torch.where(climb,.25,torch.where(top,.25+.75*restore_scale,1.))
    if name=='hipx_joint_pos_penalty':
        return torch.where(climb,.25,torch.where(top,.25+.75*restore_scale,1.))
    if name in ('flat_orientation_l2','hipy_joint_pos_penalty','knee_joint_pos_penalty','stand_still'):
        return torch.where(top,restore_scale,0.)
    if name in ('joint_pos_limits','dof_torques_l2','joint_torques_l2','joint_acc_l2','dof_acc_l2','wheel_acc_l2','joint_acc_wheel_l2','undesired_contacts','hipx_joint_pos_penalty'):
        return torch.ones_like(phase,dtype=torch.float32)
    return torch.zeros_like(phase,dtype=torch.float32)


def escrow_qualifications(front_lift_seen,rear_lift_seen,front_support,rear_support):
    """No lift/clearance payouts before the same pair has safe landing support."""
    return torch.stack((front_lift_seen&front_support,front_support,front_support,
                        rear_lift_seen&rear_support,rear_support,rear_support),1)
