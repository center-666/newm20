"""Task-local V11 stair exits; no OnePolicy or V11-FD dependency."""
from __future__ import annotations

import torch


def adjacent_riser_mask(valid, lower_z, last_upper_z, started, tolerance=.04):
    """A successor starts at the previous tread, not at an already skipped tread."""
    return valid & (~started[:, None] | ((lower_z-last_upper_z[:, None]).abs() <= tolerance))


def ordered_front_candidates(ready, previous_side, started):
    """Either side may start; later accept the opposite side or both together."""
    sides = torch.arange(2, device=ready.device)
    allowed = (~started | (previous_side < 0) | ready.all(1))[:, None] | (sides != previous_side[:, None])
    return ready & allowed


def tread_support_mask(wheel_x, next_x, next_valid, radius, margin):
    """A landing must fit on this tread; final open platforms have no upper bound."""
    return ~next_valid[:, None] | (wheel_x <= (next_x-radius-margin)[:, None])


def joint_missed_tread(front_bottom, front_loaded, target_upper_z, support_tolerance=.04):
    """Recognize a skipped tread only after both fronts load the same higher tread.

    One wheel stepping ahead while its partner remains on the expected tread is
    normal gait and must not expire the target. A later observed riser is matched
    against the resulting support height by the adjacent-target filter.
    """
    finite = torch.isfinite(front_bottom).all(1)
    support_z = front_bottom.mean(1)
    same_tread = (front_bottom[:, 0] - front_bottom[:, 1]).abs() <= float(support_tolerance)
    above_target = (front_bottom > target_upper_z[:, None] + float(support_tolerance)).all(1)
    missed = front_loaded.all(1) & finite & same_tread & above_target
    return missed, support_z


def simultaneous_front_liftoff(front_forces, front_vertical_speed,
                               force_threshold=1.0, rise_speed_threshold=.15):
    """Flag an unsupported upward swing of both front wheels on one step."""
    if front_forces.ndim != 3 or front_forces.shape[1:] != (2, 3):
        raise ValueError('Front wheel forces must have shape [num_envs, 2, 3]')
    if front_vertical_speed.shape != front_forces.shape[:2]:
        raise ValueError('Front wheel vertical speed shape must match forces')
    lifted = (front_forces[..., 2] <= float(force_threshold)) & (
        front_vertical_speed > float(rise_speed_threshold)
    )
    return lifted.all(1)


def loaded_support_plane(wheel_x, bottom, supported):
    """Interpolate the loaded front/rear support line at the body root.

    This is a support reference, not a measurement of belly mesh clearance.
    Require three contacts spanning front and rear; ignore swinging wheels.
    """
    def average(values, sl):
        n = supported[:, sl].sum(1)
        return torch.where(supported[:, sl], values[:, sl], 0.).sum(1)/n.clamp_min(1), n
    xf,nf = average(wheel_x,slice(0,2)); xr,nr = average(wheel_x,slice(2,4))
    zf,_ = average(bottom,slice(0,2)); zr,_ = average(bottom,slice(2,4))
    length = xf-xr
    valid = (nf>0)&(nr>0)&(nf+nr>=3)&(length>.1)
    plane = zr+(zf-zr)*(-xr/length.clamp_min(.1)).clamp(0,1)
    return torch.where(valid,plane,0.), valid


def l1_credit_contract(first_completion,physical_completion,simultaneous_front=None,
                       allow_simultaneous_front=True):
    """Pay first vs later accepted landings; the caller enforces geometry/order."""
    if first_completion.shape!=physical_completion.shape:
        raise ValueError('L1 credit event shapes must match')
    eligible=torch.ones_like(physical_completion,dtype=torch.bool)
    if simultaneous_front is not None:
        if simultaneous_front.shape!=physical_completion.shape:
            raise ValueError('Simultaneous-front event shape must match L1 events')
        if not allow_simultaneous_front:
            eligible &= ~simultaneous_front.bool()
    seed=first_completion.bool()&eligible
    return seed,physical_completion.bool()&~first_completion.bool()&eligible


def first_lead_l1_reward(env,sensor_cfg=None):
    if sensor_cfg is None:
        from isaaclab.managers import SceneEntityCfg
        sensor_cfg=SceneEntityCfg('v10_pgtt_scanner')
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    landing=v11_state(env,sensor_cfg=sensor_cfg)['landing']
    strict=bool(getattr(env.cfg.v11_perception,'strict_stair_step_order',False))
    repair=bool(getattr(env.cfg.v11_perception,'enable_stair_credit_repair',False))
    seed,_=l1_credit_contract(landing['first_completion_event'],landing['landing_event'],
        landing['simultaneous_completion_event'],allow_simultaneous_front=repair or not strict)
    return seed.float()/float(env.step_dt)


def b1_placement_support_update(xy,bottom,forces,xmin,xmax,ymin,ymax,upper,next_valid,active,
                                previous,previous_valid,frames,placement_best,load_best,confirmation):
    """Small capped descent-to-B1 cue and debounce-qualified load progress.

    Unknown far boundary fails closed. A wheel flying above B1 cannot earn
    the load credit. Shared max budgets do not reward lifting both fronts.
    No default pose, prescribed lead side, or velocity reward modification.
    """
    finite=torch.isfinite(xy).all(-1)&torch.isfinite(bottom)&torch.isfinite(forces).all(-1)
    inside=(xy[...,0]>=xmin[:,None])&(xy[...,0]<=xmax[:,None])
    inside &= (xy[...,1]>=ymin[:,None])&(xy[...,1]<=ymax[:,None])
    inside &= (active&next_valid&(xmax>xmin))[:,None]&finite
    gap=bottom-upper[:,None]
    # Only final 8 cm above the tread, actually descending; not mere crossing.
    descending=previous_valid&(bottom<previous-1e-4)
    placement=inside&descending&(gap>=0)&(gap<=.08)
    score=torch.where(placement,(1-gap/.08).clamp(0,1),0.).amax(1)
    new_best=torch.maximum(placement_best,score)
    loaded=inside&(gap.abs()<=.04)&(forces[...,2]>5.)&(forces[...,2]>.5*forces.norm(dim=-1))
    frames=torch.where(loaded,frames+1,0)
    # A one-frame contact never pays; release gradually from frame two.
    denominator=max(3,int(confirmation))
    load_score=torch.where(frames>=2,frames.float()/denominator,0.).clamp_max(1).amax(1)
    new_load=torch.maximum(load_best,load_score)
    return bottom.clone(),finite&active[:,None],frames,new_best,new_load,new_best-placement_best,new_load-load_best


def b1_descent_potential(xy,bottom,xmin,xmax,ymin,ymax,upper,known,active,
                         armed,previous,initialized,completed,first_event,gamma=.99):
    """Signed landing-distance feedback after the wheel safely clears B1.

    No height cutoff: a wheel 20 cm above B1 receives a small direction cue.
    Both tread boundaries are mandatory; leaving B1 zeros potential. Entering
    the safe region only initializes evidence, not a crossing bonus. A shared
    max across fronts avoids paying twice for simultaneous front swings.
    """
    finite=torch.isfinite(xy).all(-1)&torch.isfinite(bottom)&torch.isfinite(upper[:,None])
    inside=(xy[...,0]>=xmin[:,None])&(xy[...,0]<=xmax[:,None])
    inside &= (xy[...,1]>=ymin[:,None])&(xy[...,1]<=ymax[:,None])
    inside &= finite&(known&active&(xmax>xmin))[:,None]
    gap=bottom-upper[:,None]
    new_armed=armed|(inside&(gap>=.01))
    # Distance to the safe tread interval, not to B2 or forward displacement.
    # The full-wheel interval has already enforced clearance from both risers.
    near=torch.exp(-torch.nan_to_num(gap,nan=10.).abs()/.18)
    phi=torch.where(inside&new_armed,near,0.).amax(1)
    phi=torch.where(completed|first_event,torch.ones_like(phi),phi)
    observed=inside.any(1)
    ready=initialized|observed|first_event
    delta=torch.where(initialized,gamma*phi-previous,0.)
    return new_armed,phi,ready,delta


def b1_placement_reward(env):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    s=v11_state(env)['landing']
    if getattr(env.cfg.v11_platform_transition,'b1_descent_feedback',False):
        # True endings have zero next potential. Timeouts retain bootstrap.
        terminal=env.termination_manager.terminated & ~env.termination_manager.time_outs
        delta=s['b1_descent_delta']-.99*s['b1_descent_phi']*terminal*s['b1_descent_ready']
        return delta/float(env.step_dt)
    return s.get('b1_placement_delta',torch.zeros(env.num_envs,device=env.device))/float(env.step_dt)


def b1_load_reward(env):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    s=v11_state(env)['landing']
    return s.get('b1_load_delta',torch.zeros(env.num_envs,device=env.device))/float(env.step_dt)


def b1_route_progress_credit(first_tread_window,bypass_event):
    """Gate only additive route progress until real B1 completion; bypass is failure."""
    if first_tread_window.shape!=bypass_event.shape:
        raise ValueError('B1 route-credit masks must have matching shape')
    return (~first_tread_window.bool()&~bypass_event.bool()).to(torch.float32)


def first_swing_b2_commit_event(previous_valid,gap,wheel_bottom,b1_upper,
                                normal_force,active,boundary=.10,
                                clearance=.03,force_threshold=5.):
    """Latch intent to skip B1 after entering its far-edge/B2 commitment zone.

    Do not require upward velocity on the exact boundary-crossing sample: the
    swing apex may occur before the wheel reaches B2. A later airborne sample,
    or verified vertical support on the higher tread, confirms the attempt.
    ``active`` includes the locked-next-face validity and unfinished B1 gate.
    """
    beyond_b1=(gap<=float(boundary))&previous_valid
    above_b1=wheel_bottom>=b1_upper[:,None]+float(clearance)
    normal_z=normal_force[...,2]
    upward=normal_z>float(force_threshold)
    supported=upward&(normal_z>.5*normal_force.norm(dim=-1))
    airborne=normal_z<=float(force_threshold)
    committed=beyond_b1&above_b1&(airborne|supported)&active[:,None]
    return committed.any(1)


def first_swing_b2_cost(env):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    state=v11_state(env)['landing']
    event=state.get('first_swing_b2_event',torch.zeros(env.num_envs,dtype=torch.bool,device=env.device))
    return event.float()/float(env.step_dt)


def first_swing_height_cost(env):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    v11_state(env)
    return env._v11_first_swing['height_cost']


def first_swing_landing_reward(env):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    v11_state(env)
    return env._v11_first_swing['landing_reward']/float(env.step_dt)










def post_l1_physical_completion_reward(env,sensor_cfg=None):
    if sensor_cfg is None:
        from isaaclab.managers import SceneEntityCfg
        sensor_cfg=SceneEntityCfg('v10_pgtt_scanner')
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    landing=v11_state(env,sensor_cfg=sensor_cfg)['landing']
    # Geometry and the task's gait rule have already accepted these events.
    strict=bool(getattr(env.cfg.v11_perception,'strict_stair_step_order',False))
    repair=bool(getattr(env.cfg.v11_perception,'enable_stair_credit_repair',False))
    _,event=l1_credit_contract(landing['first_completion_event'],landing['landing_event'],
        landing['simultaneous_completion_event'],allow_simultaneous_front=repair or not strict)
    return event.float()/float(env.step_dt)






def advance_rear_handoff(pending, reference, lower, known, support_frames, age,
                         descending, candidate, candidate_reference, candidate_lower,
                         wheel_xy, wheel_bottom, supported, heading, dt,
                         confirmation_s=.06, radius_margin=.10, tolerance=.04):
    """Keep each rear's physical lower-tread target through scan loss/timeouts.

    A touch on the old upper tread cannot finish a transfer. Either leg may
    follow first; the other leg's ledger is independent.
    """
    changed=(candidate_reference-reference).norm(dim=1)>.10
    acquire=descending & candidate & ~pending.any(1) & (~known | changed)
    reference=torch.where(acquire[:,None],candidate_reference,reference)
    lower=torch.where(acquire,candidate_lower,lower)
    pending=pending | acquire[:,None]
    known=known | acquire
    distance=((wheel_xy-reference[:,None,:])*heading[:,None,:]).sum(-1)
    landing=pending & supported & (distance>=radius_margin) & ((wheel_bottom-lower[:,None]).abs()<=tolerance)
    support_frames=torch.where(landing,support_frames+1,0)
    pending=pending & ~(support_frames*dt>=confirmation_s) & descending[:,None]
    age=torch.where(pending & ~supported,age+dt,0.)
    return pending,reference,lower,known,support_frames,age


def four_wheel_support_quality(wheel_xy, forces, active, missing_age, dt,
                               min_length=.45, min_width=.25, force_threshold=5.,
                               grace=.30, ramp=.30, clearance=None, clearance_valid=None,
                               min_clearance=.43, clearance_scale=.12):
    """Four loaded corners enclosing the root, not four incidental wall touches.

    wheel_xy is yaw-local about the root, ordered FL/FR/HL/HR. Wheel heights
    may differ on stairs. This is a projected support proxy, not a dynamic
    stability certificate or collision-mesh clearance calculation.
    """
    finite=torch.isfinite(wheel_xy).all((1,2)) & torch.isfinite(forces).all((1,2))
    safe_xy=torch.nan_to_num(wheel_xy)
    safe_force=torch.nan_to_num(forces)
    loaded=(safe_force[...,2]>force_threshold) & (safe_force[...,2]>=.5*safe_force.norm(dim=-1))
    # Both same-side front/rear separations and both axle widths must remain
    # positive, rejecting reversed legs, scissoring and a collapsed footprint.
    length=safe_xy[:,:2,0]-safe_xy[:,2:,0]
    width=torch.stack((safe_xy[:,0,1]-safe_xy[:,1,1],safe_xy[:,2,1]-safe_xy[:,3,1]),1)
    polygon=safe_xy[:,[0,1,3,2]]
    nxt=torch.roll(polygon,-1,1);edge=nxt-polygon
    def cross(a,b):return a[...,0]*b[...,1]-a[...,1]*b[...,0]
    root_side=cross(edge,-polygon)
    convex_side=cross(edge,torch.roll(edge,-1,1))
    enclosed=((root_side>=-1e-6).all(1)|(root_side<=1e-6).all(1))
    convex=((convex_side>1e-6).all(1)|(convex_side<-1e-6).all(1))
    shape=finite & enclosed & convex & (length>=min_length).all(1) & (width>=min_width).all(1)
    posture=torch.ones_like(active)
    low_cost=torch.zeros_like(missing_age)
    if clearance is not None:
        posture=clearance_valid & torch.isfinite(clearance) & (clearance>=min_clearance)
        low_cost=torch.where(clearance_valid & torch.isfinite(clearance),
            ((min_clearance-torch.nan_to_num(clearance)).clamp_min(0)/clearance_scale).square().clamp_max(1),0.)
    valid=active & shape & loaded.all(1) & posture
    age=torch.where(active & ~valid,missing_age+dt,0.)
    # Allow brief ordinary swings, but prolonged missing support is costly.
    missing_cost=((age-grace)/ramp).clamp(0,1)
    length_cost=((min_length-length).clamp_min(0)/min_length).square().mean(1)
    width_cost=((min_width-width).clamp_min(0)/min_width).square().mean(1)
    geometry_cost=(length_cost+width_cost+(~enclosed|~convex).float()).clamp_max(1)
    cost=torch.where(active,torch.maximum(torch.maximum(missing_cost,geometry_cost),low_cost),0.)
    return valid,shape & active,loaded,age,cost


def unloaded_rear_pose_cost(pending, supported, age, knee, knee_valid, thigh, thigh_valid,
                            reach, grace=.30, ramp=.30, min_knee=60., min_thigh=15.,
                            free_reach=.25, reach_scale=.15):
    """Relaxed swing envelope after a grace period; never invent support height."""
    active=pending & ~supported
    knee_cost=torch.where(knee_valid,((min_knee-knee).clamp_min(0)/20.).square(),0.)
    thigh_cost=torch.where(thigh_valid,((min_thigh-thigh).clamp_min(0)/12.).square(),0.)
    drag=((reach-free_reach).clamp_min(0)/reach_scale).square()
    severity=(knee_cost+thigh_cost+drag).clamp_max(1)
    weight=((age-grace)/ramp).clamp(0,1)
    return (severity*weight*active.float()).mean(1)


def advance_exit(seen, frames, latched, blend, stair, encountered, level, new_step,
                 dt, confirmation_s=.02, blend_s=.50):
    """After seeing an edge, its absence starts a ramp; another edge releases it.

    ``level`` is the no-visible-edge signal, not a four-wheel contact gate.
    The caller separately limits restoration strength while straddling a step.
    """
    seen = (seen | (stair & encountered)) & stair
    frames = torch.where(seen & level, frames + 1, torch.zeros_like(frames))
    confirmed = frames.to(blend.dtype) * dt >= confirmation_s
    latched = stair & ~new_step & (latched | confirmed)
    blend = torch.where(latched, (blend + dt / blend_s).clamp_max(1), torch.zeros_like(blend))
    return seen, frames, latched, blend


def support_geometry(bottom, force_z, min_force):
    """Only supported wheel heights contribute to clearance and level evidence."""
    supported = torch.isfinite(bottom) & torch.isfinite(force_z) & (force_z > min_force)
    count = supported.sum(1)
    safe = torch.where(supported, bottom, 0.)
    mean = safe.sum(1) / count.clamp_min(1)
    high = torch.where(supported, bottom, -torch.inf).amax(1)
    low = torch.where(supported, bottom, torch.inf).amin(1)
    spread = torch.where(count >= 2, high-low, torch.full_like(mean, torch.inf))
    return supported, count, mean, spread,low


def descent_entry(previous, descending, valid, height, distance, max_distance):
    """Arm on the clean forward descending edge, independently of command/landing."""
    ahead = valid & (height < 0) & torch.isfinite(distance) & (distance >= 0) & (distance <= max_distance)
    return descending & (previous | ahead.any(1))


def descent_pitch_cost(gravity, wheel_x, bottom, supported, free_angle):
    """Bound excessive nose-down relative to front/rear *supported* wheel plane.

    Swing wheels must not define a fake slope. Positive pitch means nose-down.
    """
    front_n, rear_n = supported[:, :2].sum(1), supported[:, 2:].sum(1)
    def mean_pair(values, sl, n):
        return torch.where(supported[:, sl], values[:, sl], 0.).sum(1)/n.clamp_min(1)
    front_z, rear_z = mean_pair(bottom, slice(0, 2), front_n), mean_pair(bottom, slice(2, 4), rear_n)
    length = mean_pair(wheel_x, slice(0, 2), front_n)-mean_pair(wheel_x, slice(2, 4), rear_n)
    reference = torch.atan2(rear_z-front_z, length.clamp_min(.1))
    pitch = torch.atan2(gravity[:, 0], -gravity[:, 2])
    valid = (front_n > 0) & (rear_n > 0) & (supported.sum(1) >= 3) & (length > .1)
    excess = (pitch-reference-free_angle).clamp_min(0)
    cost = (excess/.25).square().clamp_max(4)
    return torch.where(valid, cost, 0.), pitch, reference, valid


def descent_body_clearance_cost(root_z, support_reference_z, support_count,
                                active, minimum_clearance, scale):
    """Caller supplies a valid support reference at the root, never the lowest step."""
    valid=(support_count>=2)&torch.isfinite(support_reference_z)
    clearance=torch.where(valid,root_z-support_reference_z,torch.zeros_like(root_z))
    deficit=((minimum_clearance-clearance).clamp_min(0)/scale).square().clamp_max(4)
    return deficit*active.float()*valid.float(),clearance,valid


def leg_compaction_cost(joint_deviation,free_deviation,scale):
    """Bound simultaneous folding across all four legs during loaded descent."""
    if joint_deviation.ndim!=2 or joint_deviation.shape[1]!=8:
        raise ValueError('Expected FL/FR/HL/HR hipy+knee deviations [N,8]')
    excess=(joint_deviation.abs()-free_deviation).clamp_min(0)/scale
    return excess.square().mean(1).clamp_max(4)


def knee_geometry_cost(hip, knee, wheel, min_deg, max_deg, scale_deg):
    """Actual internal hip-knee-wheel angle: 180deg straight, not motor qpos."""
    a,b=hip-knee,wheel-knee
    lengths=a.norm(dim=-1)*b.norm(dim=-1)
    valid=torch.isfinite(a).all(-1) & torch.isfinite(b).all(-1) & (lengths>1e-8)
    cosine=(a*b).sum(-1)/lengths.clamp_min(1e-8)
    angle=torch.rad2deg(torch.acos(cosine.clamp(-1,1)))
    angle=torch.where(valid,angle,torch.zeros_like(angle))
    excess=(min_deg-angle).clamp_min(0)+(angle-max_deg).clamp_min(0)
    cost=((excess/scale_deg).square()).clamp_max(4)
    return torch.where(valid,cost,0.),angle,valid


def upper_leg_body_angle_cost(hip, knee, root_quat, min_deg=20., scale_deg=12.):
    """Penalize a thigh collapsing nearly parallel to the torso during descent.

    The angle is measured against the robot forward axis projected into the
    sagittal plane. A small angle means the thigh is tucked alongside the body;
    it is distinct from the hip motor angle and remains meaningful under pitch.
    """
    thigh=knee-hip
    w,x,y,z=root_quat.unbind(-1)
    forward=torch.stack((1-2*(y.square()+z.square()),2*(x*y+w*z),2*(x*z-w*y)),-1)
    up=torch.stack((2*(x*z+w*y),2*(y*z-w*x),1-2*(x.square()+y.square())),-1)
    along=(thigh*forward[:,None,:]).sum(-1)
    vertical=(thigh*up[:,None,:]).sum(-1)
    sagittal_norm=torch.sqrt(along.square()+vertical.square())
    cosine=(along.abs()/sagittal_norm.clamp_min(1e-6)).clamp(0,1)
    angle=torch.rad2deg(torch.acos(cosine))
    valid=torch.isfinite(thigh).all(-1)&torch.isfinite(angle)&(sagittal_norm>1e-6)
    excess=(min_deg-angle).clamp_min(0)
    cost=((excess/scale_deg).square()).clamp_max(4)
    return torch.where(valid,cost,torch.zeros_like(cost)),angle,valid


def reset_transition(env, env_ids):
    state = getattr(env, '_v11_platform_transition', None)
    if state is None:
        return
    if env_ids is None:
        env_ids = slice(None)
    for key in ('seen', 'descent_seen', 'frames', 'latched', 'blend'):
        state[key][env_ids] = 0
    for key in ('follow_pending','follow_reference','follow_lower','follow_known',
                'follow_support_frames','follow_age','descent_completed_seen','descent_flat_frames',
                'four_support_missing_age','four_support_frames'):
        if key in state:
            state[key][env_ids] = 0
    if 'top_front_confirmed' in state:
        state['top_front_confirmed'][env_ids]=False
        state['top_front_frames'][env_ids]=0
        state['top_front_height'][env_ids]=0
    state['last_step'][env_ids] = -1


def transition_state(env):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state

    step = int(env.common_step_counter)
    state = getattr(env, '_v11_platform_transition', None)
    if state is not None and (state['last_step'] == step).all():
        return state
    base = v11_state(env)
    robot = env.scene['robot']
    cfg = env.cfg.v11_platform_transition
    if state is None:
        wheel_ids, force_ids = [], []
        for name in ('fl_wheel', 'fr_wheel', 'hl_wheel', 'hr_wheel'):
            ids, names = robot.find_bodies(name)
            contacts, cn = env.scene.sensors['contact_forces'].find_bodies(name)
            if names != [name] or cn != [name]:
                raise RuntimeError(f'Unresolved wheel/contact: {name}')
            wheel_ids.append(ids[0]); force_ids.append(contacts[0])
        hips, names = robot.find_bodies(['hl_hipy', 'hr_hipy'], preserve_order=True)
        if names != ['hl_hipy', 'hr_hipy']:
            raise RuntimeError('Unresolved rear hip bodies')
        knees, names = robot.find_bodies(['hl_knee','hr_knee'], preserve_order=True)
        if names != ['hl_knee','hr_knee']:
            raise RuntimeError('Unresolved rear knee bodies')
        leg_names = [f'{side}_{joint}_joint' for side in ('fl','fr','hl','hr') for joint in ('hipy','knee')]
        legs, names = robot.find_joints(leg_names, preserve_order=True)
        if names != leg_names:
            raise RuntimeError('Unresolved posture joints')
        n, device = env.num_envs, env.device
        state = dict(wheel_ids=wheel_ids, force_ids=force_ids, hips=hips, knees=knees, legs=legs,
                     seen=torch.zeros(n, device=device, dtype=torch.bool),
                     descent_seen=torch.zeros(n, device=device, dtype=torch.bool),
                     frames=torch.zeros(n, device=device, dtype=torch.long),
                     latched=torch.zeros(n, device=device, dtype=torch.bool),
                     blend=torch.zeros(n, device=device),
                     last_step=torch.full((n,), -1, device=device, dtype=torch.long))
        env._v11_platform_transition = state
    dirty = state['last_step'] != step
    types = env.scene.terrain.terrain_types
    perception = env.cfg.v11_perception
    stair = torch.zeros_like(types, dtype=torch.bool)
    incline_terrain = torch.zeros_like(stair)
    ascent = torch.zeros_like(stair)
    for value in perception.stair_terrain_type_ids:
        stair |= types == value
    for value in getattr(perception,'incline_terrain_type_ids',()):
        incline_terrain |= types == value
    for value in perception.ascending_stair_terrain_type_ids:
        ascent |= types == value
    descent = stair & ~ascent
    wheels = robot.data.body_pos_w[:, state['wheel_ids']]
    bottom = wheels[..., 2] - perception.wheel_radius
    force_z = env.scene.sensors['contact_forces'].data.net_forces_w[:, state['force_ids'], 2]
    supported, count, support_z, spread, lowest_support_z = support_geometry(bottom, force_z, cfg.support_force_n)
    # Clean physical geometry, not delayed/command-gated Actor B bits.
    edges = base['transition_edges']
    edge = edges['up'] | edges['down']
    slope_active=incline_terrain&edges.get('slope',torch.zeros_like(stair))
    transition_terrain=stair|incline_terrain
    encountered = edge|slope_active
    level = ~edge & ~edges['blocked'] & ~slope_active
    new_step = edge | edges['blocked'] | slope_active
    previous_blend=state['blend'].clone()
    updates = advance_exit(state['seen'], state['frames'], state['latched'], state['blend'],
                           transition_terrain, encountered, level, new_step, env.step_dt,
                           cfg.confirmation_s, cfg.blend_s)
    for key, value in zip(('seen', 'frames', 'latched', 'blend'), updates):
        state[key][dirty] = value[dirty]
    # Begin collecting the legs as soon as the edge disappears. Restore full
    # level-ground posture only with a trustworthy support plane, not in flight.
    level_support = (count >= 3) & (spread <= cfg.level_tolerance_m)
    recovery = state['blend'] * (count >= 2).float() * torch.where(level_support, 1., cfg.straddling_restore_scale)
    level_recovery = state['blend'] * level_support.float()
    root = robot.data.root_pos_w
    w, x, y, z = robot.data.root_quat_w.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    rear_delta = robot.data.body_pos_w[:, state['hips'], :2] - wheels[:, 2:, :2]
    rear_reach = torch.cos(yaw)[:, None]*rear_delta[..., 0] + torch.sin(yaw)[:, None]*rear_delta[..., 1]
    wheel_delta = wheels[..., :2]-root[:, None, :2]
    wheel_x = torch.cos(yaw)[:, None]*wheel_delta[..., 0]+torch.sin(yaw)[:, None]*wheel_delta[..., 1]
    pitch_cost, pitch, support_pitch, pitch_valid = descent_pitch_cost(
        robot.data.projected_gravity_b, wheel_x, bottom, supported, cfg.descent_pitch_free_rad)
    # Early anti-drag: arm before front wheels descend, retain through occlusion.
    armed = descent & (state['descent_seen'] | edges['down'])
    # A future high-platform face is neither a new stair nor a flat-ground exit.
    armed &= ~edges['blocked'] & ~edges['up']
    state['descent_seen'][dirty] = armed[dirty]
    following = descent & state['descent_seen']
    repair=bool(getattr(cfg,'stair_credit_transfer_repair',False))
    if repair:
        if 'follow_pending' not in state:
            n,device=env.num_envs,env.device
            for key in ('follow_pending',):
                state[key]=torch.zeros(n,2,device=device,dtype=torch.bool)
            state['follow_reference']=torch.zeros(n,2,device=device)
            state['follow_lower']=torch.zeros(n,device=device)
            state['follow_known']=torch.zeros(n,device=device,dtype=torch.bool)
            state['follow_support_frames']=torch.zeros(n,2,device=device,dtype=torch.long)
            state['follow_age']=torch.zeros(n,2,device=device)
            state['descent_completed_seen']=torch.zeros(n,device=device,dtype=torch.bool)
            state['descent_flat_frames']=torch.zeros(n,device=device,dtype=torch.long)
            state['four_support_missing_age']=torch.zeros(n,device=device)
            state['four_support_frames']=torch.zeros(n,device=device,dtype=torch.long)
        down=base['descent']
        first_front=(down['front_support_steps']>=int(perception.descent_front_support_confirmation_frames)).any(1)
        candidate=down['target_active'] & first_front & ~down['rear_complete']
        result=advance_rear_handoff(state['follow_pending'],state['follow_reference'],state['follow_lower'],
            state['follow_known'],state['follow_support_frames'],state['follow_age'],descent,candidate,
            down['reference_world_xy'],down['target_lower_z'],wheels[:,2:,:2],bottom[:,2:],supported[:,2:],
            torch.stack((torch.cos(yaw),torch.sin(yaw)),1),float(env.step_dt),
            int(perception.descent_rear_support_confirmation_frames)*float(env.step_dt),
            float(perception.wheel_radius+perception.front_margin),float(perception.upper_support_tolerance))
        for key,value in zip(('follow_pending','follow_reference','follow_lower','follow_known','follow_support_frames','follow_age'),result):
            state[key][dirty]=value[dirty]
        pending=state['follow_pending'].any(1)
        completed=state['descent_completed_seen'] | (descent & down['completion_event'])
        completed |= descent & state['follow_known'] & ~pending
        state['descent_completed_seen'][dirty]=completed[dirty]
        support_active=descent & (state['seen'] | state['descent_seen'] | pending | completed)
        wheel_y=-torch.sin(yaw)[:,None]*wheel_delta[...,0]+torch.cos(yaw)[:,None]*wheel_delta[...,1]
        reference_height,height_valid=loaded_support_plane(wheel_x,bottom,supported)
        four,shape,_,age,support_cost=four_wheel_support_quality(
            torch.stack((wheel_x,wheel_y),-1),
            env.scene.sensors['contact_forces'].data.net_forces_w[:,state['force_ids']],
            support_active,state['four_support_missing_age'],float(env.step_dt),
            cfg.descent_min_support_length_m,cfg.descent_min_support_width_m,cfg.support_force_n,
            cfg.descent_support_grace_s,cfg.descent_support_ramp_s,
            root[:,2]-reference_height,height_valid,cfg.descent_min_body_clearance_m,cfg.descent_clearance_scale_m)
        state['four_support_missing_age'][dirty]=age[dirty]
        support_frames=torch.where(four,state['four_support_frames']+1,0)
        state['four_support_frames'][dirty]=support_frames[dirty]
        four_confirmed=support_frames*float(env.step_dt)>=cfg.descent_four_support_confirmation_s
        flat=descent & completed & ~pending & four_confirmed & (spread<=cfg.level_tolerance_m) & level
        frames=torch.where(flat,state['descent_flat_frames']+1,0)
        state['descent_flat_frames'][dirty]=frames[dirty]
        confirmed=frames*float(env.step_dt)>=cfg.descent_flat_confirmation_s
        # Scanner loss or a future high face must not erase an unfinished
        # rear transfer. Current contact validity remains a separate quantity.
        armed=descent & (state['descent_seen'] | edges['down'] | pending) & ~confirmed
        armed &= pending | (~edges['blocked'] & ~edges['up'])
        state['descent_seen'][dirty]=armed[dirty]
        following=descent & state['descent_seen']
        latch=torch.where(descent,confirmed,state['latched'])
        blend=torch.where(descent,torch.where(confirmed,
            (previous_blend+env.step_dt/cfg.blend_s).clamp_max(1),0.),state['blend'])
        state['latched'][dirty]=latch[dirty];state['blend'][dirty]=blend[dirty]
        recovery=state['blend']*(count>=2).float()*torch.where(level_support,1.,cfg.straddling_restore_scale)
        level_recovery=state['blend']*level_support.float()
    knee_cost, knee_angle, knee_valid = knee_geometry_cost(
        robot.data.body_pos_w[:,state['hips']],robot.data.body_pos_w[:,state['knees']],wheels[:,2:],
        cfg.rear_knee_min_deg,cfg.rear_knee_max_deg,cfg.rear_knee_scale_deg)
    thigh_cost, thigh_angle, thigh_valid = upper_leg_body_angle_cost(
        robot.data.body_pos_w[:,state['hips']],robot.data.body_pos_w[:,state['knees']],
        robot.data.root_quat_w,cfg.rear_thigh_min_body_angle_deg,cfg.rear_thigh_angle_scale_deg)
    joint_deviation=robot.data.joint_pos[:,state['legs']]-robot.data.default_joint_pos[:,state['legs']]
    loaded_descent=following&(count>=2)
    support_plane,plane_valid=loaded_support_plane(wheel_x,bottom,supported)
    body_cost,body_clearance,body_valid=descent_body_clearance_cost(
        root[:,2],support_plane,torch.where(plane_valid,count,0),following,
        cfg.descent_min_body_clearance_m,cfg.descent_clearance_scale_m)
    compact_cost=leg_compaction_cost(joint_deviation,.65,.35)*loaded_descent.float()
    swing_cost=torch.zeros_like(root[:,0])
    if repair:
        swing_cost=unloaded_rear_pose_cost(state['follow_pending'],supported[:,2:],state['follow_age'],
            knee_angle,knee_valid,thigh_angle,thigh_valid,rear_reach,cfg.rear_swing_grace_s,cfg.rear_swing_ramp_s,
            cfg.rear_swing_min_knee_deg,cfg.rear_swing_min_thigh_deg,cfg.rear_free_reach_m,cfg.rear_reach_scale_m)
    values = dict(recovery=recovery, level_recovery=level_recovery, ascent=ascent, descent=descent,
                  slope_active=slope_active,
                  clearance=root[:, 2]-support_z, supported_count=count,
                  support_spread=spread, rear_reach=rear_reach,
                  descent_body_clearance=body_clearance,descent_body_valid=body_valid,
                  descent_body_cost=body_cost,descent_compaction_cost=compact_cost,
                  rear_swing_cost=swing_cost,
                  descent_joint_deviation=joint_deviation.abs().mean(1),
                  rear_active=following & (level_recovery < 1), edge_visible=edge,
                  pitch_cost=pitch_cost, pitch=pitch, support_pitch=support_pitch,
                  pitch_valid=pitch_valid,
                  knee_cost=(knee_cost*supported[:,2:]).sum(1)/supported[:,2:].sum(1).clamp_min(1),
                  knee_angle=knee_angle,knee_valid=knee_valid & supported[:,2:],
                  thigh_cost=thigh_cost,thigh_angle=thigh_angle,thigh_valid=thigh_valid & supported[:,2:],
                  knee_active=following & (level_recovery<1),
                  pending_rear=descent & base['descent']['target_active']
                      & base['descent']['front_complete'] & ~base['descent']['rear_complete'])
    if repair:
        values['pending_rear']=descent & state['follow_pending'].any(1)
        values.update(four_support_active=support_active,four_support_valid=four,
                      four_support_confirmed=four_confirmed,four_support_shape=shape,
                      four_support_cost=support_cost)
    deviation = (robot.data.joint_pos[:, state['legs']]-robot.data.default_joint_pos[:, state['legs']]).abs()
    values['exit_pose_cost'] = ((deviation-cfg.exit_joint_slack_rad).clamp_min(0)/.5).square().mean(1).clamp_max(4)*recovery
    for key, value in values.items():
        if key not in state:
            state[key] = torch.zeros_like(value)
        state[key][dirty] = value[dirty]
    state['last_step'][dirty] = step
    # Stored until the environment's post-step hook; Isaac resets extras/log
    # during episode resets, which otherwise discards reward-side diagnostics.
    log = {}
    state['metrics'] = log
    for direction, mask in (('ascent', ascent), ('descent', descent)):
        active = mask & state['latched']
        denom = active.sum().clamp_min(1)
        prefix = f'Transition/{direction}'
        log[prefix+'/exit_active_fraction'] = active.float().sum()/mask.sum().clamp_min(1)
        log[prefix+'/exit_active_envs'] = active.sum().float()
        log[prefix+'/clearance_m'] = torch.where(active, state['clearance'], 0.).sum()/denom
        log[prefix+'/low_clearance_fraction'] = (active & (state['clearance'] < cfg.min_clearance_m)).sum()/denom
        log[prefix+'/restore_blend'] = (state['blend']*active).sum()/denom
        log[prefix+'/joint_pose_cost'] = (state['exit_pose_cost']*active).sum()/denom
    log['Transition/descent/rear_pending_fraction'] = state['pending_rear'].sum()/descent.sum().clamp_min(1)
    slope_mask=slope_active|state['latched']&incline_terrain
    log['Transition/slope/recovery_active_fraction']=(state['latched']&incline_terrain).float().sum()/incline_terrain.sum().clamp_min(1)
    log['Transition/slope/restore_blend']=torch.where(slope_mask,state['blend'],0.).sum()/slope_mask.sum().clamp_min(1)
    log['Transition/descent/edge_armed_fraction'] = state['descent_seen'].sum()/descent.sum().clamp_min(1)
    log['Transition/descent/drag_constraint_active_fraction'] = state['rear_active'].sum()/descent.sum().clamp_min(1)
    log['Transition/descent/rear_reach_m'] = torch.where(descent[:, None], rear_reach, 0.).sum()/(2*descent.sum().clamp_min(1))
    pitch_mask = state['rear_active'] & pitch_valid
    log['Transition/descent/pitch_excess_cost'] = (pitch_cost*pitch_mask).sum()/pitch_mask.sum().clamp_min(1)
    log['Transition/descent/pitch_valid_envs'] = pitch_mask.sum().float()
    log['Transition/descent/pitch_relative_to_support_rad'] = torch.where(pitch_mask, pitch-support_pitch, 0.).sum()/pitch_mask.sum().clamp_min(1)
    body_mask=following&body_valid
    log['Transition/descent/body_clearance_m']=torch.where(body_mask,body_clearance,0.).sum()/body_mask.sum().clamp_min(1)
    log['Transition/descent/body_low_clearance_fraction']=((body_clearance<cfg.descent_min_body_clearance_m)&body_mask).sum()/body_mask.sum().clamp_min(1)
    log['Transition/descent/body_clearance_valid_envs']=body_mask.sum().float()
    log['Transition/descent/all_leg_compaction_cost']=(compact_cost*loaded_descent.float()).sum()/loaded_descent.sum().clamp_min(1)
    log['Transition/descent/all_leg_joint_deviation_rad']=(joint_deviation.abs().mean(1)*loaded_descent.float()).sum()/loaded_descent.sum().clamp_min(1)
    for side,i in (('hl',0),('hr',1)):
        mask=state['knee_active'] & knee_valid[:,i]
        log[f'Transition/rear_knee/{side}_angle_deg']=torch.where(mask,knee_angle[:,i],0.).sum()/mask.sum().clamp_min(1)
        log[f'Transition/rear_knee/{side}_outside_range_fraction']=((knee_cost[:,i]>0)&mask).sum()/mask.sum().clamp_min(1)
        log[f'Transition/rear_knee/{side}_valid_envs']=mask.sum().float()
        tmask=state['knee_active'] & thigh_valid[:,i]
        log[f'Transition/rear_thigh/{side}_angle_deg']=torch.where(tmask,thigh_angle[:,i],0.).sum()/tmask.sum().clamp_min(1)
        log[f'Transition/rear_thigh/{side}_tucked_fraction']=((thigh_cost[:,i]>0)&tmask).sum()/tmask.sum().clamp_min(1)
    log['Transition/unsupported_edge_fraction']=edges['blocked'].float().mean()
    landing=base['landing'];target=ascent & landing['target_active']
    log['Transition/ascent/target_active_envs']=target.sum().float()
    log['Transition/ascent/target_scan_missing_envs']=(target & (landing['target_lost_steps']>0)).sum().float()
    skipped=landing.get('skipped_tread_loaded',torch.zeros_like(root[:,0]))
    log['Transition/ascent/skipped_tread_loaded_fraction']=(skipped*target).sum()/target.sum().clamp_min(1)
    bypass=landing.get('entry_bypass_event',torch.zeros_like(ascent))
    log['Transition/ascent/first_tread_bypass_events']=(bypass&ascent).sum().float()
    return state


def recovery_clearance_cost(env):
    state = transition_state(env)
    cfg = env.cfg.v11_platform_transition
    deficit = ((cfg.min_clearance_m-state['clearance']).clamp_min(0)/cfg.clearance_scale_m).square()
    return deficit.clamp_max(4) * state['level_recovery']


def rear_drag_cost(env):
    state = transition_state(env)
    cfg = env.cfg.v11_platform_transition
    excess = ((state['rear_reach']-cfg.rear_free_reach_m).clamp_min(0)/cfg.rear_reach_scale_m).square()
    # Smooth bounded envelope, no new termination or prescribed L/R sequence.
    cost = (excess/(1+excess)).mean(1)
    return cost * state['rear_active'].float()


def excessive_descent_pitch_cost(env):
    state = transition_state(env)
    return state['pitch_cost'] * state['rear_active'].float()


def descent_body_collapse_cost(env):
    return transition_state(env)['descent_body_cost']


def descent_all_leg_compaction_cost(env):
    return transition_state(env)['descent_compaction_cost']


def rear_swing_cost(env):
    return transition_state(env)['rear_swing_cost']


def descent_four_support_cost(env):
    state=transition_state(env)
    return state.get('four_support_cost',torch.zeros(env.num_envs,device=env.device))


def rear_knee_cost(env):
    state=transition_state(env)
    return state['knee_cost']*state['knee_active'].float()


def rear_thigh_cost(env):
    state=transition_state(env)
    # Do not restrict a freely swinging leg with a stance envelope.
    loaded=state['thigh_valid']
    return (state['thigh_cost']*loaded).sum(1)/loaded.sum(1).clamp_min(1)*state['knee_active'].float()


def recovery_rear_posture_cost(env):
    state=transition_state(env)
    # Once level, return to the robot's nominal joint pose. A stair-only
    # 80--140 degree knee envelope can conflict with the nominal flat pose.
    robot=env.scene['robot'];ids=state['legs'][4:]
    error=(robot.data.joint_pos[:,ids]-robot.data.default_joint_pos[:,ids]).abs()
    slack=env.cfg.v11_platform_transition.exit_joint_slack_rad
    return ((error-slack).clamp_min(0)/.5).square().mean(1).clamp_max(4)*state['level_recovery']


def stair_skip_cost(env):
    """Loaded landing above the locked next tread; not a swing-height penalty."""
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    landing=v11_state(env)['landing'];state=transition_state(env)
    value=landing.get('skipped_tread_loaded',torch.zeros(env.num_envs,device=env.device))
    if getattr(env.cfg.v11_platform_transition,'first_swing_envelope',False):
        # Initial landing already settled by the selected first-swing ledger.
        value=value*landing['first_tread_completed'].float()
    return value*state['ascent'].float()


def first_tread_bypass_cost(env):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    landing=v11_state(env)['landing'];state=transition_state(env)
    value=landing.get('entry_bypass_event',torch.zeros(env.num_envs,dtype=torch.bool,device=env.device))
    return (value&state['ascent']).float()/env.step_dt


def descent_stance_quality(env):
    """Loaded descent only: reduce tracking for collapse/tucking, not slope pitch."""
    state=transition_state(env)
    severity=rear_thigh_cost(env)+state['descent_body_cost']
    if getattr(env.cfg.v11_platform_transition,'stair_credit_transfer_repair',False):
        severity=severity+rear_knee_cost(env)+rear_drag_cost(env)+excessive_descent_pitch_cost(env)
        severity=severity+state['descent_compaction_cost']+state['rear_swing_cost']
        severity=severity+state.get('four_support_cost',torch.zeros_like(severity))
    floor=env.cfg.v11_platform_transition.tracking_floor
    value=torch.where(state['descent']&state['knee_active'],floor+(1-floor)*torch.exp(-severity),1.)
    active=state['descent']&state['knee_active']
    state.setdefault('metrics',{})['Transition/descent/stance_tracking_quality']=torch.where(active,value,0.).sum()/active.sum().clamp_min(1)
    state['metrics']['Transition/descent/stance_tracking_active_envs']=active.sum().float()
    return value


def top_front_unnecessary_lift_cost(env):
    """Discourage front re-lift after both front wheels supported the top.

    Both front wheels remain free until they have reached the top. This is a
    soft cost, inactive if a new edge/high face is visible.
    """
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    v11_state(env);transition=transition_state(env)
    robot=env.scene['robot'];wheels=robot.data.body_pos_w[:,env._v11_front_body_ids]
    forces=env.scene.sensors['contact_forces'].data.net_forces_w[:,env._v11_front_contact_ids]
    bottom=wheels[...,2]-float(env.cfg.v11_perception.wheel_radius)
    loaded=forces[...,2]>env.cfg.v11_platform_transition.support_force_n
    if 'top_front_confirmed' not in transition:
        transition['top_front_confirmed']=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
        transition['top_front_frames']=torch.zeros(env.num_envs,device=env.device,dtype=torch.long)
        transition['top_front_height']=torch.zeros(env.num_envs,device=env.device)
    phase=transition['ascent']&transition['seen']&transition['latched']
    same_plane=loaded.all(1)&((bottom[:,0]-bottom[:,1]).abs()<.035)
    transition['top_front_frames']=torch.where(phase&same_plane,transition['top_front_frames']+1,0)
    confirmed=phase&(transition['top_front_frames']*float(env.step_dt)>=.06)
    new_confirmed=confirmed&~transition['top_front_confirmed']
    transition['top_front_height']=torch.where(new_confirmed,bottom.mean(1),transition['top_front_height'])
    transition['top_front_confirmed'] &= phase
    transition['top_front_confirmed'] |= confirmed
    relative=bottom-transition['top_front_height'][:,None]
    supported=(relative.abs()<.04)&loaded
    rear_bottom=robot.data.body_pos_w[:,env._v11_rear_body_ids,2]-float(env.cfg.v11_perception.wheel_radius)
    rear_not_on_top=(rear_bottom<transition['top_front_height'][:,None]-.06).any(1)
    active=phase&transition['top_front_confirmed']&rear_not_on_top
    cost=((relative-.06).clamp_min(0)/.15).square().clamp_max(1)
    value=(cost*(~supported).float()).mean(1)*active.float()
    transition['metrics']['Transition/ascent/top_front_hold_active_envs']=active.sum().float()
    transition['metrics']['Transition/ascent/top_front_unnecessary_lift_cost']=value.sum()/active.sum().clamp_min(1)
    return value


def posture_quality(drag, pitch_cost, clearance_cost, floor=.25):
    """Keep learning signal, but deny full tracking credit for poor posture."""
    severity = drag + pitch_cost + clearance_cost
    return floor + (1-floor)*torch.exp(-severity)


def tracking_quality(env):
    state = transition_state(env)
    descent=state['descent_body_cost']+state['descent_compaction_cost']
    value = posture_quality(rear_drag_cost(env)+rear_knee_cost(env)+stair_skip_cost(env), excessive_descent_pitch_cost(env)+descent,
                            recovery_clearance_cost(env)+state['exit_pose_cost'],
                            env.cfg.v11_platform_transition.tracking_floor)
    state.setdefault('metrics', {})['Transition/tracking_quality_mean'] = value.mean()
    return value




def posture_track_linear(env, **kwargs):
    from .tasks.manager_based.locomotion.velocity.mdp.rewards import track_lin_vel_xy_exp
    return track_lin_vel_xy_exp(env, **kwargs)*descent_stance_quality(env)


def posture_track_yaw(env, **kwargs):
    from .tasks.manager_based.locomotion.velocity.mdp.rewards import track_ang_vel_z_exp
    return track_ang_vel_z_exp(env, **kwargs)*tracking_quality(env)


def posture_forward_progress(env, **kwargs):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_world_forward_progress_reward
    value=v11_world_forward_progress_reward(env, **kwargs)*descent_stance_quality(env)
    state=transition_state(env)
    if not getattr(env.cfg.v11_platform_transition,'stair_credit_transfer_repair',False):
        return value
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    landing=v11_state(env)['landing']
    window=landing.get('first_tread_window',torch.zeros(env.num_envs,dtype=torch.bool,device=env.device))
    bypass=landing.get('entry_bypass_event',torch.zeros_like(window))
    factor=b1_route_progress_credit(window,bypass)
    factor=torch.where(state['ascent'],factor,torch.ones_like(factor))
    state.setdefault('metrics',{})['Transition/ascent/b1_route_progress_credit_scale']=torch.where(
        state['ascent'],factor,0.).sum()/state['ascent'].sum().clamp_min(1)
    return value*factor


def recovery_joint_cost(env, **kwargs):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_phase_relaxed_front_joint_pos_penalty
    original = v11_phase_relaxed_front_joint_pos_penalty(env, **kwargs)
    restored_kwargs = dict(kwargs, sensor_cfg=None, active_scale=1.0, descent_rear_active_scale=1.0)
    restored = v11_phase_relaxed_front_joint_pos_penalty(env, **restored_kwargs)
    blend = transition_state(env)['recovery']
    return original*(1-blend) + restored*blend


def recovery_orientation_cost(env, **kwargs):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_phase_flat_orientation_l2
    original = v11_phase_flat_orientation_l2(env, **kwargs)
    restored = env.scene['robot'].data.projected_gravity_b[:, :2].square().sum(1)
    blend = transition_state(env)['level_recovery']
    return original*(1-blend) + restored*blend
