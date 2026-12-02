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
    seed,_=l1_credit_contract(landing['first_completion_event'],landing['landing_event'],
        landing['simultaneous_completion_event'],allow_simultaneous_front=not strict)
    return seed.float()/float(env.step_dt)


def post_l1_physical_completion_reward(env,sensor_cfg=None):
    if sensor_cfg is None:
        from isaaclab.managers import SceneEntityCfg
        sensor_cfg=SceneEntityCfg('v10_pgtt_scanner')
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    landing=v11_state(env,sensor_cfg=sensor_cfg)['landing']
    # Geometry and the task's gait rule have already accepted these events.
    strict=bool(getattr(env.cfg.v11_perception,'strict_stair_step_order',False))
    _,event=l1_credit_contract(landing['first_completion_event'],landing['landing_event'],
        landing['simultaneous_completion_event'],allow_simultaneous_front=not strict)
    return event.float()/float(env.step_dt)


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


def descent_phase(previous, level_frames, descending, down_edge, target_active,
                  pending_rear, level_supported, clear_view, incompatible, dt,
                  confirmation_s=.12):
    """0 outside, 1 traversal, 2 rear handoff, 3 confirmed flat recovery.

    Locked rear handoff wins over forward-map disappearance or a future face.
    Flat exit needs continuous four-wheel level evidence, not missing B bits.
    """
    pending = descending & pending_rear
    encountered = descending & (down_edge | target_active) & ~incompatible
    retain = descending & ((previous == 1) | (previous == 2)) & ~incompatible
    active = pending | encountered | retain
    candidate = active & ~pending & level_supported & clear_view & ~incompatible
    frames = torch.where(candidate, level_frames + 1, torch.zeros_like(level_frames))
    confirmed = candidate & (frames * dt >= confirmation_s)
    phase = torch.zeros_like(previous)
    phase = torch.where(active, 1, phase)
    phase = torch.where(pending, 2, phase)
    phase = torch.where(confirmed | ((previous == 3) & descending & ~encountered & ~pending & ~incompatible), 3, phase)
    return phase, frames


def ascent_credit_scale(ascent, bypassed, first_completed, level_recovery, scale):
    """Deny full motion credit after a confirmed bypass, never on approach.

    Restore smoothly on confirmed level recovery. A physical target resync
    cannot erase the entry violation or manufacture first-tread completion.
    """
    if not 0.0 < scale <= 1.0:
        raise ValueError('Ascent motion-credit scale must be in (0, 1]')
    violated = ascent & bypassed & ~first_completed
    value = scale + (1-scale)*level_recovery.clamp(0, 1)
    return torch.where(violated, value, torch.ones_like(value))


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


def segment_distance(a, b, c, d):
    """Batched 3D finite-segment distance, including parallel/point segments."""
    u, v, w = b-a, d-c, a-c
    aa, bb, cc = (u*u).sum(-1), (u*v).sum(-1), (v*v).sum(-1)
    dd, ee = (u*w).sum(-1), (v*w).sum(-1)
    det = aa*cc-bb.square()
    s = (bb*ee-cc*dd)/det.clamp_min(1e-12)
    t = (aa*ee-bb*dd)/det.clamp_min(1e-12)
    interior = (det > 1e-10*aa*cc) & (aa > 1e-12) & (cc > 1e-12) & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    candidate = (w+s[...,None]*u-t[...,None]*v).square().sum(-1)
    candidate = torch.where(interior, candidate, torch.full_like(candidate, torch.inf))
    def point_segment(p, x, y):
        delta = y-x
        fraction = ((p-x)*delta).sum(-1)/delta.square().sum(-1).clamp_min(1e-12)
        return (p-x-fraction.clamp(0,1)[...,None]*delta).square().sum(-1)
    choices = torch.stack((candidate, point_segment(a,c,d), point_segment(b,c,d),
                           point_segment(c,a,b), point_segment(d,a,b)), -1)
    return choices.amin(-1).clamp_min(0).sqrt()


def same_side_leg_clearance(hips, knees, wheels, radius=.025):
    """FL/FR/HL/HR joint-origin capsules, NOT exact collision-mesh distance.

    Check all four thigh/shank combinations for each ipsilateral front/rear
    pair. 3D separation preserves valid lateral staggering and swing freedom.
    """
    if radius <= 0:
        raise ValueError('Proxy capsule radius must be positive')
    if hips.shape != knees.shape or hips.shape != wheels.shape or hips.shape[-2:] != (4,3):
        raise ValueError('Expected aligned [N,4,3] hip/knee/wheel positions')
    valid = torch.isfinite(torch.stack((hips,knees,wheels),-2)).all((-1,-2))
    pair_valid = valid[:,:2] & valid[:,2:]
    # Do not let an invalid FK sample contaminate rewards; report validity.
    hips,knees,wheels = (torch.nan_to_num(x,nan=0.,posinf=0.,neginf=0.) for x in (hips,knees,wheels))
    values = []
    for a,b in ((hips,knees),(knees,wheels)):
        for c,d in ((hips,knees),(knees,wheels)):
            values.append(segment_distance(a[:,:2],b[:,:2],c[:,2:],d[:,2:]))
    clearance = torch.stack(values,-1).amin(-1)-2*radius
    return torch.where(pair_valid,clearance,torch.zeros_like(clearance)),pair_valid


def leg_distance_cost(clearance, valid, active, margin=.04, scale=.04):
    """Bounded [0,1] cost; a dangerous pair cannot be averaged away."""
    if margin < 0 or scale <= 0:
        raise ValueError('Invalid leg-distance envelope')
    deficit = ((margin-clearance).clamp_min(0)/scale).square().clamp_max(1)
    return torch.where(valid,deficit,0.).amax(1)*active.float()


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
    for key in ('descent_phase', 'descent_level_frames'):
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
        all_hips, names = robot.find_bodies([s+'_hipy' for s in ('fl','fr','hl','hr')], preserve_order=True)
        if names != [s+'_hipy' for s in ('fl','fr','hl','hr')]:
            raise RuntimeError('Unresolved leg-clearance hip bodies')
        all_knees, names = robot.find_bodies([s+'_knee' for s in ('fl','fr','hl','hr')], preserve_order=True)
        if names != [s+'_knee' for s in ('fl','fr','hl','hr')]:
            raise RuntimeError('Unresolved leg-clearance knee bodies')
        leg_names = [f'{side}_{joint}_joint' for side in ('fl','fr','hl','hr') for joint in ('hipy','knee')]
        legs, names = robot.find_joints(leg_names, preserve_order=True)
        if names != leg_names:
            raise RuntimeError('Unresolved posture joints')
        n, device = env.num_envs, env.device
        state = dict(wheel_ids=wheel_ids, force_ids=force_ids, hips=hips, knees=knees, legs=legs,
                     all_hips=all_hips, all_knees=all_knees,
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
    ledger = base['descent']
    pending_rear = descent & ledger['target_active'] & ledger['front_complete'] & ~ledger['rear_complete']
    if 'descent_phase' not in state:
        state['descent_phase'] = torch.zeros_like(types)
        state['descent_level_frames'] = torch.zeros_like(types)
    phase, level_frames = descent_phase(
        state['descent_phase'], state['descent_level_frames'], descent, edges['down'],
        ledger['target_active'], pending_rear,
        (count == 4) & (spread <= cfg.level_tolerance_m) & ledger['sequence_started'],
        level, edges['blocked'] | edges['up'], env.step_dt,
        getattr(cfg, 'descent_level_confirmation_s', .12))
    state['descent_phase'][dirty] = phase[dirty]
    state['descent_level_frames'][dirty] = level_frames[dirty]
    following = (phase == 1) | (phase == 2)
    state['descent_seen'][dirty] = (phase > 0)[dirty]
    # Missing forward geometry must not restore flat constraints mid-handoff.
    # Start the existing blend ramp only AFTER confirmed exit; do not let it
    # pre-accumulate behind the gate and jump straight to full restoration.
    waiting = descent & (phase != 3)
    state['blend'][dirty] = torch.where(waiting, 0., state['blend'])[dirty]
    level_recovery = state['blend'] * level_support.float()
    recovery = state['blend'] * (count >= 2).float() * torch.where(level_support, 1., cfg.straddling_restore_scale)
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
    leg_clearance, leg_valid = same_side_leg_clearance(
        robot.data.body_pos_w[:,state['all_hips']], robot.data.body_pos_w[:,state['all_knees']], wheels,
        getattr(cfg,'leg_proxy_radius_m',.025))
    # Collision avoidance applies to swing as well as stance; no joint-angle
    # or support requirement. Terrain phase alone scopes it away from ascent.
    distance_cost = leg_distance_cost(leg_clearance,leg_valid,following,
        getattr(cfg,'leg_clearance_margin_m',.04),getattr(cfg,'leg_clearance_scale_m',.04))
    values = dict(recovery=recovery, level_recovery=level_recovery, ascent=ascent, descent=descent,
                  slope_active=slope_active,
                  clearance=root[:, 2]-support_z, supported_count=count,
                  support_spread=spread, rear_reach=rear_reach,
                  descent_body_clearance=body_clearance,descent_body_valid=body_valid,
                  descent_body_cost=body_cost,descent_compaction_cost=compact_cost,
                  leg_clearance=leg_clearance,leg_clearance_valid=leg_valid,
                  descent_leg_distance_cost=distance_cost,
                  descent_joint_deviation=joint_deviation.abs().mean(1),
                  rear_active=following, edge_visible=edge,
                  pitch_cost=pitch_cost, pitch=pitch, support_pitch=support_pitch,
                  pitch_valid=pitch_valid,
                  knee_cost=(knee_cost*supported[:,2:]).sum(1)/supported[:,2:].sum(1).clamp_min(1),
                  knee_angle=knee_angle,knee_valid=knee_valid & supported[:,2:],
                  thigh_cost=thigh_cost,thigh_angle=thigh_angle,thigh_valid=thigh_valid & supported[:,2:],
                  knee_active=following, pending_rear=pending_rear)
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
    for i,side in enumerate(('left','right')):
        valid = following & leg_valid[:,i]
        denom = valid.sum().clamp_min(1)
        log[f'Transition/descent/leg_{side}_proxy_clearance_m'] = torch.where(valid,leg_clearance[:,i],0.).sum()/denom
        log[f'Transition/descent/leg_{side}_near_fraction'] = ((leg_clearance[:,i]<getattr(cfg,'leg_clearance_margin_m',.04)) & valid).sum()/denom
        log[f'Transition/descent/leg_{side}_valid_fraction'] = valid.sum()/following.sum().clamp_min(1)
    log['Transition/descent/leg_distance_cost'] = distance_cost.sum()/following.sum().clamp_min(1)
    for name, code in (('traverse', 1), ('handoff', 2), ('flat_recovery', 3)):
        log[f'Transition/descent/phase_{name}_fraction'] = (phase == code).sum()/descent.sum().clamp_min(1)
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


def descent_leg_distance_cost(env):
    return transition_state(env)['descent_leg_distance_cost']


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
    if getattr(env.cfg.v11_perception, 'enable_stair_skip_event_credit', False):
        return landing['target_skip_event'].float()*state['ascent'].float()/env.step_dt
    value=landing.get('skipped_tread_loaded',torch.zeros(env.num_envs,device=env.device))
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
    # Event impulses are reward settlements, not a continuous posture severity.
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    skipped = v11_state(env)['landing'].get('skipped_tread_loaded', torch.zeros_like(state['blend']))
    value = posture_quality(rear_drag_cost(env)+rear_knee_cost(env)+skipped*state['ascent'], excessive_descent_pitch_cost(env)+descent,
                            recovery_clearance_cost(env)+state['exit_pose_cost'],
                            env.cfg.v11_platform_transition.tracking_floor)
    state.setdefault('metrics', {})['Transition/tracking_quality_mean'] = value.mean()
    return value


def ascent_motion_credit(env, progress=False):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
    state = transition_state(env)
    if not getattr(env.cfg.v11_perception, 'enable_stair_skip_event_credit', False):
        return torch.ones_like(state['blend'])
    landing = v11_state(env)['landing']
    cfg = env.cfg.v11_platform_transition
    scale = cfg.ascent_skip_progress_scale if progress else cfg.ascent_skip_tracking_scale
    value = ascent_credit_scale(state['ascent'], landing.get('entry_bypass_paid', torch.zeros_like(state['ascent'])),
                                landing['first_tread_completed'], state['level_recovery'], scale)
    name = 'progress' if progress else 'linear'
    mask = state['ascent']
    state['metrics'][f'Transition/ascent/{name}_credit_scale'] = torch.where(mask, value, 0.).sum()/mask.sum().clamp_min(1)
    state['metrics']['Transition/ascent/first_tread_completed_fraction'] = (landing['first_tread_completed'] & mask).sum()/mask.sum().clamp_min(1)
    state['metrics']['Transition/ascent/target_skip_events'] = (landing['target_skip_event'] & mask).sum().float()
    return value


def posture_track_linear(env, **kwargs):
    from .tasks.manager_based.locomotion.velocity.mdp.rewards import track_lin_vel_xy_exp
    return track_lin_vel_xy_exp(env, **kwargs)*descent_stance_quality(env)*ascent_motion_credit(env)


def posture_track_yaw(env, **kwargs):
    from .tasks.manager_based.locomotion.velocity.mdp.rewards import track_ang_vel_z_exp
    return track_ang_vel_z_exp(env, **kwargs)*tracking_quality(env)


def posture_forward_progress(env, **kwargs):
    from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_world_forward_progress_reward
    return v11_world_forward_progress_reward(env, **kwargs)*descent_stance_quality(env)*ascent_motion_credit(env, progress=True)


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
