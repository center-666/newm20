"""Scan-grounded, per-riser and per-wheel anti-collision for up/down stairs.

Every stair face visible in the perfect scan has a vertical span and an index
relative to the start platform. Current contact forces are classified against
that face's normal. Completed/dirty faces remain latched through the episode.
Gravel, slopes and high-platform jump tasks do not enter this stair ledger.
"""
from __future__ import annotations

import torch

from spec import RISER_GUARD as CFG, STAIR_HEIGHTS, column_names
from contact_rules import classify_riser_contact
from local_terrain import local_context,labels_at,STAIR
from spec import TRANSITION_LAYOUTS

WHEELS = ("fl_wheel","fr_wheel","hl_wheel","hr_wheel")


def scan_riser_edges(hits, origins, step_height, nx, ny, ordering="xy",axis_hint=None):
    """Extract all adjacent scan height jumps; no nominal tread approximation."""
    if hits.shape[1] != nx*ny:
        raise ValueError(f"Perfect scan shape {hits.shape} does not match {nx}x{ny}.")
    if ordering not in ("xy","yx"):
        raise ValueError(f"Unsupported grid ordering: {ordering}")
    first, second = (ny,nx) if ordering == "xy" else (nx,ny)
    grid = hits.reshape(hits.shape[0],first,second,3)
    one = torch.cat((grid[:,:-1,:,:].reshape(hits.shape[0],-1,3),
                     grid[:,:,:-1,:].reshape(hits.shape[0],-1,3)),dim=1)
    two = torch.cat((grid[:,1:,:,:].reshape(hits.shape[0],-1,3),
                     grid[:,:,1:,:].reshape(hits.shape[0],-1,3)),dim=1)
    finite = torch.isfinite(one).all(-1) & torch.isfinite(two).all(-1)
    one, two = torch.nan_to_num(one),torch.nan_to_num(two)
    lower = torch.minimum(one[:,:,2],two[:,:,2])
    upper = torch.maximum(one[:,:,2],two[:,:,2])
    delta = upper-lower
    xy = (one[:,:,:2]+two[:,:,:2])/2
    local = xy-origins[:,None,:2]
    # These inherited terrains have square, concentric stair faces. Select
    # the actual world X/Y face normal, rather than the rotated scan axis.
    axis = local.abs().argmax(-1)
    if axis_hint is not None:
        axis = torch.where(axis_hint[:,None]>=0,axis_hint[:,None],axis)
    sign = torch.where(local.gather(-1,axis[...,None]).squeeze(-1) >= 0,1.0,-1.0)
    normal = torch.zeros_like(xy).scatter_(-1,axis[...,None],sign[...,None])
    delta_xy = two[...,:2]-one[...,:2]
    high_sign = torch.where(((two[...,2]-one[...,2])*(delta_xy*normal).sum(-1))>=0,1.0,-1.0)
    high_direction = normal*high_sign[...,None]
    height = step_height[:,None]
    span = torch.maximum((upper-origins[:,None,2]).abs(),(lower-origins[:,None,2]).abs())
    index = torch.round(span/height.clamp(min=0.01)).long()-1
    valid = finite & ((delta-height).abs() < 0.015) & (index >= 0) & (index < CFG["max_risers"])
    return dict(xy=xy,normal=normal,high_direction=high_direction,lower=lower,upper=upper,index=index,valid=valid)


def nearest_riser(wheels, edges, enabled,motion=None):
    """Find the local face for each wheel, including a just-crossed face."""
    dx = edges["xy"][:,None,:,0]-wheels[:,:,None,0]
    dy = edges["xy"][:,None,:,1]-wheels[:,:,None,1]
    normals = edges["normal"][:,None,:,:].expand(-1,wheels.shape[1],-1,-1)
    if motion is not None:
        high = edges["high_direction"][:,None,:,:]
        projection = (motion[:,:,None,:]*high).sum(-1)
        normals = high*torch.where(projection>=0,1.0,-1.0)[...,None]
    nx,ny = normals[...,0],normals[...,1]
    gap = dx*nx+dy*ny-CFG["wheel_radius_m"]
    lateral = (-dx*ny+dy*nx).abs()
    usable = (edges["valid"][:,None,:] & enabled[:,None,None] &
              (lateral <= CFG["lateral_match_m"]) & (gap >= -0.30) &
              (gap <= CFG["encounter_distance_m"]))
    if motion is not None:usable &= projection.abs()>0.30
    # A nearby lateral grid sample is preferable to a distant point on the
    # same face; both face index and normal remain tied to physical geometry.
    score = gap.abs()+0.05*lateral
    selected = torch.where(usable,score,torch.full_like(score,1e6)).argmin(-1)
    valid = usable.gather(2,selected[...,None]).squeeze(-1)
    result = {"valid":valid,"gap":gap.gather(2,selected[...,None]).squeeze(-1)}
    for name in ("index","lower","upper"):
        result[name] = edges[name].gather(1,selected)
    for name in ("xy",):
        result[name] = edges[name].gather(1,selected[...,None].expand(-1,-1,2))
    result["normal"] = normals.gather(2,selected[...,None,None].expand(-1,-1,1,2)).squeeze(2)
    if motion is not None:
        result["ascending"] = projection.gather(2,selected[...,None]).squeeze(-1)>=0
    return result


class RiserLedger:
    def __init__(self,count,device):
        shape = (count,4,CFG["max_risers"])
        self.encountered = torch.zeros(shape,dtype=torch.bool,device=device)
        self.collided = torch.zeros_like(self.encountered)
        self.severe = torch.zeros_like(self.encountered)
        self.crossed = torch.zeros_like(self.encountered)
        self.clean_paid = torch.zeros_like(self.encountered)
        self.pre_cross_seen = torch.zeros_like(self.encountered)
        self.support_time = torch.zeros(shape,device=device)
        self.edge_xy = torch.zeros((*shape,2),device=device)
        self.normal = torch.zeros_like(self.edge_xy)
        self.target_z = torch.zeros(shape,device=device)
        self.previous_face = torch.zeros((count,4),dtype=torch.bool,device=device)
        self.previous_index = torch.full((count,4),-1,dtype=torch.long,device=device)
        self.previous_severe = torch.zeros_like(self.previous_face)
        self.face_events = torch.zeros(shape,device=device)
        self.ground_support_frames = torch.zeros(shape,device=device)
        self.tread_support_frames = torch.zeros(shape,device=device)

    def reset(self,ids):
        for name,value in vars(self).items():
            value[ids] = -1 if name == "previous_index" else 0

    def update(self,edge,wheels,velocity,forces,enabled,ascending,dt):
        index = edge["index"].clamp(0,CFG["max_risers"]-1)
        batch = torch.arange(wheels.shape[0],device=wheels.device)[:,None].expand(-1,4)
        wheel = torch.arange(4,device=wheels.device)[None,:].expand(wheels.shape[0],-1)
        slot = (batch,wheel,index)
        new = edge["valid"] & enabled[:,None] & ~self.encountered[slot]
        self.edge_xy[slot] = torch.where(new[...,None],edge["xy"],self.edge_xy[slot])
        self.normal[slot] = torch.where(new[...,None],edge["normal"],self.normal[slot])
        ascent = ascending[:,None].expand_as(edge["valid"]) if ascending.ndim == 1 else ascending
        target = torch.where(ascent,edge["upper"],edge["lower"])
        self.target_z[slot] = torch.where(new,target,self.target_z[slot])
        self.pre_cross_seen[slot] |= new & (edge["gap"] >= -0.02)
        self.encountered[slot] |= new
        contact = classify_riser_contact(wheels,forces,edge,ascending,enabled)
        normal_force = contact["face_normal_force"]
        radius = CFG["wheel_radius_m"]
        bottom = wheels[:,:,2]-radius
        face,severe = contact["face"],contact["severe"]
        self.ground_support_frames[slot] += contact["ground_support"].float()
        self.tread_support_frames[slot] += contact["tread_support"].float()
        same_face = self.previous_index == index
        face_onset = face & ~(self.previous_face & same_face)
        severe_onset = severe & ~(self.previous_severe & same_face)
        self.collided[slot] |= face
        self.severe[slot] |= severe
        self.face_events[slot] += face_onset.float()
        self.previous_face = face.clone()
        self.previous_severe = severe.clone()
        self.previous_index = torch.where(edge["valid"],index,-1)

        # Confirm every remembered face independently: selecting the next
        # riser must not forget the rear axle or a pending previous landing.
        beyond = ((wheels[:,:,None,:2]-self.edge_xy)*self.normal).sum(-1)
        support = (forces[:,:,2] >= 12.0) & (velocity[:,:,2].abs() < 0.30)
        qualified = (self.encountered & enabled[:,None,None] & (beyond >= radius+CFG["crossing_margin_m"]) &
                     support[:,:,None] & ((bottom[:,:,None]-self.target_z).abs() < 0.06))
        self.support_time = torch.where(qualified,self.support_time+dt,0.0)
        passed = self.support_time >= CFG["support_confirm_s"]
        self.crossed |= passed
        clean_event = passed & self.pre_cross_seen & ~self.collided & ~self.clean_paid
        self.clean_paid |= clean_event
        clearance_gate = (edge["valid"] & enabled[:,None] & ascent &
                          (edge["gap"] >= 0) & (edge["gap"] <= 0.18))
        approach = (velocity[:,:,:2]*edge["normal"]).sum(-1).clamp(min=0)
        shortfall = ((edge["upper"]+CFG["clearance_margin_m"]-bottom).clamp(min=0)/
                     (edge["upper"]-edge["lower"]).clamp(min=0.08))
        clearance_cost = (shortfall.square().clamp(max=1)*clearance_gate*(approach > 0.03)).mean(-1)
        force_cost = ((normal_force-50).clamp(min=0)/150).square()*face
        dense = 2.0*torch.tanh(force_cost.mean(-1)/2.0)
        reward = ((CFG["clean_crossing_bonus"]*clean_event.float().sum((1,2)) -
                   CFG["face_event_penalty"]*face_onset.float().sum(1) -
                   CFG["severe_event_penalty"]*severe_onset.float().sum(1))/dt -
                  dense-CFG["clearance_cost_weight"]*clearance_cost)
        return reward,dict(**contact,face_onset=face_onset,severe_onset=severe_onset,
                           clean_event=clean_event,clearance_cost=clearance_cost)


def _runtime(env,scanner):
    runtime = getattr(env,"_teacher_riser_runtime",None)
    if runtime is not None:
        return runtime
    generator = env.scene.terrain.cfg.terrain_generator
    names = column_names({k:v.proportion for k,v in generator.sub_terrains.items()},generator.num_cols)
    enabled = [("stairs" in name and "high_platform" not in name) or
               (name in TRANSITION_LAYOUTS and any("stairs" in value for value in TRANSITION_LAYOUTS[name]["pair"])) for name in names]
    pattern = scanner.cfg.pattern_cfg
    # Match torch.arange endpoint handling in Isaac Lab's GridPatternCfg.
    nx = len(torch.arange(-pattern.size[0]/2,pattern.size[0]/2+1e-9,pattern.resolution))
    ny = len(torch.arange(-pattern.size[1]/2,pattern.size[1]/2+1e-9,pattern.resolution))
    runtime = {"ledger":RiserLedger(env.num_envs,env.device),"step":-1,"nx":nx,"ny":ny,
        "ordering":pattern.ordering,
        "enabled_columns":torch.tensor(enabled,device=env.device),
        "axis_hints":torch.tensor([TRANSITION_LAYOUTS[name]["axis"] if name in TRANSITION_LAYOUTS else -1 for name in names],device=env.device),
        "ascending_columns":torch.tensor(["stairs_up" in name for name in names],device=env.device),
        "statistics":{}}
    env._teacher_riser_runtime = runtime
    return runtime


def stair_riser_reward(env,terrain_sensor_cfg,contact_sensor_cfg,wheel_asset_cfg):
    scanner = env.scene.sensors[terrain_sensor_cfg.name]
    runtime = _runtime(env,scanner)
    if runtime["step"] == env.common_step_counter:
        return runtime["reward"]
    terrain = env.scene.terrain
    context = local_context(env)
    enabled = runtime["enabled_columns"][terrain.terrain_types]&context["stair_wheels"].any(-1)
    ascending = runtime["ascending_columns"][terrain.terrain_types]
    height = torch.tensor(STAIR_HEIGHTS,device=env.device)[terrain.terrain_levels]
    edges = scan_riser_edges(scanner.data.ray_hits_w,terrain.env_origins,height,
        runtime["nx"],runtime["ny"],runtime["ordering"],runtime["axis_hints"][terrain.terrain_types])
    probe = torch.cat((edges["xy"],edges["lower"][...,None]),-1)-terrain.env_origins[:,None,:]
    configs = terrain.cfg.terrain_generator.sub_terrains
    for sign in (-1,1):
        points = probe.clone();points[...,:2] += sign*0.15*edges["normal"]
        label = labels_at(points,context["names"],terrain.terrain_types,configs)
        if sign == -1:edge_family_valid = label == STAIR
        else:edge_family_valid |= label == STAIR
    edges["valid"] &= edge_family_valid
    robot = env.scene[wheel_asset_cfg.name]
    wheels = robot.data.body_pos_w[:,wheel_asset_cfg.body_ids,:]
    velocity = robot.data.body_lin_vel_w[:,wheel_asset_cfg.body_ids,:]
    contact = env.scene.sensors[contact_sensor_cfg.name]
    # Current forces prevent one old contact-history peak from being assigned
    # to the next stair. Ordinary rough-terrain impacts use their own reward.
    forces = contact.data.net_forces_w[:,contact_sensor_cfg.body_ids,:]
    nearest = nearest_riser(wheels,edges,enabled,context["wheel_direction"])
    ascending = nearest["ascending"]
    reward,debug = runtime["ledger"].update(nearest,wheels,velocity,forces,enabled,ascending,env.step_dt)
    runtime.update(step=env.common_step_counter,reward=reward,debug=debug)
    env._teacher_riser_dirty = runtime["ledger"].collided.any((1,2))
    return reward


def flush_riser_metrics(env,ids,column_names,levels,columns):
    runtime = getattr(env,"_teacher_riser_runtime",None)
    if runtime is None:
        return
    ledger = runtime["ledger"]
    # Store only encountered wheel/riser slots, transferring once per reset.
    known = ledger.encountered[ids]
    rows = torch.nonzero(known,as_tuple=False)
    if rows.numel():
        selected = ids[rows[:,0]]
        batch,wheel,riser = selected,rows[:,1],rows[:,2]
        values = torch.stack((columns[selected],levels[selected],wheel,riser,
            ledger.collided[batch,wheel,riser].long(),ledger.severe[batch,wheel,riser].long(),
            ledger.crossed[batch,wheel,riser].long(),ledger.clean_paid[batch,wheel,riser].long(),
            ledger.face_events[batch,wheel,riser].long(),ledger.ground_support_frames[batch,wheel,riser].long(),
            ledger.tread_support_frames[batch,wheel,riser].long()),-1).cpu().tolist()
        for column,level,wheel,riser,collided,severe,crossed,clean,events,ground_frames,tread_frames in values:
            height = round(STAIR_HEIGHTS[level]*100)
            key = f"{column_names[column]}/height_{height:02d}cm/riser_{riser+1:02d}/{WHEELS[wheel]}"
            value = dict(wheel_encounters=1,collided_wheel_encounters=collided,
                severe_wheel_encounters=severe,crossed_wheel_encounters=crossed,
                clean_crossings=int(clean and not collided),
                collision_events=events,ground_support_frames=ground_frames,tread_support_frames=tread_frames)
            for group in ("all",key):
                totals = runtime["statistics"].setdefault(group,{})
                for label,count in value.items(): totals[label] = totals.get(label,0)+count
    ledger.reset(ids)


def riser_report(env):
    runtime = getattr(env,"_teacher_riser_runtime",None)
    if runtime is None:
        return {}
    result = {}
    for group,counts in runtime["statistics"].items():
        n = counts["wheel_encounters"]
        result[group] = {**counts,"collision_rate":counts["collided_wheel_encounters"]/n if n else None,
            "clean_crossing_rate":counts["clean_crossings"]/n if n else None}
    return result
