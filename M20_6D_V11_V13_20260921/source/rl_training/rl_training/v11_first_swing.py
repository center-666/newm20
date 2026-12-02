"""First front-wheel swing only: height envelope and physical landing result."""
import torch


def tread_evidence(points, wheel_xy, face_x, next_x, upper, known):
    """Require local ray evidence at each wheel's own lateral tread location.

    The riser detector's argmax ray is not a tread center. Require at least
    two nearby finite rays of the correct tread height, inside both faces;
    holes and missing evidence fail closed. Does not infer support from rays.
    """
    p=points.flatten(1,2)
    finite=torch.isfinite(p).all(-1)
    patch=(p[:,None,:,0]-wheel_xy[:,:,None,0]).abs()<=.10
    patch &= (p[:,None,:,1]-wheel_xy[:,:,None,1]).abs()<=.11
    patch &= (p[:,None,:,0]>=face_x[:,None,None]+.02)&(p[:,None,:,0]<=next_x[:,None,None]-.02)
    patch &= finite[:,None,:]
    same=(p[:,:,2]-upper[:,None]).abs()<=.04
    return known[:,None]&(next_x>face_x)[:,None]&(patch.sum(-1)>=2)&(~patch|same[:,None,:]).all(-1)


def initialize(n, device):
    z=lambda *s:torch.zeros(*s,device=device)
    b=lambda *s:torch.zeros(*s,device=device,dtype=torch.bool)
    return dict(started=b(n),done=b(n),owners=b(n,2),takeoff_pending=b(n,2),previous_loaded=b(n,2),
        previous_valid=b(n),previous_bottom=z(n,2),face=z(n,2),next_face=z(n,2),
        heading=z(n,2),lower=z(n),upper=z(n),contact_count=torch.zeros(n,2,device=device,dtype=torch.long),
        contact_kind=torch.zeros(n,2,device=device,dtype=torch.long),
        height_cost=z(n),landing_reward=z(n),b1_event=b(n),b2_event=b(n),return_event=b(n))


def update(s, wheel_xy, bottom, force, face, next_face, lower, upper, heading,
           acquire_allowed, dt, confirmation=3, support_force=5., radius_margin=.10,
           before_clearance=.12, after_clearance=.06, height_scale=.10,
           b1_reward=2., b2_cost=1.5, b1_evidence=None, stride=None):
    """Call once per control step; reset all state on episode reset.

    Entry needs observed loaded->unloaded upward motion. Geometry is locked at
    takeoff, not resynced to higher steps. The first selected wheel's sustained
    landing ends the height cost, even when it lands back on the approach floor.
    A subsequent swing cannot rearm this episode's envelope or settlement.
    """
    if dt<=0 or confirmation<2 or height_scale<=0:raise ValueError('Invalid first-swing settings')
    for k in ('height_cost','landing_reward','b1_event','b2_event','return_event'):s[k].zero_()
    finite=torch.isfinite(wheel_xy).all(-1)&torch.isfinite(bottom)&torch.isfinite(force).all(-1)
    fz=force[...,2];loaded=finite&(fz>support_force)&(fz>.5*force.norm(dim=-1))
    airborne=finite&(fz<=support_force)
    vz=(bottom-s['previous_bottom'])/dt
    distance=((face[:,None,:]-wheel_xy)*heading[:,None,:]).sum(-1)
    approaching=(distance>=-.10)&(distance<=.60)&acquire_allowed[:,None]
    lift_start=airborne&s['previous_loaded']&(vz>.05)&s['previous_valid'][:,None]&approaching
    s['takeoff_pending']=(s['takeoff_pending']|lift_start)&airborne&approaching
    takeoff=s['takeoff_pending']&(bottom>=lower[:,None]+.02)&(vz>.05)
    if stride is not None:
        takeoff = stride['lift']
    new=acquire_allowed&takeoff.any(1)&~s['started']&~s['done']
    s['owners']=torch.where(new[:,None],takeoff,s['owners'])
    for k,v in (('face',face),('next_face',next_face),('heading',heading)):
        s[k]=torch.where(new[:,None],v,s[k])
    for k,v in (('lower',lower),('upper',upper)):s[k]=torch.where(new,v,s[k])
    s['started']|=new
    active=s['started']&~s['done']
    relative=wheel_xy-s['face'][:,None,:]
    along=(relative*s['heading'][:,None,:]).sum(-1)
    lateral=(relative[...,1]*s['heading'][:,None,0]-relative[...,0]*s['heading'][:,None,1]).abs()
    width=((s['next_face']-s['face'])*s['heading']).sum(-1)
    crossed=along>=radius_margin
    limit=torch.where(crossed,after_clearance,before_clearance)
    excess=(bottom-s['upper'][:,None]-limit).clamp_min(0)/height_scale
    cost=torch.nan_to_num(excess.square(),nan=0.,posinf=1.).clamp_max(1)
    eligible=active[:,None]&s['owners']&airborne
    s['height_cost']=torch.where(eligible,cost,0.).amax(1)
    lateral_ok=lateral<=.4
    b1=loaded&lateral_ok&crossed&(along<=width[:,None]-radius_margin)&((bottom-s['upper'][:,None]).abs()<=.04)
    if b1_evidence is not None:b1 &= b1_evidence
    b2=loaded&lateral_ok&(along>=width[:,None]+radius_margin)&(bottom>s['upper'][:,None]+.04)
    returned=loaded&lateral_ok&(along<0)&((bottom-s['lower'][:,None]).abs()<=.04)
    kind=torch.where(b1,1,torch.where(b2,2,torch.where(returned,3,0)))
    kind=torch.where(active[:,None]&s['owners'],kind,0)
    count=torch.where(kind>0,torch.where(kind==s['contact_kind'],s['contact_count']+1,1),0)
    s['contact_count']=count;s['contact_kind']=kind
    ready=count>=confirmation
    # If simultaneous owners land on different treads, prefer a failure result.
    fail=(ready&(kind==2)).any(1)
    success=(ready&(kind==1)).any(1)&~fail
    back=(ready&(kind==3)).any(1)&~fail&~success
    if stride is not None:
        success = stride['first_event']
        fail = stride['owner_high']
        back = stride['owner_ground']
        s['done'] |= stride['owner_landed']
    s['b1_event']=success;s['b2_event']=fail;s['return_event']=back
    s['landing_reward']=success.float()*b1_reward-fail.float()*b2_cost
    s['done']|=success|fail|back
    s['previous_loaded']=loaded;s['previous_bottom']=bottom.clone()
    s['previous_valid']=finite.all(1)
    return s
