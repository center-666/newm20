"""Sensor-only stair entry selection shared by Isaac and MuJoCo (pure torch)."""
import torch


def first_tread_bypass(bottom,loaded,upper,reference_valid,started,count,paid,confirmation=3,tolerance=.04):
    """A single loaded front above locked L1 is enough; swings never count.

    One event per episode. It does not terminate or alter the subsequent gait.
    """
    candidate=loaded&torch.isfinite(bottom)&(bottom>upper[:,None]+tolerance)
    candidate &= (reference_valid&~started&~paid)[:,None]
    count=torch.where(candidate,count+1,torch.zeros_like(count))
    event=(count>=confirmation).any(1)&~paid
    return count,paid|event,event


def first_riser_mask(valid, lower_z, support_z, support_valid, started, tolerance=.04):
    """Before L1, require an observed lower surface matching the entry support."""
    entry = support_valid[:, None] & ((lower_z-support_z[:, None]).abs() <= tolerance)
    return valid & (started[:, None] | entry)


def ray_support_surface(points, tolerance=.04):
    """Flat patch under/just behind the body; straddling, ramps and missing rays fail closed.

    xy are yaw-local coordinates, z is in the same frame as riser_lower_world.
    This is terrain evidence, not a claim that a wheel has made contact.
    """
    p=points.flatten(1,2)
    # Shorter than the narrowest supported 25 cm tread: a 30 cm patch would
    # straddle every tread and suppress the target for an entire narrow flight.
    selected=torch.isfinite(p).all(-1)&(p[...,0]>=-.16)&(p[...,0]<=.04)&(p[...,1].abs()<=.20)
    lo=torch.where(selected,p[...,2],float('inf')).amin(1)
    hi=torch.where(selected,p[...,2],-float('inf')).amax(1)
    xlo=torch.where(selected,p[...,0],float('inf')).amin(1)
    xhi=torch.where(selected,p[...,0],-float('inf')).amax(1)
    valid=(selected.sum(1)>=4)&((xhi-xlo)>=.06)&torch.isfinite(lo)&((hi-lo)<=tolerance)
    return torch.where(valid,lo,0.),valid


def ascent_feature(points, pool, command_forward, minimum_height, maximum_height,
                   maximum_distance, passed_distance=-.3, tolerance=.04):
    """Select the rise from the locally observed tread, never promote on distance alone.

    Returns feature and mask of ascending scenes. Descending/other scenes keep
    their existing observation path. No reward state or terrain IDs are inputs.
    """
    valid=pool['valid']
    height=pool['riser_height'];lower=pool['riser_lower_world']
    distance=pool['riser_distance']
    positive=valid&(height>=minimum_height)&(height<=maximum_height)
    support,good=ray_support_surface(points,tolerance)
    eligible=first_riser_mask(positive,lower,support,good,torch.zeros_like(good),tolerance)
    eligible &= (distance>=passed_distance)&(distance<=maximum_distance)
    slot=eligible.long().argmax(1)
    primary=eligible.any(1)&command_forward
    def get(x):return x.gather(1,slot[:,None]).squeeze(1)
    h=get(height);d=get(distance);upper=get(lower)+h
    next_slot=(slot+1).clamp_max(valid.shape[1]-1)
    def following(x):return x.gather(1,next_slot[:,None]).squeeze(1)
    second=primary&(slot+1<valid.shape[1])&following(positive)&((following(lower)-upper).abs()<=tolerance)
    feature=torch.stack((primary.float(),torch.where(primary,h,0.),torch.where(primary,d,0.),
                         second.float(),torch.where(second,following(height),0.),torch.where(second,following(distance),0.)),1)
    return feature,positive.any(1)


def reset_confirmation_on_target_change(detected, previous, count, invalid, tolerance=.04):
    """A different face must earn its own consecutive confirmations in either runtime."""
    changed=(detected[:,(0,3)]>.5)&(previous[:,(0,3)]>.5)&(
        ((detected[:,(1,4)]-previous[:,(1,4)]).abs()>tolerance)
        |((detected[:,(2,5)]-previous[:,(2,5)]).abs()>.15))
    return torch.where(changed,0,count),torch.where(changed,0,invalid),changed
