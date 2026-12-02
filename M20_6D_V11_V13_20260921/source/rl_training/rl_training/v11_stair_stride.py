"""Front swing ownership and per-wheel stride ledger for ascending stairs."""
import torch


def initialize(n, device):
    def field(dtype, width=0, fill=0):
        value = torch.full((n, width) if width else (n,), fill, device=device, dtype=dtype)
        return value

    return {
        "armed": field(torch.bool, 2),
        "stance_z": field(torch.float, 2),
        "in_swing": field(torch.bool, 2),
        "owner": field(torch.bool, 2),
        "owner_side": field(torch.long, fill=-1),
        "owner_settled": field(torch.bool),
        "owner_tread": field(torch.long, fill=-1),
        "owner_B1_seen": field(torch.bool),
        "owner_B2_seen": field(torch.bool),
        "owner_B3plus_seen": field(torch.bool),
        "owner_ground_seen": field(torch.bool),
        "entry_ok": field(torch.bool),
        "follower_pending": field(torch.bool),
        "follower_side": field(torch.long, fill=-1),
        "expected_side": field(torch.long, fill=-1),
        "follower_in_swing": field(torch.bool, 2),
        "follower_lift_seen": field(torch.bool),
        "follower_landing_seen": field(torch.bool),
        "follower_B1_seen": field(torch.bool),
        "follower_B2_seen": field(torch.bool),
        "follower_other_seen": field(torch.bool),
        "number": field(torch.long),
        "support": field(torch.long, 2),
        "candidate": field(torch.long, 2, fill=-1),
        "count": field(torch.long, 2),
        "safe_count": field(torch.long, 2),
        "floor": field(torch.float),
        "rise": field(torch.float),
        "second_pending": field(torch.bool, 2),
        "second_tread": field(torch.long),
    }


def update(state, bottom, force, face_gap, floor, rise, acquire, flight,
           confirmation, on_first, tolerance=.04):
    """Track first B1 support, then the opposite lift and its B1/B2 landing.

    Same-side retries after the first B1 support incur a cost, but do not
    consume the pending opposite-side follower opportunity. Tread limits use
    each wheel's own last stable support, never a transient contact.
    """
    finite = torch.isfinite(bottom) & torch.isfinite(force).all(-1)
    force_z = force[..., 2]
    loaded = finite & (force_z > 5.) & (force_z > .5 * force.norm(dim=-1))
    airborne = finite & (force_z <= 5.)

    start = state["number"] == 0
    approach = acquire[:, None] & (face_gap >= -.10) & (face_gap <= .60)
    allowed = torch.where(start[:, None], approach, flight[:, None])
    lift = allowed & airborne & state["armed"] & (
        bottom - state["stance_z"] >= .02
    )
    lift_count = lift.sum(1)
    single_lift = lift_count == 1
    first_lift = start & (lift_count > 0)
    owner_side = lift.float().argmax(1)
    state["owner"] = torch.where(first_lift[:, None], lift, state["owner"])
    state["owner_side"] = torch.where(first_lift, owner_side, state["owner_side"])
    state["floor"] = torch.where(first_lift, floor, state["floor"])
    state["rise"] = torch.where(first_lift, rise, state["rise"])

    tread_index = ((bottom - state["floor"][:, None])
                   / state["rise"][:, None].clamp_min(.01)).round()
    tread_valid = (
        (tread_index >= 0)
        & ((bottom - state["floor"][:, None]
            - tread_index * state["rise"][:, None]).abs() <= tolerance)
    )
    tread = torch.where(tread_valid, tread_index, -1).long()
    valid = loaded & tread_valid
    state["count"] = torch.where(
        valid & (tread == state["candidate"]),
        state["count"] + 1,
        valid.long(),
    )
    state["candidate"] = tread
    stable = state["count"] >= confirmation
    state["in_swing"] |= lift
    landed = stable & state["in_swing"] & flight[:, None]

    on_safe_B1 = valid & on_first & (tread == 1)
    state["safe_count"] = torch.where(on_safe_B1, state["safe_count"] + 1, 0)
    safe_B1 = state["safe_count"] >= confirmation

    owner_landing = landed & state["owner"] & ~state["owner_settled"][:, None]
    owner_landed = owner_landing.any(1)
    owner_first_B1 = (
        owner_landing & safe_B1
        & (state["owner"].sum(1) == 1)[:, None]
    ).any(1)
    owner_high = (owner_landing & (tread >= 2)).any(1)
    owner_ground = (owner_landing & (tread == 0)).any(1)
    owner_tread_now = torch.where(owner_landing, tread, -1).amax(1)
    state["owner_tread"] = torch.where(
        owner_landed, owner_tread_now, state["owner_tread"],
    )
    state["owner_B1_seen"] |= owner_landed & (owner_tread_now == 1)
    state["owner_B2_seen"] |= owner_landed & (owner_tread_now == 2)
    state["owner_B3plus_seen"] |= owner_landed & (owner_tread_now >= 3)
    state["owner_ground_seen"] |= owner_landed & (owner_tread_now == 0)

    state["owner_settled"] |= owner_landed
    state["entry_ok"] |= owner_first_B1
    state["follower_pending"] |= owner_first_B1
    state["follower_side"] = torch.where(
        owner_first_B1, 1 - state["owner_side"], state["follower_side"],
    )
    state["expected_side"] = torch.where(
        owner_first_B1, 1 - state["owner_side"], state["expected_side"],
    )

    # Before stable B1 support, retries are violations and cannot advance the
    # gait ledger. Once B1 is secured, every accepted takeoff toggles sides.
    takeoff_side = lift.float().argmax(1)
    expected_lift = (
        single_lift & state["entry_ok"]
        & (takeoff_side == state["expected_side"])
    )
    repeated_side = (
        single_lift & state["entry_ok"]
        & (takeoff_side != state["expected_side"])
    )
    premature_lift = start.logical_not() & ~state["entry_ok"] & single_lift
    order_cost = repeated_side | premature_lift
    state["expected_side"] = torch.where(
        expected_lift, 1 - state["expected_side"], state["expected_side"],
    )

    # A wrong-side retry leaves the pending opposite-side lift available.
    follower_takeoff = expected_lift & state["follower_pending"]
    state["follower_pending"] &= ~follower_takeoff
    state["follower_in_swing"] |= follower_takeoff[:, None] & lift
    state["second_pending"] |= follower_takeoff[:, None] & lift
    state["follower_lift_seen"] |= follower_takeoff
    state["follower_lift_count"] = state.get(
        "follower_lift_count", torch.zeros_like(state["number"])
    ) + expected_lift.long()

    follower_landing = landed & state["second_pending"]
    follower_landed = follower_landing.any(1)
    follower_B1 = (follower_landing & safe_B1).any(1)
    follower_B2 = (follower_landing & (tread == 2)).any(1)
    follower_other = follower_landed & ~follower_B1 & ~follower_B2
    follower_tread_now = torch.where(
        follower_B1[:, None] & follower_landing, torch.ones_like(tread),
        torch.where(follower_B2[:, None] & follower_landing,
                    torch.full_like(tread, 2), torch.zeros_like(tread)),
    ).amax(1)
    state["second_tread"] = torch.where(
        follower_tread_now > 0, follower_tread_now, state["second_tread"],
    )
    state["follower_landing_seen"] |= follower_landed
    state["follower_B1_seen"] |= follower_B1
    state["follower_B2_seen"] |= follower_B2
    state["follower_other_seen"] |= follower_other
    state["second_pending"] &= ~landed
    state["follower_in_swing"] &= ~landed

    excessive = landed & (tread - state["support"] > 2)
    state["support"] = torch.where(stable, tread, state["support"])
    state["in_swing"] &= ~landed
    state["armed"] = (state["armed"] | stable | (start[:, None] & loaded)) & ~lift
    state["stance_z"] = torch.where(loaded & state["armed"], bottom, state["stance_z"])
    state["number"] += lift_count

    state["lift"] = lift
    state["first_event"] = owner_first_B1
    state["second_event"] = follower_B1 | follower_B2
    state["repeat"] = repeated_side
    state["over_two_count"] = excessive.sum(1)
    state["later_landings"] = (landed & ~owner_landing).sum(1)
    state["order_cost"] = order_cost
    state["owner_landed"] = owner_landed
    state["owner_high"] = owner_high
    state["owner_ground"] = owner_ground
    state["landed"] = landed
    return state

