"""Per-family episodic reward decomposition from actual RewardManager sums."""
from __future__ import annotations

import torch

REWARD_TERMS = (
    "track_lin_vel_xy_exp", "world_forward_progress_score", "stair_speed_tracking",
    "stair_heading_velocity_hold", "path_lateral_deviation_l2", "wheel_face_collision",
    "stair_riser_guard", "first_attempt_outcomes", "rough_high_lift", "rough_jump",
    "platform_sequence", "non_wheel_leg_contact_force", "non_wheel_leg_scrape",
    "rough_wheel_impact", "foot_impact_velocity", "flat_orientation_l2", "action_rate_l2",
    "ascent_heading","ascent_yaw_rate","ascent_yaw_acceleration",
)


def family_for(name):
    if name.startswith("transition_"):return name
    if "high_platform" in name:
        return "platform_up" if "stairs_up" in name else "platform_down"
    if "stairs" in name:
        return "stairs_up" if "stairs_up" in name else "stairs_down"
    if "rough" in name:
        return name
    if "slope" in name:
        return "slope"
    return "flat"


def flush_family_metrics(env,ids,columns,column_names):
    state = getattr(env,"_teacher_family_metrics",None)
    if state is None:
        state = {"totals":{}}
        env._teacher_family_metrics = state
    episode_sums = env.reward_manager._episode_sums
    names = [name for name in REWARD_TERMS if name in episode_sums]
    if not names:
        return
    length = env.episode_length_buf[ids].float()*env.step_dt
    data = torch.stack([episode_sums[name][ids] for name in names],dim=-1)
    rows = torch.cat((columns[ids,None].float(),length[:,None],data),dim=-1).cpu().tolist()
    for row in rows:
        if row[1] <= 0:
            continue
        terrain = column_names[int(row[0])]
        family = family_for(terrain)
        # One contribution per term per episode, averaged over elapsed time.
        totals = state["totals"].setdefault(family,{"episodes":0,"sums":{}})
        totals["episodes"] += 1
        for name,value in zip(names,row[2:]):
            sums = totals["sums"]
            sums[name] = sums.get(name,0.0)+value/row[1]


def family_report(env):
    state = getattr(env,"_teacher_family_metrics",None)
    if state is None:
        return {}
    return {family:{"episodes":values["episodes"],
                    **{f"reward_per_second/{name}":total/values["episodes"]
                       for name,total in values["sums"].items()}}
            for family,values in state["totals"].items()}
