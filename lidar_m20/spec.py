"""Training contract; deliberately usable without Isaac Sim or PyTorch."""
from __future__ import annotations

BODY_LENGTH_M = 0.82
HIP_WHEELBASE_M = 0.6282  # +/-0.3141 m hip origins in the reference M20 URDF.
STAIR_HEIGHTS = tuple(cm / 100 for cm in range(8, 23, 2))
STAIR_TREAD_RANGE = (0.30, 0.40)
PLATFORM_TARGET_HEIGHTS = (0.50, 0.60, 0.70, 0.80)
# Eight shared curriculum rows: low platforms bootstrap the four targets.
PLATFORM_HEIGHTS = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80)
PLATFORM_WIDTH_M = max(2.0, 2 * BODY_LENGTH_M)
SCAN_SIZE_M = (4.0, 3.0)
SCAN_RESOLUTION_M = 0.10
HEIGHT_SCAN_SHAPE = (41,31)
COMPACT_HEIGHT_SHAPE = (31,21)
ACTOR_OBSERVATION_DIM = 59+COMPACT_HEIGHT_SHAPE[0]*COMPACT_HEIGHT_SHAPE[1]
CRITIC_OBSERVATION_DIM = ACTOR_OBSERVATION_DIM+3
NUM_COLUMNS = 40
# All are reward multipliers, not force/angle targets or action limits.
REWARD_WEIGHTS = {
    "track_lin_vel_xy": 5.0,
    "forward_progress": 6.0,
    "nonstair_forward_progress": 1.1,
    "stair_speed_tracking": 3.0,
    "stair_heading_velocity": 3.0,
    "flight_completion_bonus": 10.0,
    "lateral_detour": -4.0,
    "heading_error": -4.0,
    "non_wheel_contact": -4.0,
    "non_wheel_scrape": -1.8,
    "wheel_impact": -1.4,
    "platform_sequence": 1.0,
    "rough_high_lift": -2.0,
    "rough_jump": -3.0,
    "ascent_heading": -6.0,
    "ascent_yaw_rate": -2.0,
    "ascent_yaw_acceleration": -0.25,
}
TRANSITION_PAIRS = {
    "flat_gravel":("flat","rough"),
    "flat_slope":("flat","slope"),
    "gravel_stairs":("rough","stairs_up"),
    "slope_stairs":("slope","stairs_down"),
    "flat_platform":("flat","platform_up"),
}
TRANSITION_LAYOUTS = {
    f"transition_{name}_{axis}":dict(pair=pair,axis=index,boundary_m=1.0)
    for name,pair in TRANSITION_PAIRS.items() for index,axis in enumerate(("x","y"))
}
LOCAL_TERRAIN = {
    "preview_m":1.0,"engagement_m":0.35,
    "transition_window_m":0.65,
}
COMMAND_MIX = {"stand":0.10,"forward":0.30,"reverse":0.10,"lateral":0.20,"yaw":0.15,"mixed":0.15}
ROUGH_GUARD = {
    "nearby_surface_radius_m": 0.22,
    "extra_clearance_m": 0.08,
    "clearance_scale_m": 0.08,
    "all_airborne_grace_s": 0.12,
    "rearm_clearance_m": 0.04,
}
CONTACT_RULES = {
    "support_force_n": 12.0,
    "surface_height_tolerance_m": 0.045,
    "stable_vertical_speed_mps": 0.30,
    "face_height_margin_m": 0.015,
    "face_position_tolerance_m": 0.055,
    "landing_speed_threshold_mps": 0.45,
}
RISER_GUARD = {
    "max_risers": 16,
    "wheel_radius_m": 0.09,
    "face_force_threshold_n": 30.0,
    "severe_force_threshold_n": 110.0,
    "normal_vertical_ratio": 0.45,
    "normal_lateral_ratio": 0.80,
    "encounter_distance_m": 0.45,
    "lateral_match_m": 0.18,
    "crossing_margin_m": 0.02,
    "support_confirm_s": 0.10,
    "clearance_margin_m": 0.025,
    "face_event_penalty": 0.50,
    "severe_event_penalty": 0.75,
    "clean_crossing_bonus": 1.0,
    "clearance_cost_weight": 0.50,
}
PLATFORM_SEQUENCE = {
    "approach_distance_m": (0.15, 0.30),
    "front_support_s": 0.10,
    "front_advance_m": 0.15,
    "stable_finish_s": 0.20,
    "front_attempt_timeout_s": 1.50,
    "rear_follow_timeout_s": 2.00,
    "front_support_bonus": 2.0,
    "front_drive_bonus": 1.0,
    "rear_completion_bonus": 4.0,
    "failed_jump_penalty": 0.75,
    "repeat_jump_penalty": 0.75,
}
PLATFORM_RELIEF = {
    "vertical_velocity": 0.15,
    "pitch_orientation": 0.15,
    "pitch_rate": 0.25,
    "base_height": 0.20,
    "leg_action_rate": 0.35,
    "front_hip_pitch": 0.10,
    "rear_hip_pitch": 0.35,
    "leg_power": 0.50,
    "leg_symmetry": 0.35,
}
# Multiples of 1/40 make every family an actual generated column.
TERRAIN_MIX = {
    "flat_v3": 0.15,
    "continuous_stairs_up_v3": 0.10,
    "continuous_stairs_down_v3": 0.10,
    "single_stairs_up_teacher": 0.05,
    "single_stairs_down_teacher": 0.05,
    "random_rough": 0.05,
    "perlin_rough": 0.025,
    "gravel_rough": 0.075,
    "single_stairs_up_high_platform": 0.05,
    "single_stairs_down_high_platform": 0.05,
    "hf_pyramid_slope": 0.025,
    "hf_pyramid_slope_inv": 0.025,
    **{name:0.025 for name in TRANSITION_LAYOUTS},
}


def column_names(mix=None, columns=NUM_COLUMNS):
    """Same left-edge column sampling used by Isaac Lab and the old masks."""
    mix = TERRAIN_MIX if mix is None else mix
    active = [(name, weight) for name, weight in mix.items() if weight > 0]
    total = sum(weight for _, weight in active)
    if total <= 0:
        raise ValueError("Terrain proportions must have a positive sum.")
    result = []
    for col in range(columns):
        fraction = col / columns + 0.001
        running = 0.0
        for name, weight in active:
            running += weight / total
            if fraction < running:
                result.append(name)
                break
    return result


def validate_contract():
    assert abs(sum(TERRAIN_MIX.values()) - 1.0) < 1e-9
    assert len(STAIR_HEIGHTS) == len(PLATFORM_HEIGHTS) == 8
    assert STAIR_HEIGHTS == (0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22)
    assert set(PLATFORM_TARGET_HEIGHTS).issubset(PLATFORM_HEIGHTS)
    assert PLATFORM_WIDTH_M >= 2 * BODY_LENGTH_M
    names = column_names()
    for name, weight in TERRAIN_MIX.items():
        assert names.count(name) == round(weight * NUM_COLUMNS), (name, names)


def manifest():
    validate_contract()
    return {
        "policy": "one shared MLP actor; no MoE, terrain routing or expert selection",
        "observations": "perfect collision-terrain height scan + proprioception + velocity command",
        "scan_size_m": SCAN_SIZE_M, "scan_resolution_m": SCAN_RESOLUTION_M,
        "height_scan_shape":HEIGHT_SCAN_SHAPE,
        "actor_height_scan_shape":COMPACT_HEIGHT_SHAPE,
        "actor_observation_dim":ACTOR_OBSERVATION_DIM,"critic_observation_dim":CRITIC_OBSERVATION_DIM,
        "observation_noise": False, "lidar": False,
        "stair_heights_m": STAIR_HEIGHTS, "stair_tread_range_m": STAIR_TREAD_RANGE,
        "platform_targets_m": PLATFORM_TARGET_HEIGHTS,
        "platform_curriculum_m": PLATFORM_HEIGHTS,
        "body_length_m": BODY_LENGTH_M, "hip_wheelbase_m": HIP_WHEELBASE_M,
        "platform_width_m": PLATFORM_WIDTH_M,
        "reward_weights": REWARD_WEIGHTS,
        "riser_guard": RISER_GUARD,
        "rough_guard": ROUGH_GUARD,
        "contact_rules": CONTACT_RULES,
        "platform_sequence": PLATFORM_SEQUENCE,
        "platform_relief": PLATFORM_RELIEF,
        "terrain_mix": TERRAIN_MIX, "columns": column_names(),
        "transition_layouts":TRANSITION_LAYOUTS,"local_terrain":LOCAL_TERRAIN,
        "command_mix":COMMAND_MIX,"task":"body-frame vx/vy/yaw-rate tracking",
        "required_runtime": {"python": "3.11", "isaac_sim": "5.1.0", "isaac_lab": "2.3.2", "rsl_rl_lib": "3.0.1"},
    }
