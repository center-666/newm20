# Server reward inventory (snapshot 2026-11-19)

Source: env.yaml saved by current run; scale factors computed from archived server reward_scale.

Columns: approach / climbing / front supported / newly on top (restore=0) / recovered (restore=1). Pose cost set to zero. Internal gates, gait_level and function signs still apply. Native high-platform terms have their own gates. A positive configured weight can multiply a negative function. All term parameter dictionaries are included below.

| Term | Weight | High-platform factors | Function |
|---|---:|---|---|
| `is_terminated` | -5.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_is_terminated` |
| `lin_vel_z_l2` | -2.0 | [1.0, 0.1, 0.1, 0.1, 1.0] | `platform_reward_lin_vel_z_l2` |
| `ang_vel_xy_l2` | -0.06 | [1.0, 0.1, 0.1, 0.1, 1.0] | `platform_reward_ang_vel_xy_l2` |
| `flat_orientation_l2` | -0.5 | [0.0, 0.0, 0.0, 0.0, 1.0] | `platform_reward_flat_orientation_l2` |
| `joint_torques_l2` | -2.5e-05 | [1.0, 0.25, 0.25, 0.25, 1.0] | `platform_reward_joint_torques_l2` |
| `joint_acc_l2` | -2.0e-07 | [1.0, 0.25, 0.25, 0.25, 1.0] | `platform_reward_joint_acc_l2` |
| `joint_pos_limits` | -5.0 | [1.0, 1.0, 1.0, 1.0, 1.0] | `platform_reward_joint_pos_limits` |
| `hipx_joint_pos_penalty` | -0.4 | [1.0, 0.25, 0.25, 0.25, 1.0] | `platform_reward_hipx_joint_pos_penalty` |
| `hipy_joint_pos_penalty` | -0.1 | [0.0, 0.0, 0.0, 0.0, 1.0] | `platform_reward_hipy_joint_pos_penalty` |
| `knee_joint_pos_penalty` | -0.1 | [0.0, 0.0, 0.0, 0.0, 1.0] | `platform_reward_knee_joint_pos_penalty` |
| `joint_mirror` | -0.03 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_joint_mirror` |
| `action_rate_l2` | -0.014 | [1.0, 0.1, 0.1, 0.1, 1.0] | `platform_reward_action_rate_l2` |
| `action_smooth_l2` | -0.025 | [1.0, 0.1, 0.1, 0.1, 1.0] | `platform_reward_action_smooth_l2` |
| `undesired_contacts` | -1.0 | [1.0, 1.0, 1.0, 1.0, 1.0] | `platform_reward_undesired_contacts` |
| `contact_forces` | -0.00015 | [1.0, 0.25, 0.25, 0.25, 1.0] | `platform_reward_contact_forces` |
| `track_lin_vel_xy_exp` | 5.0 | [1.0, 1.0, 1.0, 1.0, 1.0] | `platform_reward_track_lin_vel_xy_exp` |
| `track_ang_vel_z_exp` | 3.0 | [1.0, 0.25, 0.25, 1.0, 1.0] | `platform_reward_track_ang_vel_z_exp` |
| `feet_slide_ang_z_cmd` | -2.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_feet_slide_ang_z_cmd` |
| `stand_still` | -1.0 | [0.0, 0.0, 0.0, 0.0, 1.0] | `platform_reward_stand_still` |
| `bad_orientation_penalty` | -1000.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_bad_orientation_penalty` |
| `joint_acc_wheel_l2` | -1.0e-07 | [1.0, 0.25, 0.25, 0.25, 1.0] | `platform_reward_joint_acc_wheel_l2` |
| `landing_event` | 1.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_landing_event` |
| `platform_exit_success` | 5.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_platform_exit_success` |
| `clearance_progress` | 0.5 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_clearance_progress` |
| `descent_step_complete` | 3.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_descent_step_complete` |
| `descent_rear_follow_delay` | -0.5 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_descent_rear_follow_delay` |
| `descent_rear_roll_consistency` | -0.2 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_descent_rear_roll_consistency` |
| `pure_yaw_xy_drift` | -0.5 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_pure_yaw_xy_drift` |
| `front_hipy_participation_settlement` | 0.1 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_front_hipy_participation_settlement` |
| `front_knee_excess` | -0.2 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_front_knee_excess` |
| `landing_center` | 0.1 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_landing_center` |
| `landing_edge` | 0.2 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_landing_edge` |
| `world_forward_deficit` | 3.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_world_forward_deficit` |
| `world_forward_progress` | 2.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_world_forward_progress` |
| `path_lateral_deviation` | 1.35 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_path_lateral_deviation` |
| `path_heading_error` | 1.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_path_heading_error` |
| `non_wheel_leg_contact` | 2.2 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_non_wheel_leg_contact` |
| `non_wheel_leg_scrape` | 1.1 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_non_wheel_leg_scrape` |
| `wheel_impact` | 0.8 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_wheel_impact` |
| `stair_straightness` | 0.05 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_stair_straightness` |
| `front_riser_contact` | -1.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_front_riser_contact` |
| `first_lead_l1` | 0.5 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_first_lead_l1` |
| `transition_clearance` | -1.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_transition_clearance` |
| `transition_rear_drag` | -0.5 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_transition_rear_drag` |
| `transition_descent_pitch` | -0.5 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_transition_descent_pitch` |
| `transition_rear_knee` | -0.5 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_transition_rear_knee` |
| `transition_rear_thigh` | -0.75 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_transition_rear_thigh` |
| `transition_recovery_rear_posture` | -1.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_transition_recovery_rear_posture` |
| `transition_top_front_hold` | -0.5 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_transition_top_front_hold` |
| `transition_descent_body` | -2.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_transition_descent_body` |
| `transition_descent_leg_compaction` | -0.5 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_transition_descent_leg_compaction` |
| `transition_stair_skip` | -1.0 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_transition_stair_skip` |
| `transition_front_pair_liftoff` | -0.5 | [0.0, 0.0, 0.0, 0.0, 0.0] | `platform_reward_transition_front_pair_liftoff` |
| `high_platform_stages` | 1.0 | native high-platform gate | `stage_reward` |
| `high_platform_route_progress` | 2.0 | native high-platform gate | `route_progress_reward` |
| `high_platform_front_lift` | 0.5 | native high-platform gate | `front_lift_potential_reward` |
| `high_platform_front_reach` | 0.5 | native high-platform gate | `front_reach_potential_reward` |
| `high_platform_front_clear` | 1.0 | native high-platform gate | `front_clear_reward` |
| `high_platform_front_top_support` | 2.0 | native high-platform gate | `front_top_support_reward` |
| `high_platform_rear_top_support` | 1.5 | native high-platform gate | `rear_top_support_reward` |
| `high_platform_rear_lift_progress` | 0.5 | native high-platform gate | `rear_lift_progress_reward` |
| `high_platform_rear_reach_progress` | 0.5 | native high-platform gate | `rear_reach_progress_reward` |
| `high_platform_success` | 12.0 | native high-platform gate | `success_reward` |
| `high_platform_failure` | 1.0 | native high-platform gate | `failure_settlement` |
| `high_platform_restore` | -2.0 | native high-platform gate | `recovery_cost` |
| `high_platform_support_loss` | -0.5 | native high-platform gate | `front_loss_cost` |

## Local-only additions

| Term | Weight | Units |
|---|---:|---|
| high_platform_wall_impact | -0.75 | per debounced event |
| high_platform_wall_squeeze | -1.5 | per second, normalized cost bounded [0,1] |
| high_platform_stable_recovery | +2.5 | once per episode |

The four existing potential terms retain weights 0.5 but local runtime replaces best-so-far positive increments with signed discounted potential differences. Their semantics change even though weights do not.

## Exact active server term parameters

### is_terminated

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_is_terminated",
  "params": {},
  "weight": "-5.0"
}
```

### lin_vel_z_l2

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_lin_vel_z_l2",
  "params": {},
  "weight": "-2.0"
}
```

### ang_vel_xy_l2

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_ang_vel_xy_l2",
  "params": {},
  "weight": "-0.06"
}
```

### flat_orientation_l2

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_flat_orientation_l2",
  "params": {},
  "weight": "-0.5"
}
```

### joint_torques_l2

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_joint_torques_l2",
  "params": {
    "asset_cfg": {
      "name": "robot",
      "joint_names": [
        "fl_hipx_joint",
        "fl_hipy_joint",
        "fl_knee_joint",
        "fr_hipx_joint",
        "fr_hipy_joint",
        "fr_knee_joint",
        "hl_hipx_joint",
        "hl_hipy_joint",
        "hl_knee_joint",
        "hr_hipx_joint",
        "hr_hipy_joint",
        "hr_knee_joint"
      ],
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    }
  },
  "weight": "-2.5e-05"
}
```

### joint_acc_l2

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_joint_acc_l2",
  "params": {
    "asset_cfg": {
      "name": "robot",
      "joint_names": [
        "fl_hipx_joint",
        "fl_hipy_joint",
        "fl_knee_joint",
        "fr_hipx_joint",
        "fr_hipy_joint",
        "fr_knee_joint",
        "hl_hipx_joint",
        "hl_hipy_joint",
        "hl_knee_joint",
        "hr_hipx_joint",
        "hr_hipy_joint",
        "hr_knee_joint"
      ],
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    }
  },
  "weight": "-2.0e-07"
}
```

### joint_pos_limits

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_joint_pos_limits",
  "params": {
    "asset_cfg": {
      "name": "robot",
      "joint_names": [
        "fl_hipx_joint",
        "fl_hipy_joint",
        "fl_knee_joint",
        "fr_hipx_joint",
        "fr_hipy_joint",
        "fr_knee_joint",
        "hl_hipx_joint",
        "hl_hipy_joint",
        "hl_knee_joint",
        "hr_hipx_joint",
        "hr_hipy_joint",
        "hr_knee_joint"
      ],
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    }
  },
  "weight": "-5.0"
}
```

### hipx_joint_pos_penalty

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_hipx_joint_pos_penalty",
  "params": {
    "command_name": "base_velocity",
    "asset_cfg": {
      "name": "robot",
      "joint_names": [
        "fl_hipx_joint",
        "fr_hipx_joint",
        "hl_hipx_joint",
        "hr_hipx_joint"
      ],
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "stand_still_scale": "5.0",
    "velocity_threshold": "0.5",
    "command_threshold": "0.1"
  },
  "weight": "-0.4"
}
```

### hipy_joint_pos_penalty

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_hipy_joint_pos_penalty",
  "params": {
    "command_name": "base_velocity",
    "asset_cfg": {
      "name": "robot",
      "joint_names": [
        "fl_hipy_joint",
        "fr_hipy_joint",
        "hl_hipy_joint",
        "hr_hipy_joint"
      ],
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "stand_still_scale": "5.0",
    "velocity_threshold": "0.5",
    "command_threshold": "0.1",
    "ang_cmd_threshold": "0.1",
    "y_cmd_threshold": "0.1",
    "xy_norm_max": "0.1",
    "xz_norm_max": "0.1",
    "sensor_cfg": {
      "name": "height_scanner_base",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "terrain_height_threshold": "0.06",
    "high_terrain_penalty_scale": "0.1",
    "front_joint_names": [
      "fl_hipy_joint",
      "fr_hipy_joint"
    ],
    "active_scale": "0.1"
  },
  "weight": "-0.1"
}
```

### knee_joint_pos_penalty

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_knee_joint_pos_penalty",
  "params": {
    "command_name": "base_velocity",
    "asset_cfg": {
      "name": "robot",
      "joint_names": [
        "fl_knee_joint",
        "fr_knee_joint",
        "hl_knee_joint",
        "hr_knee_joint"
      ],
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "stand_still_scale": "5.0",
    "velocity_threshold": "0.5",
    "command_threshold": "0.1",
    "ang_cmd_threshold": "0.1",
    "y_cmd_threshold": "0.1",
    "xy_norm_max": "0.1",
    "xz_norm_max": "0.1",
    "sensor_cfg": {
      "name": "height_scanner_base",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "terrain_height_threshold": "0.06",
    "high_terrain_penalty_scale": "0.1",
    "front_joint_names": [
      "fl_knee_joint",
      "fr_knee_joint"
    ],
    "active_scale": "0.8"
  },
  "weight": "-0.1"
}
```

### joint_mirror

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_joint_mirror",
  "params": {
    "asset_cfg": {
      "name": "robot",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "mirror_joints": [
      [
        "fl_(hipx|hipy|knee).*",
        "hr_(hipx|hipy|knee).*"
      ],
      [
        "fr_(hipx|hipy|knee).*",
        "hl_(hipx|hipy|knee).*"
      ]
    ]
  },
  "weight": "-0.03"
}
```

### action_rate_l2

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_action_rate_l2",
  "params": {
    "hipy_active_scale": "0.35",
    "knee_active_scale": "1.0"
  },
  "weight": "-0.014"
}
```

### action_smooth_l2

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_action_smooth_l2",
  "params": {
    "hipy_active_scale": "0.5",
    "knee_active_scale": "0.8"
  },
  "weight": "-0.025"
}
```

### undesired_contacts

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_undesired_contacts",
  "params": {
    "sensor_cfg": {
      "name": "contact_forces",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": [
        "^(?!.*.*_wheel).*"
      ],
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "threshold": "1.0"
  },
  "weight": "-1.0"
}
```

### contact_forces

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_contact_forces",
  "params": {
    "sensor_cfg": {
      "name": "contact_forces",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": [
        ".*_wheel"
      ],
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "threshold": "100.0"
  },
  "weight": "-0.00015"
}
```

### track_lin_vel_xy_exp

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_track_lin_vel_xy_exp",
  "params": {
    "command_name": "base_velocity",
    "std": "0.7071067811865476"
  },
  "weight": "5.0"
}
```

### track_ang_vel_z_exp

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_track_ang_vel_z_exp",
  "params": {
    "command_name": "base_velocity",
    "std": "0.7071067811865476"
  },
  "weight": "3.0"
}
```

### feet_slide_ang_z_cmd

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_feet_slide_ang_z_cmd",
  "params": {
    "command_name": "base_velocity",
    "sensor_cfg": {
      "name": "contact_forces",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": [
        ".*_wheel"
      ],
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "asset_cfg": {
      "name": "robot",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": [
        ".*_wheel"
      ],
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "cmd_lin_threshold": "0.1",
    "cmd_ang_threshold": "0.1"
  },
  "weight": "-2.0"
}
```

### stand_still

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_stand_still",
  "params": {
    "command_name": "base_velocity",
    "asset_cfg": {
      "name": "robot",
      "joint_names": [
        "fl_hipx_joint",
        "fl_hipy_joint",
        "fl_knee_joint",
        "fr_hipx_joint",
        "fr_hipy_joint",
        "fr_knee_joint",
        "hl_hipx_joint",
        "hl_hipy_joint",
        "hl_knee_joint",
        "hr_hipx_joint",
        "hr_hipy_joint",
        "hr_knee_joint"
      ],
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    }
  },
  "weight": "-1.0"
}
```

### bad_orientation_penalty

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_bad_orientation_penalty",
  "params": {
    "asset_cfg": {
      "name": "robot",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    }
  },
  "weight": "-1000.0"
}
```

### joint_acc_wheel_l2

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_joint_acc_wheel_l2",
  "params": {
    "asset_cfg": {
      "name": "robot",
      "joint_names": [
        "fl_wheel_joint",
        "fr_wheel_joint",
        "hl_wheel_joint",
        "hr_wheel_joint"
      ],
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": "null",
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    }
  },
  "weight": "-1.0e-07"
}
```

### landing_event

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_landing_event",
  "params": {},
  "weight": "1.0"
}
```

### platform_exit_success

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_platform_exit_success",
  "params": {},
  "weight": "5.0"
}
```

### clearance_progress

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_clearance_progress",
  "params": {},
  "weight": "0.5"
}
```

### descent_step_complete

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_descent_step_complete",
  "params": {},
  "weight": "3.0"
}
```

### descent_rear_follow_delay

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_descent_rear_follow_delay",
  "params": {},
  "weight": "-0.5"
}
```

### descent_rear_roll_consistency

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_descent_rear_roll_consistency",
  "params": {},
  "weight": "-0.2"
}
```

### pure_yaw_xy_drift

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_pure_yaw_xy_drift",
  "params": {
    "cmd_lin_threshold": "0.1",
    "cmd_ang_threshold": "0.1",
    "speed_scale": "0.35"
  },
  "weight": "-0.5"
}
```

### front_hipy_participation_settlement

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_front_hipy_participation_settlement",
  "params": {
    "front_hipy_joint_names": [
      "fl_hipy_joint",
      "fr_hipy_joint"
    ],
    "front_knee_joint_names": [
      "fl_knee_joint",
      "fr_knee_joint"
    ],
    "target_share": "0.5",
    "share_half_width": "0.1",
    "activation_scale": "0.2"
  },
  "weight": "0.1"
}
```

### front_knee_excess

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_front_knee_excess",
  "params": {
    "front_knee_joint_names": [
      "fl_knee_joint",
      "fr_knee_joint"
    ],
    "free_band": "0.55",
    "excess_scale": "0.25"
  },
  "weight": "-0.2"
}
```

### landing_center

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_landing_center",
  "params": {},
  "weight": "0.1"
}
```

### landing_edge

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_landing_edge",
  "params": {},
  "weight": "0.2"
}
```

### world_forward_deficit

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_world_forward_deficit",
  "params": {
    "min_speed_fraction": "0.5",
    "speed_scale": "0.3"
  },
  "weight": "3.0"
}
```

### world_forward_progress

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_world_forward_progress",
  "params": {
    "target_speed_fraction": "0.5"
  },
  "weight": "2.0"
}
```

### path_lateral_deviation

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_path_lateral_deviation",
  "params": {
    "tolerance": "0.25",
    "deviation_scale": "0.35"
  },
  "weight": "1.35"
}
```

### path_heading_error

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_path_heading_error",
  "params": {
    "heading_scale": "0.5"
  },
  "weight": "1.0"
}
```

### non_wheel_leg_contact

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_non_wheel_leg_contact",
  "params": {
    "sensor_cfg": {
      "name": "contact_forces",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": [
        "^(?!(base_link|.*_wheel)$).*"
      ],
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "force_threshold": "20.0",
    "force_scale": "180.0",
    "max_penalty": "1.0"
  },
  "weight": "2.2"
}
```

### non_wheel_leg_scrape

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_non_wheel_leg_scrape",
  "params": {
    "sensor_cfg": {
      "name": "contact_forces",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": [
        "^(?!(base_link|.*_wheel)$).*"
      ],
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "asset_cfg": {
      "name": "robot",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": [
        "^(?!(base_link|.*_wheel)$).*"
      ],
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "force_threshold": "8.0",
    "speed_threshold": "0.08",
    "speed_scale": "0.55",
    "max_penalty": "1.0"
  },
  "weight": "1.1"
}
```

### wheel_impact

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_wheel_impact",
  "params": {
    "sensor_cfg": {
      "name": "contact_forces",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": [
        ".*_wheel"
      ],
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "asset_cfg": {
      "name": "robot",
      "joint_names": "null",
      "joint_ids": [
        "null",
        "null",
        "null"
      ],
      "fixed_tendon_names": "null",
      "fixed_tendon_ids": [
        "null",
        "null",
        "null"
      ],
      "body_names": [
        ".*_wheel"
      ],
      "body_ids": [
        "null",
        "null",
        "null"
      ],
      "object_collection_names": "null",
      "object_collection_ids": [
        "null",
        "null",
        "null"
      ],
      "preserve_order": "false"
    },
    "speed_threshold": "0.1",
    "max_penalty": "1.0"
  },
  "weight": "0.8"
}
```

### stair_straightness

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_stair_straightness",
  "params": {},
  "weight": "0.05"
}
```

### front_riser_contact

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_front_riser_contact",
  "params": {},
  "weight": "-1.0"
}
```

### first_lead_l1

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_first_lead_l1",
  "params": {},
  "weight": "0.5"
}
```

### transition_clearance

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_transition_clearance",
  "params": {},
  "weight": "-1.0"
}
```

### transition_rear_drag

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_transition_rear_drag",
  "params": {},
  "weight": "-0.5"
}
```

### transition_descent_pitch

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_transition_descent_pitch",
  "params": {},
  "weight": "-0.5"
}
```

### transition_rear_knee

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_transition_rear_knee",
  "params": {},
  "weight": "-0.5"
}
```

### transition_rear_thigh

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_transition_rear_thigh",
  "params": {},
  "weight": "-0.75"
}
```

### transition_recovery_rear_posture

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_transition_recovery_rear_posture",
  "params": {},
  "weight": "-1.0"
}
```

### transition_top_front_hold

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_transition_top_front_hold",
  "params": {},
  "weight": "-0.5"
}
```

### transition_descent_body

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_transition_descent_body",
  "params": {},
  "weight": "-2.0"
}
```

### transition_descent_leg_compaction

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_transition_descent_leg_compaction",
  "params": {},
  "weight": "-0.5"
}
```

### transition_stair_skip

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_transition_stair_skip",
  "params": {},
  "weight": "-1.0"
}
```

### transition_front_pair_liftoff

```json
{
  "func": "rl_training.v11_high_platform:platform_reward_transition_front_pair_liftoff",
  "params": {
    "rise_speed_threshold": "0.15"
  },
  "weight": "-0.5"
}
```

### high_platform_stages

```json
{
  "func": "rl_training.v11_high_platform:stage_reward",
  "params": {},
  "weight": "1.0"
}
```

### high_platform_route_progress

```json
{
  "func": "rl_training.v11_high_platform:route_progress_reward",
  "params": {},
  "weight": "2.0"
}
```

### high_platform_front_lift

```json
{
  "func": "rl_training.v11_high_platform:front_lift_potential_reward",
  "params": {},
  "weight": "0.5"
}
```

### high_platform_front_reach

```json
{
  "func": "rl_training.v11_high_platform:front_reach_potential_reward",
  "params": {},
  "weight": "0.5"
}
```

### high_platform_front_clear

```json
{
  "func": "rl_training.v11_high_platform:front_clear_reward",
  "params": {},
  "weight": "1.0"
}
```

### high_platform_front_top_support

```json
{
  "func": "rl_training.v11_high_platform:front_top_support_reward",
  "params": {},
  "weight": "2.0"
}
```

### high_platform_rear_top_support

```json
{
  "func": "rl_training.v11_high_platform:rear_top_support_reward",
  "params": {},
  "weight": "1.5"
}
```

### high_platform_rear_lift_progress

```json
{
  "func": "rl_training.v11_high_platform:rear_lift_progress_reward",
  "params": {},
  "weight": "0.5"
}
```

### high_platform_rear_reach_progress

```json
{
  "func": "rl_training.v11_high_platform:rear_reach_progress_reward",
  "params": {},
  "weight": "0.5"
}
```

### high_platform_success

```json
{
  "func": "rl_training.v11_high_platform:success_reward",
  "params": {},
  "weight": "12.0"
}
```

### high_platform_failure

```json
{
  "func": "rl_training.v11_high_platform:failure_settlement",
  "params": {},
  "weight": "1.0"
}
```

### high_platform_restore

```json
{
  "func": "rl_training.v11_high_platform:recovery_cost",
  "params": {},
  "weight": "-2.0"
}
```

### high_platform_support_loss

```json
{
  "func": "rl_training.v11_high_platform:front_loss_cost",
  "params": {},
  "weight": "-0.5"
}
```
