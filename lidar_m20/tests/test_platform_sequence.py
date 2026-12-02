from __future__ import annotations

import math
from types import SimpleNamespace as NS

import pytest
import torch

from kinematics import model_geometry
from platform_rewards import PLATFORM_COUNTERS, PlatformSequence, platform_bad_orientation, platform_update
from spec import PLATFORM_RELIEF
import teacher_rewards as rewards


def sample(**changes):
    values = {
        "eligible": True,"safe":True,"front_gap":0.22,
        "front_lift_onset":False,"rear_lift_onset":False,
        "front_top_support":False,"rear_top_support":False,
        "front_low_support":True,"rear_low_support":True,"all_low_support":False,
        "front_path_x":0.0,"path_speed":0.20,
        "front_extension_work":0.5,"rear_extension_work":0.5,"front_pitch_lift_rate":0.5,
    }
    values.update(changes)
    return {key:torch.tensor([value]) for key,value in values.items()}


def counter(sequence,name):
    return sequence.counts[0,PLATFORM_COUNTERS.index(name)].item()


def front_support(sequence):
    sequence.update(sample(front_lift_onset=True),0.05)
    reward = 0.0
    for _ in range(3):
        reward += float(sequence.update(sample(front_top_support=True),0.05))*0.05
    return reward


def finish(sequence):
    result = float(sequence.update(sample(front_top_support=True,rear_lift_onset=True,
                                         rear_low_support=False),0.05))*0.05
    result += float(sequence.update(sample(front_top_support=True,front_path_x=0.20,
                                          rear_low_support=False),0.05))*0.05
    for _ in range(6):
        result += float(sequence.update(sample(front_top_support=True,rear_top_support=True,
            front_path_x=0.20,rear_low_support=False),0.05))*0.05
    return result


def test_actual_urdf_leg_bounds():
    geometry = model_geometry()
    assert geometry["straight_sagittal_hip_to_wheel_center_m"] == pytest.approx(0.50)
    assert geometry["straight_sagittal_base_to_ground_m"] == pytest.approx(0.59)
    assert geometry["nominal_base_to_ground_m"] == pytest.approx(0.52659915)
    for leg in geometry["legs"].values():
        assert leg["joint_limits"]["knee"]["lower"] < 0 < leg["joint_limits"]["knee"]["upper"]


def test_sequence_requires_support_push_takeoff_drive_and_rear_landing():
    sequence = PlatformSequence(1,"cpu")
    reward = front_support(sequence)
    assert counter(sequence,"front_supports") == 1
    assert sequence.front_hip_relax.item()
    assert sequence.rear_hip_relax.item()
    reward += finish(sequence)
    assert counter(sequence,"rear_pushes") == 1
    assert counter(sequence,"rear_takeoffs") == 1
    assert counter(sequence,"front_drives") == 1
    assert counter(sequence,"sequence_completions") == 1
    assert 7 <= reward <= 9
    assert not sequence.relax.item()
    for _ in range(30):
        repeated = sequence.update(sample(front_top_support=True,rear_top_support=True,front_path_x=0.30),0.05)
        assert repeated.item() == 0


def test_in_place_jumping_has_no_positive_reward_and_times_out():
    sequence = PlatformSequence(1,"cpu")
    value = sequence.update(sample(front_lift_onset=True,path_speed=0.0),0.05)
    assert value.item() <= 0
    for _ in range(34):
        value = sequence.update(sample(path_speed=0.0),0.05)
        assert value.item() <= 0
    assert counter(sequence,"failed_jumps") == 1
    assert not sequence.relax.item()


@pytest.mark.parametrize("gap",[0.10,0.35,0.60])
def test_lifts_outside_15_30cm_do_not_unlock_jump_reward(gap):
    sequence = PlatformSequence(1,"cpu")
    reward = sequence.update(sample(front_lift_onset=True,front_gap=gap),0.05)
    assert reward.item() < 0
    assert sequence.stage.item() == 0
    assert not sequence.relax.item()


def test_rear_first_hop_is_penalized_and_cannot_complete():
    sequence = PlatformSequence(1,"cpu")
    assert sequence.update(sample(rear_lift_onset=True),0.05).item() < 0
    for _ in range(10):
        assert sequence.update(sample(front_top_support=True,rear_top_support=True),0.05).item() == 0
    assert counter(sequence,"front_supports") == counter(sequence,"sequence_completions") == 0


def test_front_drive_without_rear_takeoff_cannot_complete():
    sequence = PlatformSequence(1,"cpu")
    front_support(sequence)
    for _ in range(8):
        reward = sequence.update(sample(front_top_support=True,rear_top_support=True,front_path_x=0.30),0.05)
        assert reward.item() <= 0
    assert counter(sequence,"sequence_completions") == 0


def test_retry_cannot_recover_positive_jump_bonuses():
    sequence = PlatformSequence(1,"cpu")
    sequence.update(sample(front_lift_onset=True),0.05)
    for _ in range(34):
        sequence.update(sample(),0.05)
    sequence.update(sample(all_low_support=True),0.05)
    assert sequence.update(sample(front_lift_onset=True),0.05).item() < 0
    for _ in range(3):
        assert sequence.update(sample(front_top_support=True),0.05).item() <= 0
    assert finish(sequence) <= 0


def test_relief_window_and_episode_reset_are_bounded():
    sequence = PlatformSequence(1,"cpu")
    for _ in range(17):
        sequence.update(sample(),0.05)
    assert not sequence.relax.item()
    sequence.reset(torch.tensor([0]))
    assert sequence.stage.item() == sequence.counts.sum().item() == 0
    sequence.update(sample(),0.05)
    assert sequence.front_hip_relax.item()


class Robot:
    body_names = ["fl_wheel","fr_wheel","hl_wheel","hr_wheel"]
    joint_names = [f"{leg}_{joint}_joint" for leg in ("fl","fr","hl","hr") for joint in ("hipy","knee")]

    def __init__(self,pitch=0.0,roll=0.0):
        gravity = [math.sin(pitch),-math.sin(roll)*math.cos(pitch),-math.cos(roll)*math.cos(pitch)]
        self.data = NS(
            body_pos_w=torch.tensor([[[0.70,0.20,0.09],[0.70,-0.20,0.09],[0.10,0.20,0.09],[0.10,-0.20,0.09]]]),
            body_lin_vel_w=torch.zeros(1,4,3),root_pos_w=torch.tensor([[0.40,0.0,0.53]]),
            root_lin_vel_w=torch.tensor([[0.20,0.0,0.0]]),root_lin_vel_b=torch.tensor([[0.20,0.0,0.0]]),
            root_ang_vel_b=torch.tensor([[0.2,0.5,0.0]]),heading_w=torch.zeros(1),
            joint_pos=torch.tensor([[-0.6,1.0,-0.6,1.0,0.6,-1.0,0.6,-1.0]]),
            default_joint_pos=torch.zeros(1,8),joint_vel=torch.zeros(1,8),applied_torque=torch.zeros(1,8),
            projected_gravity_b=torch.tensor([gravity]))

    def find_bodies(self,names,preserve_order=True):
        return [self.body_names.index(n) for n in names],names

    def find_joints(self,names,preserve_order=True):
        return [self.joint_names.index(n) for n in names],names


def environment(family="single_stairs_up_high_platform",pitch=0.0,roll=0.0):
    robot = Robot(pitch,roll)
    contact = NS(data=NS(net_forces_w=torch.tensor([[[0.,0.,100.]]*4]),
                         net_forces_w_history=torch.tensor([[[[0.,0.,100.]]*4]])),
                 find_bodies=robot.find_bodies)
    terrain = NS(cfg=NS(terrain_generator=NS(sub_terrains={family:NS(proportion=1.0,approach_platform_width=2.0)},num_cols=1)),
                 terrain_types=torch.tensor([0]),terrain_levels=torch.tensor([5]),env_origins=torch.zeros(1,3))
    class Scene:
        def __getitem__(self,name): return robot
    scene = Scene()
    scene.terrain = terrain
    scene.sensors = {"contact_forces":contact}
    term = NS(path_heading_w=torch.zeros(1),path_origin_w=torch.zeros(1,2),is_heading_env=torch.tensor([True]),path_heading_valid=torch.tensor([True]))
    term.desired_heading_w = torch.zeros(1)
    term.command_yaw_acceleration = torch.zeros(1)
    command = torch.tensor([[0.3,0.0,0.0]])
    return NS(scene=scene,num_envs=1,device="cpu",common_step_counter=1,step_dt=0.02,
              command_manager=NS(get_term=lambda _:term,get_command=lambda _:command),
              action_manager=NS(action=torch.zeros(1,16),prev_action=torch.zeros(1,16)))


def test_platform_pitch_relief_keeps_roll_protection():
    env = environment(pitch=0.90)
    runtime = platform_update(env)
    assert runtime["sequence"].relax.item()
    assert not platform_bad_orientation(env).item()
    assert rewards.platform_orientation_cost(env).item() == pytest.approx(math.sin(0.90)**2*PLATFORM_RELIEF["pitch_orientation"])
    rolling = environment(roll=0.90)
    assert not platform_update(rolling)["sequence"].relax.item()
    assert platform_bad_orientation(rolling).item()


@pytest.mark.parametrize("family",["single_stairs_down_high_platform","continuous_stairs_up_v3","continuous_stairs_down_v3"])
def test_pitch_relief_not_applied_to_down_platform_or_stairs(family):
    env = environment(family=family,pitch=0.90)
    assert not platform_update(env)["sequence"].relax.item()
    assert platform_bad_orientation(env).item()


def test_front_hip_pitch_penalty_reduces_only_the_front_pair():
    env = environment()
    args = dict(command_name="base_velocity",asset_cfg=NS(name="robot",joint_ids=[0,2,4,6]),
                stand_still_scale=5.0,velocity_threshold=0.5,command_threshold=0.1)
    value = rewards.platform_joint_position_cost(env,**args)
    assert value.item() == pytest.approx(math.sqrt(2*(0.6*0.10)**2+2*0.6**2))


@pytest.mark.parametrize("family",["continuous_stairs_up_v3","continuous_stairs_down_v3"])
def test_detour_penalty_both_directions_without_punishing_intended_sideways(family):
    env = environment(family)
    env.scene["robot"].data.body_pos_w[:,:,0] += 0.8
    env.scene["robot"].data.root_lin_vel_b[:] = torch.tensor([[0.0,0.3,0.0]])
    assert rewards.lateral_detour_cost(env,"base_velocity").item() > 0
    env.command_manager.get_command("base_velocity")[:] = torch.tensor([[0.0,0.3,0.0]])
    assert rewards.lateral_detour_cost(env,"base_velocity").item() == 0


def test_forward_reward_needs_progress_and_retreat_cancels_it():
    env = environment("continuous_stairs_down_v3")
    env.scene["robot"].data.body_pos_w[:,:,0] += 0.8
    positive = rewards.signed_forward_progress(env,"base_velocity")
    env.scene["robot"].data.root_lin_vel_b[:,0] *= -1
    negative = rewards.signed_forward_progress(env,"base_velocity")
    assert positive.item() > 0 and (positive+negative).item() == pytest.approx(0)
    env.scene["robot"].data.root_lin_vel_b[:] = 0
    assert rewards.signed_forward_progress(env,"base_velocity").item() == 0


def test_vertical_tread_contact_is_not_a_wall_collision():
    env = environment()
    cfg = NS(name="contact_forces",body_ids=[0,1,2,3])
    assert rewards.wheel_face_collision(env,"base_velocity",cfg).item() == 0
    forces = env.scene.sensors["contact_forces"].data.net_forces_w
    forces[:,:,0] = -200
    env.scene["robot"].data.body_pos_w[0,:2,0] = 0.90
    env.common_step_counter += 1
    assert rewards.wheel_face_collision(env,"base_velocity",cfg).item() > 0
