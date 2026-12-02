from types import SimpleNamespace as NS
import math
import numpy as np
import pytest
import torch

from command_geometry import tracking_components,heading_cost,wrap_angle,slew_velocity
from height_observation import compact_map
from local_terrain import labels_at,local_context,command_motion,ROUGH,STAIR,FLAT
from spec import TRANSITION_LAYOUTS,STAIR_HEIGHTS,COMPACT_HEIGHT_SHAPE
from transition_terrain import transition_mesh,transition_height
from test_platform_sequence import environment
import teacher_rewards as rewards

@pytest.mark.parametrize("command",[(0.3,0,0),(-0.3,0,0),(0,0.3,0),(0,-0.3,0),(0.2,0.3,0.5),(0,0,0.5)])
def test_following_the_current_command_is_never_a_detour(command):
    cmd = torch.tensor([command],dtype=torch.float32)
    _,_,_,deviation = tracking_components(cmd,cmd[:,:2])
    assert deviation.item() == pytest.approx(0,abs=1e-7)

def test_turn_in_place_drift_and_forward_command_side_detour_are_detected():
    cmd = torch.tensor([[0.,0.,0.5],[0.3,0.,0.]])
    _,_,_,deviation = tracking_components(cmd,torch.tensor([[0.2,0.1],[0.,0.3]]))
    assert (deviation>0.2).all()

def test_body_command_transforms_with_heading_and_yaw_sweeps_each_wheel():
    command = torch.tensor([[0.3,0.,0.],[0.,0.,0.5]])
    wheels = torch.tensor([[[.3,.2,0.],[-.3,-.2,0.]]]*2)
    planar,velocity,direction,speed = command_motion(command,torch.tensor([math.pi/2,0.]),wheels,torch.zeros(2,3))
    assert planar[0,1].item() == pytest.approx(.3)
    assert torch.allclose(velocity[1,0],-velocity[1,1])

@pytest.mark.parametrize("ordering",["xy","yx"])
def test_compact_scan_keeps_extents_and_exact_samples(ordering):
    original = torch.arange(41*31).reshape(1,-1)
    reduced = compact_map(original,ordering)
    assert reduced.shape == (1,31*21)
    assert reduced.min() == original.min() and reduced.max() == original.max()
    assert set(reduced[0].tolist()).issubset(set(original[0].tolist()))

@pytest.mark.parametrize("name",list(TRANSITION_LAYOUTS))
def test_mixed_tile_has_physical_mesh_and_correct_boundary_labels(name):
    layout = TRANSITION_LAYOUTS[name]
    cfg = NS(**layout,size=(8.,8.),steps=4,tread_m=.35,gravel_seed=45)
    meshes,origin = transition_mesh(.5,cfg)
    assert meshes and all(mesh.is_watertight for mesh in meshes)
    assert all(np.isfinite(mesh.vertices).all() for mesh in meshes)
    np.testing.assert_allclose(origin[:2],(4,4))
    if cfg.pair[1].startswith("stairs"):
        before,after = transition_height(np.array([.99,1.01]),.5,cfg)
        assert abs(after-before) == pytest.approx(STAIR_HEIGHTS[4],abs=.004)

def mixed_environment():
    env = environment("transition_gravel_stairs_x")
    cfg = env.scene.terrain.cfg.terrain_generator.sub_terrains["transition_gravel_stairs_x"]
    cfg.axis=0;cfg.pair=("rough","stairs_up");cfg.boundary_m=1.;cfg.steps=4;cfg.tread_m=.35
    return env

def test_one_metre_preview_does_not_activate_stair_lifting_on_gravel():
    env = mixed_environment()
    env.scene["robot"].data.body_pos_w[:,:,0] = .10
    context = local_context(env)
    assert context["preview_only"].item()
    assert context["rough_wheels"].all()
    assert not context["stair_wheels"].any()
    assert rewards.stair_speed_tracking(env,"base_velocity").item() == 0

def test_front_stair_rear_gravel_rewards_have_separate_wheel_scopes():
    env = mixed_environment()
    robot = env.scene["robot"]
    robot.data.body_pos_w[0,:2,0]=1.10
    robot.data.body_pos_w[0,2:,0]=.40
    context = local_context(env)
    assert context["stair_wheels"][0,:2].all()
    assert context["rough_wheels"][0,2:].all()
    assert not (context["stair_wheels"]&context["rough_wheels"]).any()

def test_heading_cost_is_strict_and_wraps_at_pi():
    errors = torch.deg2rad(torch.tensor([0.,2.,5.,10.,20.]))
    cost = heading_cost(errors)
    assert cost[0] == 0 and cost[-1] > .99
    assert torch.all(cost[1:]>=cost[:-1])
    assert wrap_angle(torch.tensor(2*math.pi+.1)).item() == pytest.approx(.1,abs=1e-6)

def test_command_slew_cannot_inject_a_sudden_turn():
    previous = torch.zeros(2,3)
    target = torch.tensor([[.5,.4,.8],[-.5,-.4,-.8]])
    applied = slew_velocity(previous,target,.02)
    assert applied[:,:2].abs().max() <= .012001
    assert applied[:,2].abs().max() <= .016001

def test_ascent_heading_cost_does_not_punish_a_requested_turn_as_absolute_heading():
    env = environment("continuous_stairs_up_v3")
    env.scene["robot"].data.body_pos_w[:,:,0] += .8
    robot = env.scene["robot"].data
    robot.heading_w[:] = .25
    assert rewards.ascent_heading_cost(env).item() > .9
    env.command_manager.get_term("base_velocity").desired_heading_w[:] = .25
    env.command_manager.get_command("base_velocity")[:,2] = .5
    robot.root_ang_vel_b[:,2] = .5
    assert rewards.ascent_heading_cost(env).item() == 0
    assert rewards.ascent_yaw_rate_cost(env).item() == 0
