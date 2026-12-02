from __future__ import annotations

from types import SimpleNamespace as NS

import pytest
import torch

from riser_guard import RiserLedger, nearest_riser, scan_riser_edges, stair_riser_reward, riser_report, flush_riser_metrics
from rough_guard import rough_behavior_cost, rough_update, flush_rough_metrics, rough_report
from family_diagnostics import flush_family_metrics, family_report
from spec import ROUGH_GUARD
from test_teacher import fake_env, tick, resolve_support
from test_platform_sequence import environment
import outcomes
import teacher_rewards as rewards


def edge(index=0, gap=0.05, lower=0.0, upper=0.12):
    normal = torch.zeros(1,4,2)
    normal[:,:,0] = 1.0
    xy = torch.zeros(1,4,2)
    xy[:,:,0] = 1.0+index*0.35
    return dict(index=torch.full((1,4),index,dtype=torch.long),valid=torch.ones(1,4,dtype=torch.bool),
                normal=normal,xy=xy,gap=torch.full((1,4),gap),
                lower=torch.full((1,4),lower),upper=torch.full((1,4),upper))


def update(ledger,face=None,*,collision=False,severe=False,enabled=True,ascending=True,land=False):
    face = edge() if face is None else face
    wheels = torch.zeros(1,4,3)
    wheels[:,:,:2] = face["xy"]
    wheels[:,:,0] -= 0.09+face["gap"]
    wheels[:,:,2] = face["lower"]+0.09
    forces = torch.zeros(1,4,3)
    forces[:,:,2] = 50.0
    if collision:
        forces[:,:,0] = (150.0 if severe else 60.0)*(-1 if ascending else 1)
        if not ascending:
            # A downward-flight face can only push a lower-side wheel from
            # the inner upper tread toward the outer lower tread.
            wheels[:,:,0] = face["xy"][:,:,0]+0.09+face["gap"]
    if land:
        wheels[:,:,0] = face["xy"][:,:,0]+0.15
        wheels[:,:,2] = (face["upper"] if ascending else face["lower"])+0.09
    return ledger.update(face,wheels,torch.zeros_like(wheels),forces,torch.tensor([enabled]),
                         torch.tensor([ascending]),0.02)


@pytest.mark.parametrize("ascending",[True,False])
def test_collision_rearms_on_each_later_riser_and_keeps_rear_wheels(ascending):
    ledger = RiserLedger(1,"cpu")
    for index in range(3):
        current = edge(index=index,lower=index*0.12,upper=(index+1)*0.12)
        reward,debug = update(ledger,current,collision=True,ascending=ascending)
        assert debug["face_onset"].all()
        assert reward.item() < 0
        for _ in range(3):
            _,debug = update(ledger,current,collision=True,ascending=ascending)
            assert not debug["face_onset"].any()
    assert ledger.collided[0,:,:3].all()
    assert ledger.face_events.sum().item() == 12
    ledger.reset(torch.tensor([0]))
    assert ledger.face_events.sum().item() == 0
    assert not ledger.collided.any()


def test_severe_impact_and_recontact_are_separate_from_a_continuous_contact():
    ledger = RiserLedger(1,"cpu")
    update(ledger,collision=True)
    _,debug = update(ledger,collision=True,severe=True)
    assert not debug["face_onset"].any()
    assert debug["severe_onset"].all()
    update(ledger)
    _,debug = update(ledger,collision=True)
    assert debug["face_onset"].all()
    assert ledger.face_events.sum().item() == 8


@pytest.mark.parametrize("ascending",[True,False])
def test_support_on_every_tread_is_not_a_face_collision_and_bonus_is_once(ascending):
    ledger = RiserLedger(1,"cpu")
    update(ledger,ascending=ascending)
    integrated_reward = 0.0
    for _ in range(8):
        reward,debug = update(ledger,land=True,ascending=ascending)
        assert not debug["face"].any()
        integrated_reward += reward.item()*0.02
    assert integrated_reward == pytest.approx(4.0)
    assert ledger.crossed[0,:,0].all()
    assert ledger.clean_paid[0,:,0].all()
    for _ in range(6):
        reward,_ = update(ledger,land=True,ascending=ascending)
        assert reward.item() == 0


def test_collided_riser_never_gets_clean_crossing_bonus():
    ledger = RiserLedger(1,"cpu")
    update(ledger,collision=True)
    for _ in range(7):
        reward,debug = update(ledger,land=True)
        assert not debug["clean_event"].any()
        assert reward.item() <= 0
    assert ledger.crossed[0,:,0].all()


def test_a_face_first_seen_after_crossing_cannot_earn_clean_bonus():
    ledger = RiserLedger(1,"cpu")
    behind = edge(gap=-0.2)
    for _ in range(8):
        reward,debug = update(ledger,behind,land=True)
        assert not debug["clean_event"].any()
        assert reward.item() == 0
    assert ledger.crossed[0,:,0].all()


@pytest.mark.parametrize("ordering",["xy","yx"])
@pytest.mark.parametrize("ascending",[True,False])
def test_perfect_scan_extracts_multiple_actual_risers_up_and_down(ordering,ascending):
    x = torch.arange(-1.8,1.8001,0.1)
    y = torch.arange(-0.4,0.4001,0.1)
    xx,yy = torch.meshgrid(x,y,indexing="xy" if ordering == "xy" else "ij")
    height_index = torch.floor(((xx.abs()-0.8)/0.3).clamp(min=0)).clamp(max=3)
    zz = height_index*0.12*(1 if ascending else -1)
    hits = torch.stack((xx.flatten(),yy.flatten(),zz.flatten()),-1)[None]
    edges = scan_riser_edges(hits,torch.zeros(1,3),torch.tensor([0.12]),len(x),len(y),ordering)
    assert set(edges["index"][edges["valid"]].tolist()) == {0,1,2}
    wheels = torch.tensor([[[1.0,0.0,0.09]]*4])
    nearest = nearest_riser(wheels,edges,torch.tensor([True]))
    assert nearest["valid"].all()
    assert not nearest_riser(wheels,edges,torch.tensor([False]))["valid"].any()


def rough_inputs(wheel_bottom=0.02,surface=0.0):
    wheels = torch.tensor([[[0.,0.,wheel_bottom+0.09]]*4])
    x,y = torch.meshgrid(torch.arange(-0.2,0.21,0.1),torch.arange(-0.2,0.21,0.1),indexing="ij")
    hits = torch.stack((x.flatten(),y.flatten(),torch.full_like(x,surface).flatten()),-1)[None]
    return wheels,hits


def test_rough_small_terrain_adaptation_allowed_but_stair_sized_lift_penalized():
    enabled = torch.tensor([True])
    wheels,hits = rough_inputs(wheel_bottom=0.05)
    small,_,_ = rough_behavior_cost(wheels,hits,torch.ones(1,4,dtype=torch.bool),enabled,torch.zeros(1),0.02)
    assert small.item() == 0
    wheels,hits = rough_inputs(wheel_bottom=0.20)
    excessive,_,_ = rough_behavior_cost(wheels,hits,torch.ones(1,4,dtype=torch.bool),enabled,torch.zeros(1),0.02)
    assert excessive.item() > 0


def test_needed_rock_clearance_not_measured_from_global_flat_ground():
    wheels,hits = rough_inputs(wheel_bottom=0.16,surface=0.12)
    value,_,_ = rough_behavior_cost(wheels,hits,torch.ones(1,4,dtype=torch.bool),torch.tensor([True]),torch.zeros(1),0.02)
    assert value.item() == 0


def test_rough_jump_penalty_has_grace_and_does_not_leak_to_stairs():
    wheels,hits = rough_inputs(wheel_bottom=0.30)
    air = torch.zeros(1)
    for _ in range(5):
        _,jump,state = rough_behavior_cost(wheels,hits,torch.zeros(1,4,dtype=torch.bool),torch.tensor([True]),air,0.02)
        air = state["air_time"]
        assert jump.item() == 0
    _,jump,_ = rough_behavior_cost(wheels,hits,torch.zeros(1,4,dtype=torch.bool),torch.tensor([True]),torch.tensor([0.30]),0.02)
    assert jump.item() > 0
    lift,jump,_ = rough_behavior_cost(wheels,hits,torch.zeros(1,4,dtype=torch.bool),torch.tensor([False]),torch.tensor([0.30]),0.02)
    assert lift.item() == jump.item() == 0


def test_missing_scan_has_no_invented_rough_lift_penalty():
    wheels,hits = rough_inputs(wheel_bottom=0.30)
    hits[:] = torch.nan
    lift,jump,_ = rough_behavior_cost(wheels,hits,torch.zeros(1,4,dtype=torch.bool),torch.tensor([True]),torch.tensor([0.30]),0.02)
    assert lift.item() == jump.item() == 0


@pytest.mark.parametrize("family",["gravel_rough","random_rough","perlin_rough"])
def test_rough_false_positive_old_step_events_cannot_earn_stair_reward(fake_env,family):
    terrain = fake_env.scene.terrain
    config = terrain.cfg.terrain_generator.sub_terrains.pop("continuous_stairs_up_v3")
    terrain.cfg.terrain_generator.sub_terrains[family] = config
    assert tick(fake_env,encounter_start=True).item() == 0
    assert tick(fake_env,attempt_start=True,qualified_start=True).item() == 0
    resolve_support(fake_env)
    assert outcomes._state(fake_env)["counts"].sum().item() == 0
    assert outcomes.report(fake_env) == {}


@pytest.mark.parametrize("family",["gravel_rough","random_rough","perlin_rough"])
def test_rough_has_neither_stair_speed_bonus_nor_platform_relief(family):
    env = environment(family)
    assert rewards.stair_speed_tracking(env,"base_velocity").item() == 0
    from platform_rewards import platform_update
    assert not platform_update(env)["sequence"].relax.item()


def test_riser_counters_label_each_wheel_height_and_step():
    ledger = RiserLedger(1,"cpu")
    update(ledger,edge(index=2,lower=0.24,upper=0.36),collision=True)
    env = NS(_teacher_riser_runtime={"ledger":ledger,"statistics":{}})
    flush_riser_metrics(env,torch.tensor([0]),["continuous_stairs_down_v3"],torch.tensor([2]),torch.tensor([0]))
    report = riser_report(env)
    assert report["all"]["collision_rate"] == 1
    assert "continuous_stairs_down_v3/height_12cm/riser_03/hl_wheel" in report
    assert not ledger.encountered.any()


def test_family_reward_statistics_do_not_mix_gravel_with_stairs():
    env = NS(reward_manager=NS(_episode_sums={"stair_speed_tracking":torch.tensor([0.,4.]),
                                            "rough_high_lift":torch.tensor([-2.,0.])}),
             episode_length_buf=torch.tensor([100,100]),step_dt=0.02)
    flush_family_metrics(env,torch.tensor([0,1]),torch.tensor([0,1]),["gravel_rough","continuous_stairs_up_v3"])
    report = family_report(env)
    assert report["gravel_rough"]["reward_per_second/stair_speed_tracking"] == 0
    assert report["stairs_up"]["reward_per_second/stair_speed_tracking"] == 2


def test_integration_stair_collision_marks_episode_unclean(fake_env):
    ledger = RiserLedger(1,"cpu")
    _,debug = update(ledger,collision=True)
    fake_env._teacher_riser_runtime = {"ledger":ledger,"debug":debug,
        "enabled_columns":torch.tensor([True]),"statistics":{}}
    reward = tick(fake_env)
    assert reward.item() == 0  # Contact charge belongs to the riser guard.
    assert outcomes._state(fake_env)["flight_dirty"].item()
    outcomes.flush_episode_metrics(fake_env,[0])
    assert riser_report(fake_env)["all"]["collided_wheel_encounters"] == 4


def scan_env(family):
    env = environment(family)
    x = torch.arange(-2,2.0001,0.1)
    y = torch.arange(-1.5,1.5001,0.1)
    xx,yy = torch.meshgrid(x,y,indexing="xy")
    zz = torch.floor(((xx.abs()-0.8)/0.3).clamp(min=0)).clamp(max=3)*0.18
    hits = torch.stack((xx.flatten(),yy.flatten(),zz.flatten()),-1)[None]
    scanner = NS(cfg=NS(pattern_cfg=NS(size=(4.0,3.0),resolution=0.1,ordering="xy")),
                 data=NS(ray_hits_w=hits))
    env.scene.sensors["height_scanner"] = scanner
    env.scene["robot"].data.body_pos_w[0,:,0] = 0.94
    env.scene.sensors["contact_forces"].data.net_forces_w[:,:,0] = -100
    return env,NS(name="height_scanner"),NS(name="contact_forces",body_ids=[0,1,2,3]),NS(name="robot",body_ids=[0,1,2,3])


def test_real_riser_reward_pipeline_excludes_gravel_and_detects_stairs():
    stair,scanner,contact,wheels = scan_env("continuous_stairs_up_v3")
    stair_reward = stair_riser_reward(stair,scanner,contact,wheels)
    assert stair_reward.item() < 0
    assert stair._teacher_riser_runtime["ledger"].collided.any()
    gravel,scanner,contact,wheels = scan_env("gravel_rough")
    gravel_reward = stair_riser_reward(gravel,scanner,contact,wheels)
    assert gravel_reward.item() == 0
    assert not gravel._teacher_riser_runtime["ledger"].encountered.any()


def test_rough_metrics_are_flushed_per_family_and_reset():
    env,scanner,contact,wheels = scan_env("gravel_rough")
    env.scene["robot"].data.body_pos_w[:,:,2] = 0.35
    rough_update(env,scanner,contact,wheels)
    flush_rough_metrics(env,torch.tensor([0]),torch.tensor([0]))
    assert rough_report(env)["gravel_rough"]["control_steps"] == 1
    assert env._teacher_rough_guard["counts"].sum() == 0


def test_stair_speed_bonus_requires_real_forward_motion():
    env = environment("continuous_stairs_up_v3")
    env.scene["robot"].data.body_pos_w[:,:,0] += 0.8
    assert rewards.stair_speed_tracking(env,"base_velocity").item() > 0
    env.scene["robot"].data.root_lin_vel_b[:] = 0
    assert rewards.stair_speed_tracking(env,"base_velocity").item() == 0
