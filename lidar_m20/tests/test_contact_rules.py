from __future__ import annotations

import pytest
import torch

from contact_rules import classify_riser_contact,landing_impact_cost,surface_support
from riser_guard import RiserLedger
from test_riser_rough_guards import edge,update
from test_teacher import fake_env,tick
import outcomes


def physical_contact(*,ascending=True,upper_support=False,traction=0.0,vertical=100.0,distance=0.10):
    face = edge()
    wheels = torch.zeros(1,4,3)
    # Upper-side tread vs lower-side ground, for either traversal direction.
    side = 1 if ascending else -1
    wheels[:,:,0] = 1.0+side*distance*(1 if upper_support else -1)
    wheels[:,:,2] = (0.12 if upper_support else 0.0)+0.09
    forces = torch.zeros_like(wheels)
    forces[:,:,0] = traction
    forces[:,:,2] = vertical
    result = classify_riser_contact(wheels,forces,face,torch.tensor([ascending]),torch.tensor([True]))
    return result,wheels,forces


@pytest.mark.parametrize("ascending",[True,False])
@pytest.mark.parametrize("traction",[-200.0,0.0,200.0])
def test_tread_support_with_driving_braking_or_large_load_is_not_collision(ascending,traction):
    contact,_,_ = physical_contact(ascending=ascending,upper_support=True,traction=traction,vertical=500)
    assert contact["tread_support"].all()
    assert not contact["face"].any()
    assert not contact["severe"].any()


@pytest.mark.parametrize("ascending",[True,False])
@pytest.mark.parametrize("traction",[-200.0,0.0,200.0])
def test_ground_support_away_from_face_is_not_collision(ascending,traction):
    contact,_,_ = physical_contact(ascending=ascending,traction=traction,distance=0.35)
    assert contact["ground_support"].all()
    assert not contact["face"].any()


@pytest.mark.parametrize("ascending",[True,False])
def test_real_face_load_can_coexist_with_lower_ground_support(ascending):
    contact,_,_ = physical_contact(ascending=ascending,traction=-150 if ascending else 150)
    assert contact["ground_support"].all()
    assert contact["mixed_support_face"].all()
    assert contact["face"].all() and contact["severe"].all()


@pytest.mark.parametrize("ascending",[True,False])
def test_force_toward_the_face_is_not_a_face_reaction(ascending):
    contact,_,_ = physical_contact(ascending=ascending,traction=150 if ascending else -150)
    assert contact["ground_support"].all()
    assert not contact["face"].any()


def test_negative_vertical_force_or_hanging_wheel_is_not_support():
    _,wheels,forces = physical_contact()
    forces[:,:,2] = -100
    assert not surface_support(wheels,forces,torch.zeros(1,4)).any()
    forces[:,:,2] = 100
    wheels[:,:,2] += 0.20
    assert not surface_support(wheels,forces,torch.zeros(1,4)).any()


@pytest.mark.parametrize("previous_support",[True,False])
def test_steady_support_has_no_landing_cost_regardless_of_load(previous_support):
    _,_,forces = physical_contact(vertical=2000)
    force_cost,speed_cost,_ = landing_impact_cost(forces,torch.ones(1,4,dtype=torch.bool),
        torch.full((1,4),previous_support),torch.zeros(1,4))
    assert force_cost.item() == speed_cost.item() == 0


def test_hard_touchdown_has_separate_cost_which_is_not_repeated():
    _,_,forces = physical_contact(vertical=1000)
    support = torch.ones(1,4,dtype=torch.bool)
    cost,speed,touchdown = landing_impact_cost(forces,support,~support,torch.ones(1,4))
    assert cost.item() > 0 and speed.item() > 0 and touchdown.all()
    cost,speed,touchdown = landing_impact_cost(forces,support,support,torch.ones(1,4))
    assert cost.item() == speed.item() == 0 and not touchdown.any()


def test_legacy_false_collision_cannot_dirty_confirmed_tread_support(fake_env):
    ledger = RiserLedger(1,"cpu")
    _,debug = update(ledger,land=True)
    fake_env._teacher_riser_runtime = {"ledger":ledger,"debug":debug,
        "enabled_columns":torch.tensor([True]),"statistics":{}}
    tick(fake_env,riser_face_contact=True,severe_impact=True)
    state = outcomes._state(fake_env)
    assert not state["flight_dirty"].item()
    assert state["counts"][0,6:].sum().item() == 0
