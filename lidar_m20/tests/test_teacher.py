from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace as NS
import types
import importlib.util
import sys

import numpy as np
import pytest
import torch
from tensordict import TensorDict

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gravel import gravel_mesh
import outcomes
from policy import SingleTeacherActorCritic, runner_config
from spec import (STAIR_HEIGHTS, PLATFORM_HEIGHTS, PLATFORM_TARGET_HEIGHTS,
                  PLATFORM_WIDTH_M, BODY_LENGTH_M, TERRAIN_MIX, column_names, validate_contract,
                  HEIGHT_SCAN_SHAPE,ACTOR_OBSERVATION_DIM,CRITIC_OBSERVATION_DIM)


def test_every_requested_terrain_has_actual_columns():
    validate_contract()
    assert set(column_names()) == set(TERRAIN_MIX)
    assert STAIR_HEIGHTS == tuple(cm/100 for cm in range(8, 23, 2))
    assert PLATFORM_TARGET_HEIGHTS == (0.5, 0.6, 0.7, 0.8)
    assert PLATFORM_WIDTH_M >= 2*BODY_LENGTH_M
    assert set(PLATFORM_TARGET_HEIGHTS).issubset(PLATFORM_HEIGHTS)


def test_default_height_scan_matches_actor_critic_contract():
    assert len(torch.arange(-2.0,2.0+1e-9,0.1)) == HEIGHT_SCAN_SHAPE[0]
    assert len(torch.arange(-1.5,1.5+1e-9,0.1)) == HEIGHT_SCAN_SHAPE[1]
    assert ACTOR_OBSERVATION_DIM == 710 and CRITIC_OBSERVATION_DIM == 713


def test_gravel_has_bounded_physical_rocks_and_clear_spawn():
    cfg = NS(size=(4, 4), border_width=0.25, spawn_pad_width=2.0,
             gravel_seed=45, cell_size=0.24, density=0.75, rock_height_range=(0.02, 0.12))
    meshes, origin = gravel_mesh(1.0, cfg)
    again, _ = gravel_mesh(1.0, cfg)
    assert len(meshes) > 10
    np.testing.assert_allclose(origin, (2, 2, 0))
    np.testing.assert_allclose(np.concatenate([m.vertices for m in meshes]),
                               np.concatenate([m.vertices for m in again]))
    for rock in meshes[1:]:
        assert rock.is_watertight
        assert rock.bounds[1, 2] <= 0.12 + 1e-8
        assert rock.bounds[0, 2] < 0
        center_xy = rock.centroid[:2]
        assert max(abs(center_xy-origin[:2])) > 1.0


def test_single_policy_shapes_gradients_and_bounded_exploration():
    obs = TensorDict({"policy": torch.randn(8, ACTOR_OBSERVATION_DIM), "critic": torch.randn(8, CRITIC_OBSERVATION_DIM)}, batch_size=[8])
    cfg = runner_config()["policy"].copy()
    cfg.pop("class_name")
    actor = SingleTeacherActorCritic(obs, {"policy": ["policy"], "critic": ["critic"]}, 16, **cfg)
    assert not hasattr(actor, "experts") and not hasattr(actor.actor, "gate")
    actions = actor.act(obs)
    assert actions.shape == (8, 16)
    assert actor.evaluate(obs).shape == (8, 1)
    loss = -actor.get_actions_log_prob(actions).mean() + actor.evaluate(obs).square().mean()
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in actor.parameters() if p.grad is not None)
    with torch.no_grad():
        actor.log_std.fill_(100)
    actor.act(obs)
    assert actor.action_std.max() <= 0.80001


class FakeScene:
    def __init__(self):
        terrain_cfg = NS(proportion=1.0, border_width=1.0)
        generator = NS(sub_terrains={"continuous_stairs_up_v3": terrain_cfg}, num_cols=1, size=(8, 8))
        self.terrain = NS(cfg=NS(terrain_generator=generator),
                          terrain_types=torch.tensor([0]), terrain_levels=torch.tensor([3]),
                          env_origins=torch.zeros(1, 3))
        self.robot = NS(data=NS(projected_gravity_b=torch.tensor([[0., 0., -1.]]),
                               root_lin_vel_b=torch.tensor([[0.3, 0., 0.]])))

    def __getitem__(self, name):
        return self.robot


@pytest.fixture
def fake_env(monkeypatch):
    env = NS(num_envs=1, device="cpu", step_dt=0.02, common_step_counter=0,
             scene=FakeScene(), command_manager=NS(get_command=lambda _: torch.tensor([[0.3, 0, 0]])),
             termination_manager=NS(terminated=torch.tensor([False])))
    # Exercise the outcome consumer using synthetic physical events. The real
    # Isaac contact/scan detector still needs the documented server smoke check.
    module = NS(_stair_landing_escrow_update=lambda *args, **kwargs: None)
    real_import = outcomes.importlib.import_module
    monkeypatch.setattr(outcomes.importlib, "import_module",
        lambda name, *a, **k: module if name.endswith("velocity.mdp.rewards") else real_import(name, *a, **k))
    return env


def tick(env, **changes):
    env.common_step_counter += 1
    zeros = lambda: torch.zeros(1, 4, dtype=torch.bool)
    event = {name: zeros() for name in ("encounter_start", "attempt_start", "riser_face_contact",
             "failed_probe", "severe_impact", "qualified_start", "support_success")}
    event.update(stair=torch.tensor([True]), wheel_edge_distance=torch.full((1, 4), 0.25),
                 latched_target_surface_height=torch.full((1, 4), 0.1),
                 wheel_center_pos_w=torch.tensor([[[0., 0., 0.19]]*4]),
                 support_force_valid=torch.ones(1, 4, dtype=torch.bool),
                 wheel_vertical_velocity_w=torch.zeros(1, 4))
    for key, value in changes.items():
        event[key] = torch.full((1, 4), value, dtype=torch.bool) if isinstance(value, bool) else value
    env._m20_stair_landing_event_debug = event
    return outcomes.first_attempt_reward(env, "base_velocity", NS(), NS(), NS(name="robot"))


def resolve_support(env):
    tick(env, support_success=True)
    for _ in range(6):
        tick(env)


def test_first_lift_needs_anticipation_crossing_and_stable_support(fake_env):
    tick(fake_env, encounter_start=True)
    tick(fake_env, attempt_start=True, qualified_start=True)
    tick(fake_env, support_success=True)
    state = outcomes._state(fake_env)
    assert state["counts"][0, 2] == 0  # One support frame is insufficient.
    for _ in range(6):
        tick(fake_env)
    assert state["counts"][0, :4].tolist() == [4, 4, 4, 4]


@pytest.mark.parametrize("mode", ["repeat", "contact_first", "late_lift", "never_lift"])
def test_probing_or_missing_lift_never_earns_first_success(fake_env, mode):
    tick(fake_env, encounter_start=True)
    if mode == "contact_first":
        tick(fake_env, riser_face_contact=True)
    if mode != "never_lift":
        tick(fake_env, attempt_start=True, qualified_start=(mode != "late_lift"))
    if mode == "repeat":
        tick(fake_env, failed_probe=True)
        tick(fake_env, attempt_start=True, qualified_start=True)
    if mode != "never_lift":
        resolve_support(fake_env)
    outcomes.flush_episode_metrics(fake_env, [0])
    result = outcomes.report(fake_env)["all"]
    assert result["encounters"] == 4
    assert result["first_lift_success_rate"] == 0


def test_complete_flight_needs_all_wheels_and_stable_exit(fake_env):
    tick(fake_env, encounter_start=True)
    positions = torch.tensor([[[3.3, 0, 0.19]]*4])
    positions[0, 3, 0] = 2.9  # Rear wheel is still on the flight.
    for _ in range(15):
        tick(fake_env, wheel_center_pos_w=positions)
    assert not outcomes._state(fake_env)["flight_success"].item()
    positions[0, 3, 0] = 3.3
    for _ in range(12):
        tick(fake_env, wheel_center_pos_w=positions)
    assert outcomes._state(fake_env)["flight_success"].item()
    # Curriculum updates the row before the reset hook; report the OLD row.
    fake_env.scene.terrain.terrain_levels[:] = 4
    fake_env._m20_stair_success_history = torch.ones(1,20)
    fake_env._m20_stair_success_count = torch.tensor([20])
    fake_env._m20_stair_success_cursor = torch.tensor([3])
    outcomes.flush_episode_metrics(fake_env, [0])
    report = outcomes.report(fake_env)
    assert report["all"]["stair_success_rate"] == 1
    assert "continuous_stairs_up_v3/level_03" in report
    assert fake_env._m20_stair_success_history.sum() == 0
    assert fake_env._m20_stair_success_count.item() == 0


def test_fatal_after_exit_still_counts_as_failure(fake_env):
    tick(fake_env, encounter_start=True)
    outcomes._state(fake_env)["flight_success"][:] = True
    fake_env.termination_manager.terminated[:] = True
    outcomes.flush_episode_metrics(fake_env, [0])
    assert outcomes.report(fake_env)["all"]["stair_success_rate"] == 0


def test_rates_pool_counts_and_empty_bins_are_undefined():
    result = outcomes.summarize(dict(encounters=10, first_lifts=5, first_successes=2,
                                    stair_episodes=4, stair_successes=1))
    assert result["first_lift_success_rate"] == 0.2
    assert result["first_lift_success_given_lift"] == 0.4
    assert result["stair_success_rate"] == 0.25
    assert outcomes.summarize({})["stair_success_rate"] is None


def test_descent_not_in_ascent_first_lift_denominator(fake_env):
    cfg = fake_env.scene.terrain.cfg.terrain_generator.sub_terrains.pop("continuous_stairs_up_v3")
    fake_env.scene.terrain.cfg.terrain_generator.sub_terrains["continuous_stairs_down_v3"] = cfg
    tick(fake_env, encounter_start=True)
    outcomes.flush_episode_metrics(fake_env, [0])
    result = outcomes.report(fake_env)["stairs"]
    assert result["stair_episodes"] == 1
    assert result["encounters"] == 0
    assert result["first_lift_success_rate"] is None


def test_outcome_reward_cached_per_control_step(fake_env):
    first = tick(fake_env, encounter_start=True)
    counts = outcomes._state(fake_env)["counts"].clone()
    repeated = outcomes.first_attempt_reward(fake_env, "base_velocity", NS(), NS(), NS(name="robot"))
    assert torch.equal(first, repeated)
    assert torch.equal(counts, outcomes._state(fake_env)["counts"])


@pytest.mark.parametrize("ascending", [True, False])
def test_actual_old_platform_generator_all_target_heights(monkeypatch, ascending):
    # Execute the REAL downloaded terrain generator with real trimesh/numpy.
    # Only Isaac's configuration/import containers are replaced on this CPU host.
    for name in ("isaaclab", "isaaclab.terrains", "isaaclab.terrains.trimesh",
                 "isaaclab.terrains.trimesh.mesh_terrains_cfg", "isaaclab.utils"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    sys.modules["isaaclab.utils"].configclass = lambda cls: cls
    sys.modules["isaaclab.terrains.trimesh"].mesh_terrains = NS()
    mesh_cfg = sys.modules["isaaclab.terrains.trimesh.mesh_terrains_cfg"]
    mesh_cfg.MeshPyramidStairsTerrainCfg = type("MeshCfg", (NS,), {})
    mesh_cfg.MeshInvertedPyramidStairsTerrainCfg = type("InvertedCfg", (NS,), {})
    source = (Path(__file__).resolve().parents[2] /
        "T26_teacher_student/repository/m20/m20_rl_training2/source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/adaptive_stairs_terrain.py")
    module_spec = importlib.util.spec_from_file_location("_old_platform_mesh_test", source)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    rows = len(PLATFORM_HEIGHTS)
    cfg = module.MeshAdaptiveSingleStepTerrainCfg(size=(8,8), step_heights=PLATFORM_HEIGHTS,
        step_widths=(0.35,)*rows, step_width_ranges=((0.30,0.40),)*rows,
        approach_platform_width=PLATFORM_WIDTH_M, ascending_from_center=ascending)
    for target in PLATFORM_TARGET_HEIGHTS:
        row = PLATFORM_HEIGHTS.index(target)
        meshes, origin = module.adaptive_single_step_terrain((row+0.5)/rows, cfg)
        assert all(mesh.is_watertight for mesh in meshes)
        assert max(mesh.bounds[1,2] for mesh in meshes) == pytest.approx(target)
        assert origin[2] == pytest.approx(0 if ascending else target)
        center_support = [mesh for mesh in meshes if np.all(mesh.bounds[0,:2] < [4,4])
                          and np.all(mesh.bounds[1,:2] > [4,4])]
        assert max(mesh.bounds[1,2] for mesh in center_support) == pytest.approx(origin[2])
        if not ascending:
            top = meshes[-1]
            assert min(top.extents[:2]) >= 2*BODY_LENGTH_M
    for row, expected in enumerate(STAIR_HEIGHTS):
        stage, height, tread = module.resolve_stair_stage_geometry_randomized(
            (row+0.5)/len(STAIR_HEIGHTS), STAIR_HEIGHTS,(0.35,)*len(STAIR_HEIGHTS),
            ((0.30,0.40),)*len(STAIR_HEIGHTS))
        assert stage == row and height == pytest.approx(expected)
        assert 0.30 <= tread <= 0.40
