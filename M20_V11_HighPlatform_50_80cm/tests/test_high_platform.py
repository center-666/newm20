"""CPU contracts for platform geometry, perception, outcomes and reset/curriculum.

Does not launch Isaac Sim; adapter tests use explicit synthetic scene data.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import math
from pathlib import Path
import sys
import types
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "source/m20_v11/m20_v11"
BASELINE = ROOT.parent / "M20_6D_V11_V13_20260921"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Isolate the CPU modules from package __init__, which registers Isaac tasks.
package = types.ModuleType("m20_v11")
package.__path__ = [str(PACKAGE)]
sys.modules["m20_v11"] = package
core = load("m20_v11.high_platform_core", PACKAGE / "high_platform_core.py")
geometry = load("m20_v11.high_platform_geometry", PACKAGE / "high_platform_geometry.py")
NS = types.SimpleNamespace


def terrain_cfg(heights=geometry.HEIGHT_LEVELS):
    return NS(size=(8.0, 6.0), height_levels=heights, face_x=3.0,
              approach_distance=1.25, back_margin=0.5)


class GeometryTests(unittest.TestCase):
    def test_actor_still_uses_unmodified_v11_six_dimensional_riser_term(self):
        path = PACKAGE / "high_platform_env_cfg.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        task = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "HighPlatformV11EnvCfg")
        post_init = next(node for node in task.body if isinstance(node, ast.FunctionDef) and node.name == "__post_init__")
        source = ast.unparse(post_init)
        self.assertNotIn("self.observations.policy.height_scan =", source)
        self.assertNotIn("v11_actor_perception", source)
        self.assertIn("self.v11_perception.front_completion_mode = 'bilateral_same_riser'", source)
        baseline = BASELINE / "source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py"
        current = PACKAGE / "tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py"
        current_ast = ast.dump(ast.parse(current.read_text(encoding="utf-8")))
        if baseline.is_file():
            old = baseline.read_text(encoding="utf-8").replace("rl_training", "m20_v11")
            self.assertEqual(ast.dump(ast.parse(old)), current_ast)
        else:
            # Deployable bundle: original checkout is optional; compare the
            # verified Python 3.11 AST fingerprint instead.
            self.assertEqual(hashlib.sha256(current_ast.encode("utf-8")).hexdigest(),
                             "360138f403c2be22fbdc30f46b58266cd3f54bdf44b510e3db3243261d5104a1")

    def test_exact_height_rows_and_safe_lower_origin(self):
        for row, expected in enumerate(geometry.HEIGHT_LEVELS):
            for offset in (0.0, 0.01, 0.5, 0.999):
                meshes, origin = geometry.single_high_platform((row + offset) / 7, terrain_cfg())
                self.assertAlmostEqual(meshes[1].bounds[1, 2], expected)
                self.assertAlmostEqual(meshes[0].bounds[1, 2], 0.0)
                self.assertAlmostEqual(meshes[1].bounds[0, 0], 3.0)
                self.assertAlmostEqual(origin[0], 1.75)
                self.assertEqual(origin[2], 0.0)
                self.assertTrue(all(mesh.is_watertight for mesh in meshes))
                # A single vertical face, no implicit staircase or ramp.
                self.assertEqual(len(np.unique(np.round(meshes[1].vertices[:, 2], 8))), 2)
        self.assertEqual(geometry.height_for_difficulty(1.0), 0.8)

    def test_fixed_endpoint_terrains(self):
        for height in (0.5, 0.8):
            for difficulty in (0.0, 0.3, 0.99, 1.0):
                meshes, _ = geometry.single_high_platform(difficulty, terrain_cfg((height,)))
                self.assertAlmostEqual(meshes[1].bounds[1, 2], height)

    def test_reject_invalid_geometry(self):
        for heights in ((0.49,), (0.81,), (), (0.8, 0.5), (0.5, 0.5), (float("nan"),)):
            with self.assertRaises(ValueError):
                geometry.single_high_platform(0, terrain_cfg(heights))

    def test_actual_v11_detector_recognizes_50_and_80cm(self):
        path = PACKAGE / "tasks/manager_based/locomotion/velocity/mdp/perceptive_spatial.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        names = {"_median3", "_elevation_points_yaw", "extract_nearest_riser_points", "extract_two_risers_points", "extract_three_risers_points"}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        scope = {"torch": torch, "Articulation": object}
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)
        x, y = torch.meshgrid(torch.linspace(-0.65, 1.35, 21), torch.linspace(-0.7, 0.7, 15), indexing="ij")
        for height in (0.5, 0.8):
            z = torch.where(x >= 0.65, height, 0.0)
            hits = torch.stack((x, y, z), dim=-1).transpose(0, 1).reshape(1, -1, 3)
            env = NS(scene=NS(sensors={"scan": NS(data=NS(ray_hits_w=hits))}))
            robot = NS(data=NS(root_pos_w=torch.zeros(1, 3), root_quat_w=torch.tensor([[1., 0., 0., 0.]])))
            points = scope["_elevation_points_yaw"](env, NS(name="scan"), robot)
            result = scope["extract_three_risers_points"](
                points, corridor_half_width=0.2, h_min=0.048, d_end=-0.3,
                min_separation=0.15, signed_edges=True,
            )
            self.assertTrue(result["valid"][0, 0])
            self.assertAlmostEqual(float(result["riser_height"][0, 0]), height, places=5)
            self.assertLessEqual(float(result["riser_height"][0, 0]), 0.85)


def supported_scene(height=0.8, n=2):
    wheels = torch.tensor([[2.2, .32, height + .09], [2.2, -.32, height + .09],
                           [1.6, .32, height + .09], [1.6, -.32, height + .09]]).repeat(n, 1, 1)
    forces = torch.zeros(n, 4, 3); forces[:, :, 2] = 60.0
    base = torch.tensor([1.9, 0.0, height + .58]).repeat(n, 1)
    gravity = torch.tensor([0.0, 0.0, -1.0]).repeat(n, 1)
    return [wheels, forces, base, gravity, torch.zeros(n, 3), torch.zeros(n, 3), torch.full((n,), height)]


class OutcomeTests(unittest.TestCase):
    def support(self, scene):
        return core.platform_support(*scene, 1.25, 4.5, 3.0)

    def test_all_four_supported_on_actual_top(self):
        for height in (0.5, 0.8):
            support, stable = self.support(supported_scene(height))
            self.assertTrue(support.all() and stable.all())

    def test_flight_ground_bypass_and_two_wheels_are_not_success(self):
        for mode in ("flight", "ground", "bypass", "two_wheels", "wall_contact", "fast", "tilt"):
            scene = supported_scene()
            if mode == "flight": scene[1][:] = 0
            if mode == "ground": scene[0][:, :, 2] = .09
            if mode == "bypass": scene[0][:, :, 1] = 3.2
            if mode == "two_wheels": scene[1][:, 2:, :] = 0
            if mode == "wall_contact": scene[1][:, :, 0] = 1000
            if mode == "fast": scene[4][:, 0] = 1.0
            if mode == "tilt": scene[3][:, 2] = -.5
            _, stable = self.support(scene)
            self.assertFalse(stable.any(), mode)

    def test_sustained_support_and_one_shot_reward(self):
        best = torch.zeros(2); frames = torch.zeros(2, dtype=torch.long); succeeded = torch.zeros(2, dtype=torch.bool)
        event_total = torch.zeros(2)
        for step in range(40):
            stable = torch.tensor([True, step % 19 != 18])
            best, frames, succeeded, event, delta = core.update_ledger(best, frames, succeeded,
                                                                      torch.ones(2), stable, 20)
            event_total += event
        torch.testing.assert_close(event_total, torch.tensor([1.0, 0.0]))

    def test_progress_has_finite_episode_budget(self):
        best = torch.zeros(1); frames = torch.zeros(1, dtype=torch.long); success = torch.zeros(1, dtype=torch.bool)
        total = 0.0
        for value in (0.1, 0.4, 0.0, 0.4, 0.8, 0.2, 0.8, 1.0, 1.0):
            best, frames, success, _, delta = core.update_ledger(best, frames, success, torch.tensor([value]),
                                                                 torch.zeros(1, dtype=torch.bool), 20)
            total += float(delta)
        self.assertAlmostEqual(total, 1.0)
        scene = supported_scene(); scene[1][:] = 0
        support, _ = self.support(scene)
        potential = core.bounded_progress(scene[2], scene[5], scene[6], support, 1.25, .58)
        self.assertTrue((potential <= .15).all())

    def test_curriculum_streaks_and_endpoints(self):
        levels = torch.tensor([0, 6, 2]); wins = torch.zeros(3, dtype=torch.long); losses = wins.clone()
        for _ in range(2):
            levels, wins, losses, up, down = core.curriculum_update(levels, torch.tensor([True, True, False]), wins, losses, 7)
        self.assertEqual(levels.tolist(), [1, 6, 2])
        levels, wins, losses, up, down = core.curriculum_update(levels, torch.tensor([True, True, False]), wins, losses, 7)
        self.assertEqual(levels.tolist(), [1, 6, 1])
        self.assertFalse(up[1])
        levels, *_ = core.curriculum_update(torch.tensor([0]), torch.tensor([False]), torch.tensor([0]), torch.tensor([2]), 7)
        self.assertEqual(levels.item(), 0)

    def test_front_lift_only_earns_with_rear_brace(self):
        bottom = torch.tensor([[.20, .35]])
        ground = torch.tensor([0.0]); height = torch.tensor([.8])
        rear_loaded = torch.tensor([[140., 140.]])
        front_loaded = torch.tensor([[100., 100.]])
        braced, share = core.front_lift_with_rear_brace(bottom, ground, height,
                                                       front_loaded, rear_loaded)
        unbraced, _ = core.front_lift_with_rear_brace(bottom, ground, height,
                                                       rear_loaded, front_loaded)
        self.assertGreater(float(braced), 0.0)
        self.assertEqual(float(unbraced), 0.0)
        self.assertGreater(float(share), .55)

    def test_rear_lift_reward_is_locked_until_front_support(self):
        bottom = torch.tensor([[.55, .65]])
        ground = torch.tensor([0.0]); height = torch.tensor([.8])
        front = torch.tensor([[True, True]])
        premature, _ = core.rear_lift_after_front_support(bottom, ground, height,
                                                          front, torch.tensor([False]))
        enabled, ratio = core.rear_lift_after_front_support(bottom, ground, height,
                                                            front, torch.tensor([True]))
        self.assertEqual(float(premature), 0.0)
        self.assertGreater(float(enabled), 0.0)
        self.assertTrue((ratio <= 1).all())


class AdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Explicit API doubles only; no claim of having run Isaac/PhysX.
        managers = types.ModuleType("isaaclab.managers")
        managers.SceneEntityCfg = lambda name: NS(name=name)
        maths = types.ModuleType("isaaclab.utils.math")
        maths.quat_from_euler_xyz = lambda r, p, y: torch.stack((torch.cos(y/2), torch.zeros_like(y),
                                                               torch.zeros_like(y), torch.sin(y/2)), dim=-1)
        for name in ("isaaclab", "isaaclab.utils"):
            stub = types.ModuleType(name); stub.__path__ = []; sys.modules[name] = stub
        sys.modules["isaaclab.managers"] = managers
        sys.modules["isaaclab.utils.math"] = maths
        cls.mdp = load("m20_v11.high_platform_mdp", PACKAGE / "high_platform_mdp.py")

    def make_env(self):
        data = supported_scene()
        names = ["fl_wheel", "fr_wheel", "hl_wheel", "hr_wheel"]
        robot = NS(data=NS(body_pos_w=data[0], root_pos_w=data[2], projected_gravity_b=data[3],
                           root_lin_vel_w=data[4], default_root_state=torch.zeros(2, 13)),
                   cfg=NS(init_state=NS(pos=(0, 0, .58))))
        robot.data.default_root_state[:, 2] = .58
        robot.find_bodies = lambda name: ([names.index(name)], [name])
        robot.write_root_pose_to_sim = lambda pose, env_ids: robot.data.root_pos_w.__setitem__(env_ids, pose[:, :3])
        robot.write_root_velocity_to_sim = lambda velocity, env_ids: None
        forces = torch.zeros(2, 5, 3); forces[:, :4] = data[1]
        contacts = NS(data=NS(net_forces_w=forces), find_bodies=lambda name: (([4], [name]) if name=='base_link' else ([names.index(name)], [name])))
        platform = terrain_cfg()
        generator = NS(num_rows=7, num_cols=4, size=(8, 6), difficulty_range=(0.0, 1.0), sub_terrains={"high_platform":platform})
        terrain = NS(cfg=NS(terrain_generator=generator), terrain_levels=torch.tensor([6,6]))
        terrain.update_env_origins = lambda ids, up, down: terrain.terrain_levels.__setitem__(ids, terrain.terrain_levels[ids]+up.long()-down.long())
        class Scene(dict): pass
        scene=Scene(robot=robot); scene.sensors={"contact_forces":contacts}; scene.terrain=terrain; scene.env_origins=data[5]
        task = NS(landing_margin=.12, support_height_tolerance=.06, support_force=15., min_base_clearance=.25,
                  stable_speed=.5, support_time=.4, route_half_width=1.1, max_roll=.75, max_pitch=1.25,
                  promote_after=2, demote_after=3, front_support_time=.06,
                  minimum_rear_load_share=.55, premature_rear_lift_threshold=.12)
        return NS(scene=scene,cfg=NS(high_platform=task,v11_perception=NS(wheel_radius=.09)),num_envs=2,device='cpu',
                  step_dt=.02,common_step_counter=0,episode_length_buf=torch.ones(2,dtype=torch.long))

    def test_cached_state_partial_reset_and_lower_ground_spawn(self):
        env=self.make_env()
        for step in range(20):
            env.common_step_counter=step
            state=self.mdp.platform_state(env)
            frames=state['frames'].clone()
            self.mdp.platform_success_reward(env);self.mdp.platform_progress_reward(env)
            torch.testing.assert_close(frames,state['frames'])
        self.assertTrue(state['success'].all())
        self.mdp.reset_before_platform(env,torch.tensor([0]))
        self.assertFalse(state['success'][0]);self.assertTrue(state['success'][1])
        self.assertLess(float(env.scene['robot'].data.root_pos_w[0,0]),.11)
        self.assertAlmostEqual(float(env.scene['robot'].data.root_pos_w[0,2]),.60,places=5)
        self.assertEqual(env._v11_last_step,-1)

    def test_base_collision_and_route_bypass_cannot_succeed(self):
        env=self.make_env()
        env.scene.sensors['contact_forces'].data.net_forces_w[0,4,2]=100
        env.scene['robot'].data.root_pos_w[1,1]=1.2
        for step in range(30):
            env.common_step_counter=step
            self.assertFalse(self.mdp.platform_success(env).any())

    def test_curriculum_ignores_initial_reset_and_promotes_before_spawn(self):
        env = self.make_env()
        state = self.mdp._initialize(env)
        env.scene.terrain.terrain_levels[:] = 0
        env.episode_length_buf[:] = 0
        self.mdp.platform_curriculum(env, torch.tensor([0, 1]))
        self.assertEqual(state["losses"].tolist(), [0, 0])
        env.episode_length_buf[:] = 100
        state["success"][:] = True
        self.mdp.platform_curriculum(env, torch.tensor([0, 1]))
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [0, 0])
        self.mdp.platform_curriculum(env, torch.tensor([0, 1]))
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [1, 1])
        env.scene.terrain.terrain_levels[:] = 6
        for _ in range(4):
            self.mdp.platform_curriculum(env, torch.tensor([0, 1]))
        self.assertEqual(env.scene.terrain.terrain_levels.tolist(), [6, 6])

    def test_dt_normalized_events_have_the_same_reward_at_50_and_100hz(self):
        for dt in (.01, .02):
            env = self.make_env()
            env.step_dt = dt
            event_reward = 0.0
            for step in range(1, math.ceil(.4/dt)+6):
                env.common_step_counter = step
                event_reward += float(self.mdp.platform_success_reward(env)[0]) * dt
            self.assertAlmostEqual(event_reward, 1.0, places=5)

    def test_front_support_precedes_rear_lift_reward(self):
        env = self.make_env()
        robot = env.scene["robot"]
        contacts = env.scene.sensors["contact_forces"].data.net_forces_w
        wheels = robot.data.body_pos_w
        wheels[:] = torch.tensor([[2.2,.32,.89],[2.2,-.32,.89],[1.0,.32,.09],[1.0,-.32,.09]])
        contacts.zero_()
        contacts[:, 0:2, 2] = 60.0
        contacts[:, 2:4, 2] = 140.0
        # Both front wheels establish stable platform support first.
        for step in range(3):
            env.common_step_counter = step
            self.mdp.platform_state(env)
        state = env._high_platform_state
        self.assertTrue(state["front_latched"].all())
        self.assertFalse(state["success"].any())
        self.assertTrue((state["front_best"] > 0).all())
        self.assertEqual(float(state["rear_best"].sum()), 0.0)
        # Only after that support gate opens can rear-wheel lift receive credit.
        wheels[:, 2:, :] = torch.tensor([[1.6,.32,.89],[1.6,-.32,.89]])
        for step in range(3, 25):
            env.common_step_counter = step
            self.mdp.platform_state(env)
        self.assertTrue((state["rear_best"] > 0).all())
        self.assertTrue(state["success"].all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
