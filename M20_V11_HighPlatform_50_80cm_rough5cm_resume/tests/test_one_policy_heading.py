"""CPU contracts for ascent heading hold, turn commands and anti-snap costs."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import math
import torch

path = Path(__file__).resolve().parents[1] / "source/m20_v11/m20_v11/one_policy_heading.py"
spec = importlib.util.spec_from_file_location("heading_cpu", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def quat_yaw(yaw):
    return torch.stack((torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)), -1)


def fake_env(n=1):
    yaw = torch.zeros(n)
    robot = NS(data=NS(root_quat_w=quat_yaw(yaw), root_ang_vel_b=torch.zeros(n, 3)))
    class Scene(NS):
        def __getitem__(self, key):
            return getattr(self, key)
    env = NS(num_envs=n, device="cpu", common_step_counter=0, step_dt=.02,
             episode_length_buf=torch.ones(n, dtype=torch.long),
             scene=Scene(robot=robot, terrain=NS(terrain_types=torch.full((n,), 4, dtype=torch.long))),
             cfg=NS(v11_perception=NS(ascending_stair_terrain_type_ids=(4,), forward_command_threshold=.05),
                    one_policy_heading=NS(heading_deadband=math.radians(2), heading_scale=math.radians(5),
                                          max_yaw_acceleration=1.5, yaw_rate_scale=.5,
                                          yaw_acceleration_deadband=.25, yaw_acceleration_scale=2.0)),
             command_manager=NS(get_command=lambda key: env.command))
    env.command = torch.tensor([[.3, 0., 0.]]).repeat(n, 1)
    return env


class HeadingMathTests(unittest.TestCase):
    def test_wrapping_and_sine_cosine_encoding_at_pi_seam(self):
        error = mod.wrap_angle(torch.tensor([-math.pi + .01, math.pi - .01]))
        self.assertAlmostEqual(error[0].item(), -math.pi + .01, places=5)
        features = mod.heading_error_features(error)
        self.assertEqual(features.shape, (2, 2))
        torch.testing.assert_close(features[0], torch.tensor([math.sin(-math.pi + .01), math.cos(-math.pi + .01)]))

    def test_two_degree_deadband_and_five_degree_scale(self):
        errors = torch.deg2rad(torch.tensor([0., 2., 4.5, 7., 30.]))
        cost = mod.heading_error_cost(errors)
        self.assertEqual(cost[0:2].tolist(), [0., 0.])
        self.assertAlmostEqual(cost[2].item(), .25, places=5)
        self.assertAlmostEqual(cost[3].item(), 1., places=5)
        self.assertEqual(cost[4].item(), 1.)

    def test_rate_costs_ignore_small_noise_and_bound_large_snap(self):
        self.assertAlmostEqual(mod.rate_tracking_cost(torch.tensor([.02]), torch.tensor([0.]))[0].item(), .0016, places=7)
        self.assertEqual(mod.yaw_snap_cost(torch.tensor([.1]))[0].item(), 0.)
        self.assertEqual(mod.yaw_snap_cost(torch.tensor([100.]))[0].item(), 1.)


class HeadingStateTests(unittest.TestCase):
    def test_descending_stair_heading_uses_current_route_after_reset(self):
        env = fake_env()
        env.cfg.high_platform = NS(terrain_type_ids=(16,))
        env.cfg.v11_perception.stair_terrain_type_ids = (2, 4)
        env.scene.terrain.terrain_types[:] = 2
        env._one_policy_route = {'heading': torch.tensor([.4])}
        term = NS(phase_mode=torch.tensor([3]))
        env.command_manager.get_term = lambda name: term
        env.scene['robot'].data.root_quat_w = quat_yaw(torch.tensor([.4]))
        first = mod.heading_state(env)
        self.assertTrue(first['active'].item())
        self.assertTrue(first['initialized'].item())
        mod.reset_heading_state(env, torch.tensor([0]))
        env._one_policy_route['heading'][:] = -.6
        env.scene['robot'].data.root_quat_w = quat_yaw(torch.tensor([-.6]))
        second = mod.heading_state(env)
        self.assertAlmostEqual(second['target_yaw'].item(), -.6, places=5)
        self.assertAlmostEqual(second['error'].item(), 0., places=5)

    def test_stair_route_target_is_actual_reset_heading_and_stays_fixed(self):
        env = fake_env()
        env.cfg.high_platform = NS(terrain_type_ids=(16,))
        env._one_policy_route = {'heading': torch.tensor([.35])}
        term = NS(phase_mode=torch.tensor([3]))
        env.command_manager.get_term = lambda name: term
        env.command[0, 2] = -.3
        state = mod.heading_state(env)
        self.assertAlmostEqual(state['target_yaw'].item(), .35, places=6)
        env.scene['robot'].data.root_quat_w = quat_yaw(torch.tensor([.2]))
        env.common_step_counter += 1; env.episode_length_buf += 1
        state = mod.heading_state(env)
        self.assertAlmostEqual(state['target_yaw'].item(), .35, places=6)
        self.assertAlmostEqual(state['error'].item(), .15, places=5)
        self.assertAlmostEqual(state['desired_rate'].item(), -.06, places=6)

    def test_speed_resampling_does_not_reanchor_deviated_yaw(self):
        env = fake_env()
        first = mod.heading_state(env)
        anchor = first["target_yaw"].clone()
        env.command[0, 0] = .8  # command resampling changes speed only
        env.scene["robot"].data.root_quat_w = quat_yaw(torch.tensor([math.radians(10.)]))
        env.common_step_counter += 1
        env.episode_length_buf += 1
        second = mod.heading_state(env)
        self.assertEqual(second["target_yaw"].item(), anchor.item())
        self.assertAlmostEqual(math.degrees(second["error"].item()), -10., places=3)
        obs = mod.heading_error_observation(env)
        self.assertEqual(obs.shape, (1, 2))
        self.assertAlmostEqual(obs[0, 0].item(), math.sin(math.radians(-10)), places=5)

    def test_heading_feedback_keeps_reset_heading_as_fixed_target(self):
        env = fake_env()
        mod.heading_state(env)  # initialize target at zero
        env.command[0, 2] = 1.0
        env.common_step_counter += 1
        env.episode_length_buf += 1
        one = mod.heading_state(env)
        self.assertAlmostEqual(one["desired_rate"].item(), .03, places=5)
        first_target = one["target_yaw"].item()
        env.scene["robot"].data.root_quat_w = quat_yaw(torch.tensor([.2]))
        env.common_step_counter += 1
        env.episode_length_buf += 1
        two = mod.heading_state(env)
        self.assertEqual(two["target_yaw"].item(), first_target)
        self.assertLess(two["desired_rate"].item(), .07)
        self.assertAlmostEqual(two["error"].item(), two["target_yaw"].item() - .2, places=5)

    def test_episode_reset_reanchors_and_nonstair_has_no_heading_feature(self):
        env = fake_env()
        mod.heading_state(env)
        env.scene["robot"].data.root_quat_w = quat_yaw(torch.tensor([.4]))
        env.episode_length_buf.zero_()
        env.common_step_counter += 1
        reset_state = mod.heading_state(env)
        self.assertAlmostEqual(reset_state["target_yaw"].item(), .4, places=5)
        env.scene.terrain.terrain_types[:] = 1
        env.common_step_counter += 1
        state = mod.heading_state(env)
        self.assertFalse(state["active"].item())
        self.assertTrue(torch.equal(mod.heading_error_observation(env), torch.zeros(1, 2)))

    def test_explicit_reset_invalidates_same_control_step_cache(self):
        env = fake_env()
        mod.heading_state(env)
        env.scene["robot"].data.root_quat_w = quat_yaw(torch.tensor([.3]))
        mod.reset_heading_state(env, torch.tensor([0]))
        refreshed = mod.heading_state(env)
        self.assertAlmostEqual(refreshed["target_yaw"].item(), .3, places=5)
        self.assertAlmostEqual(refreshed["error"].item(), 0., places=5)

    def test_platform_climb_holds_yaw_without_penalizing_climbing_pitch(self):
        env = fake_env()
        env.cfg.high_platform = NS(terrain_type_ids=(16,))
        env.scene.terrain.terrain_types[:] = 16
        env._one_policy_route = {'heading': torch.zeros(1)}
        term = NS(phase_mode=torch.tensor([4]))
        env.command_manager.get_term = lambda name: term
        self.assertFalse(mod.heading_state(env)['active'].item())
        term.phase_mode[:] = 5
        env.common_step_counter += 1
        env.scene['robot'].data.root_quat_w = torch.tensor([[math.cos(.4),0.,math.sin(.4),0.]])
        state = mod.heading_state(env)
        self.assertTrue(state['active'].item())
        self.assertAlmostEqual(mod.heading_error_penalty(env).item(), 0.)

    def test_partial_reset_does_not_advance_other_environment_twice(self):
        env = fake_env(2)
        mod.heading_state(env)
        env.command[:, 2] = .5
        env.common_step_counter += 1
        env.episode_length_buf += 1
        state = mod.heading_state(env)
        preserved = {key: value[1].clone() for key, value in state.items()}
        env.scene['robot'].data.root_quat_w[0] = quat_yaw(torch.tensor([.4]))[0]
        env.episode_length_buf[0] = 0
        mod.reset_heading_state(env, torch.tensor([0]))
        updated = mod.heading_state(env)
        for key, expected in preserved.items():
            torch.testing.assert_close(updated[key][1], expected, msg=key)
        self.assertAlmostEqual(updated['target_yaw'][0].item(), .4, places=5)
        self.assertAlmostEqual(updated['error'][0].item(), 0., places=5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
