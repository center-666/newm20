"""CPU tests for history, terrain dispatch and the shared task contract."""
import ast
from functools import wraps
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import torch


PACKAGE = Path(__file__).resolve().parents[1] / "source/m20_v11/m20_v11"
spec = importlib.util.spec_from_file_location("history_cpu", PACKAGE / "one_policy_history.py")
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)


def load_functions(filename, names, extra=None):
    tree = ast.parse((PACKAGE / filename).read_text(encoding="utf-8"))
    chosen = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    module = ast.fix_missing_locations(ast.Module(body=chosen, type_ignores=[]))
    namespace = {"torch": torch, "wraps": wraps, "__name__": "test_one_policy_gates"}
    namespace.update(extra or {})
    exec(compile(module, filename, "exec"), namespace)
    return namespace


class HistoryTests(unittest.TestCase):
    def test_history_spacing_same_step_and_partial_reset(self):
        h = history.TerrainHistory(2, "cpu")
        for step in range(17):
            value = torch.full((2, 6), float(step))
            result = h.update(value, step)
        self.assertEqual(result[0].reshape(3, 6)[:, 0].tolist(), [11, 6, 1])
        self.assertTrue(torch.equal(result, h.update(torch.zeros(2, 6), 16)))
        h.reset(torch.tensor([0]))
        result = h.update(torch.full((2, 6), 17.0), 17)
        self.assertEqual(result[0].reshape(3, 6)[:, 0].tolist(), [17, 17, 17])
        self.assertEqual(result[1].reshape(3, 6)[:, 0].tolist(), [12, 7, 2])

    def test_new_episode_cannot_inherit_previous_features(self):
        h = history.TerrainHistory(1, "cpu")
        h.update(torch.full((1, 6), 10.0), 0)
        h.reset(torch.tensor([0]))
        self.assertTrue(torch.equal(h.update(torch.ones(1, 6), 1), torch.ones(1, 18)))

    def test_same_step_partial_reset_does_not_advance_other_history(self):
        h = history.TerrainHistory(2, 'cpu')
        for step in range(20):
            h.update(torch.full((2,6), float(step)), step)
        before = h.values[1].clone()
        output = h.output[1].clone()
        h.reset(torch.tensor([0]))
        h.update(torch.zeros(2,6), 19)
        torch.testing.assert_close(h.values[1],before,rtol=0,atol=0)
        torch.testing.assert_close(h.output[1],output,rtol=0,atol=0)


class DispatchTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        def regular(env, ids, **kwargs):
            self.calls.append(("regular", ids.tolist()))
        hp = NS(reset_before_platform=lambda env, ids: self.calls.append(("platform", ids.tolist())),
                platform_curriculum=lambda env, ids: self.calls.append(("platform_curriculum", ids.tolist())))
        self.ns = load_functions("one_policy_mdp.py", {
            "platform_mask", "_publish_gate", "only_platform", "only_non_platform", "only_non_platform_event",
            "scale_on_rough", "platform_phase_scale", "platform_reset_material", "failure_termination",
            "mixed_reset"}, {
            "hp": hp, "v10_reset_root_state_stair_conditioned": regular,
            "reset_heading_state": lambda env, ids: None,
            "v11_teacher_gated_terrain_levels": lambda env, ids: self.calls.append(("regular_curriculum", ids.tolist()))})
        self.env = NS(device="cpu", num_envs=4,
                      cfg=NS(high_platform=NS(terrain_type_ids=(2, 3))),
                      scene=NS(terrain=NS(terrain_types=torch.tensor([0, 2, 1, 3]),
                                          terrain_levels=torch.tensor([0, 0, 0, 0]))))

    def test_reward_and_termination_are_exclusively_gated(self):
        mask = self.ns["platform_mask"](self.env)
        self.assertEqual(mask.tolist(), [False, True, False, True])
        fn = lambda env: torch.ones(4, dtype=torch.bool)
        a = self.ns["only_platform"](fn)(self.env)
        b = self.ns["only_non_platform"](fn)(self.env)
        self.assertEqual(a.dtype, torch.bool)
        self.assertEqual(a.tolist(), [False, True, False, True])
        self.assertEqual(b.tolist(), [True, False, True, False])
        values = self.ns["only_platform"](lambda env: torch.arange(4.0))(self.env)
        self.assertEqual(values.tolist(), [0, 1, 0, 3])

    def test_gate_exposes_a_resolvable_serialization_name(self):
        def original(env):
            return torch.ones(4)
        gated = self.ns["only_non_platform"](original)
        self.assertEqual(gated.__module__, "test_one_policy_gates")
        self.assertIs(self.ns[gated.__qualname__], gated)
        self.assertIs(gated.__wrapped__, original)

    def test_rough_soft_penalty_scaling_is_type_specific(self):
        self.env.cfg.one_policy_columns = {"rough": (0, 1)}
        fn = self.ns["scale_on_rough"](lambda env: torch.ones(4), 0.5)
        self.assertEqual(fn(self.env).tolist(), [0.5, 1.0, 0.5, 1.0])

    def test_reset_curriculum_and_disturbance_dispatch(self):
        ids = torch.tensor([0, 1, 2, 3])
        self.ns['platform_reset_material'] = lambda env, ids: None
        self.ns["mixed_reset"](self.env, ids)
        apply = self.ns["only_non_platform_event"](
            lambda env, selected: self.calls.append(("push", selected.tolist())))
        apply(self.env, None)
        self.assertEqual(self.calls, [("regular", [0, 2]), ("platform", [1, 3]), ("push", [0, 2])])

    def test_platform_phase_scaling_preserves_other_terrains_and_approach(self):
        term = NS(phase_mode=torch.tensor([5, 4, 3, 5]))
        self.env.command_manager = NS(get_term=lambda name: term)
        fn = self.ns['platform_phase_scale'](lambda env: torch.ones(4), .25)
        torch.testing.assert_close(fn(self.env), torch.tensor([1., 1., 1., .25]))
        self.assertIs(self.ns[fn.__qualname__], fn)

    def test_platform_material_cap_preserves_friction_and_restores_on_exit(self):
        original = torch.tensor([[[.9, .7, .6], [.8, .6, .02]]]).repeat(4, 1, 1)
        class View:
            def __init__(self):
                self.materials = original.clone(); self.selected = []
            def get_material_properties(self):
                return self.materials
            def set_material_properties(self, materials, ids):
                self.selected.append(ids.tolist())
                self.materials[ids] = materials[ids]
        view = View()
        class Scene(dict): pass
        scene = Scene(robot=NS(root_physx_view=view)); scene.terrain = self.env.scene.terrain
        self.env.scene = scene
        self.ns['platform_reset_material'](self.env, torch.arange(4))
        torch.testing.assert_close(view.materials[..., :2], original[..., :2])
        self.assertTrue((view.materials[[1, 3], :, 2] <= .05).all())
        torch.testing.assert_close(view.materials[[0, 2]], original[[0, 2]])
        scene.terrain.terrain_types[1] = 0
        self.ns['platform_reset_material'](self.env, torch.tensor([1]))
        torch.testing.assert_close(view.materials[1], original[1])
        self.assertEqual(view.selected, [[1, 3], [1]])

    def test_platform_failure_cost_is_dt_normalized_and_includes_timeouts(self):
        self.env.step_dt = .02
        self.env.termination_manager = NS(terminated=torch.tensor([True, False, False, True]),
                                          time_outs=torch.tensor([False, True, False, False]))
        self.ns['platform_success'] = lambda env: torch.tensor([False, False, False, True])
        values = self.ns['failure_termination'](self.env)
        torch.testing.assert_close(values, torch.tensor([1., 50., 0., 0.]))

    def test_terrain_columns_include_all_families(self):
        fn = load_functions("one_policy_env_cfg.py", {"column_names"})["column_names"]
        names = ("flat", "pyramid_stairs", "pyramid_stairs_inv", "boxes", "gravel",
                 "hf_pyramid_slope", "hf_pyramid_slope_inv", "high_platform")
        proportions = (0.085, 0.17, 0.17, 0.1275, 0.1275, 0.085, 0.085, 0.15)
        columns = fn(NS(num_cols=20, sub_terrains={k: NS(proportion=v) for k, v in zip(names, proportions)}))
        self.assertEqual(set(columns), set(names))
        self.assertEqual(columns.count("high_platform"), 3)

    def test_actual_configuration_builds_the_shared_task(self):
        class Term:
            def __init__(self, func=None, **kwargs):
                self.func = func
                self.__dict__.update(kwargs)
        names = ("flat", "pyramid_stairs", "pyramid_stairs_inv", "boxes", "random_rough",
                 "hf_pyramid_slope", "hf_pyramid_slope_inv")
        proportions = (.1, .2, .2, .15, .15, .1, .1)
        class Parent:
            def __post_init__(self):
                self.scene = NS(terrain=NS(terrain_generator=NS(
                    sub_terrains={k: NS(proportion=v, function=lambda d,c: None,
                                        step_width=.30, step_height_range=(.08, .22),
                                        grid_width=.45, grid_height_range=(.025, .2),
                                        platform_width=2.0)
                                  for k, v in zip(names, proportions)})),
                    v10_pgtt_scanner=NS(offset=NS(pos=None)))
                self.inherited_stair_functions = {
                    name: self.scene.terrain.terrain_generator.sub_terrains[name].function
                    for name in ("pyramid_stairs", "pyramid_stairs_inv")
                }
                self.v11_perception = NS()
                self.v10_perception = NS()
                self.commands = NS(base_velocity=NS(ranges=NS()))
                self.events = NS(randomize_reset_base=Term(), randomize_push_robot=Term(func=lambda: None),
                                 randomize_apply_external_force_torque=Term(func=lambda: None))
                self.curriculum = NS(v11_front_collision_event_rate=Term(func=lambda env: None))
                self.observations = NS(policy=NS(), critic=NS())
                self.rewards = NS(landing_event=Term(func=lambda env: None),
                                  world_forward_progress=Term(func=lambda env: None),
                                  lin_vel_z_l2=Term(func=lambda env: None),
                                  ang_vel_xy_l2=Term(func=lambda env: None),
                                  flat_orientation_l2=Term(func=lambda env: None),
                                  hipx_joint_pos_penalty=Term(func=lambda env: None),
                                  hipy_joint_pos_penalty=Term(func=lambda env: None),
                                  knee_joint_pos_penalty=Term(func=lambda env: None),
                                  action_rate_l2=Term(func=lambda env: None),
                                  action_smooth_l2=Term(func=lambda env: None))
                for term in vars(self.rewards).values():
                    term.func = lambda env: torch.ones(4)
                for name in ('track_lin_vel_xy_exp', 'contact_forces', 'stand_still', 'joint_pos_limits'):
                    setattr(self.rewards, name, Term(func=lambda env: torch.ones(4)))
                self.terminations = NS(front_riser_collision=Term(func=lambda env: None),
                                       invalid_stair_motion=Term(func=lambda env: None))
                self.multi_terrain_guard = NS(contact_buffer_size=32)
                self.sim = NS(dt=.005)
        hp = NS(**{name: (lambda env: None) for name in (
            "platform_success_reward", "rear_braced_front_lift_reward", "front_support_event_reward",
            "rear_lift_after_front_reward", "front_support_loss_penalty", "premature_rear_lift_penalty",
            "front_pair_clearance_reward", "rear_pair_clearance_reward", "incomplete_platform_settlement",
            "platform_out_of_bounds", "platform_critic_context")})
        heading = NS(heading_error_observation=lambda env: None,
                     heading_error_penalty=lambda env: None,
                     yaw_rate_tracking_penalty=lambda env: None,
                     yaw_snap_penalty=lambda env: None)
        functions = load_functions('one_policy_mdp.py', {
            '_publish_gate', 'platform_mask', 'only_platform', 'only_non_platform',
            'only_non_platform_event', 'scale_on_rough', 'only_stair_climb', 'platform_phase_scale',
            'stair_direction_mask', 'only_stair_direction'})
        mixed = NS(**{name: functions[name] for name in (
            'only_platform', 'only_non_platform', 'only_non_platform_event',
            'scale_on_rough', 'only_stair_climb', 'platform_phase_scale', 'only_stair_direction')})
        mixed.entry_hesitation = lambda env: None
        for name in ("OnePolicyVelocityCommand", "mixed_reset", "mixed_curriculum", "failure_termination",
                     "mixed_bad_orientation", "platform_success", 'stair_physical_completion_reward',
                     'stair_alternating_bonus', 'stair_top_success_reward'):
            setattr(mixed, name, lambda *args: None)
        task_cfg = lambda: NS(height_levels=(.3, .4, .5, .6, .7))
        terrain_cfg = lambda **kw: NS(**kw)
        source = ast.parse((PACKAGE / "one_policy_env_cfg.py").read_text(encoding="utf-8"))
        nodes = [x for x in source.body if isinstance(x, (ast.FunctionDef, ast.ClassDef))]
        namespace = {"__name__": "config_double", "configclass": lambda cls: cls,
                     "Elevation6DCfg": lambda: NS(randomization=True),
                     "randomized_actor_perception": lambda env: None,
                     "MultiTerrainV11GuardedEnvCfg": Parent, "HighPlatformTaskCfg": task_cfg,
                     "HighPlatformTerrainCfg": terrain_cfg, "CurrTerm": Term, "ObsTerm": Term,
                     "RewTerm": Term, "DoneTerm": Term, "ContactSensorCfg": NS, "TerrainImporter": object,
                     "mixed": mixed, "hp": hp,
                     "heading": heading, "math": __import__("math"), "copy": __import__("copy"),
                     "terrain_history_observation": lambda env: None,
                     "schedule": __import__("test_one_policy_curriculum").mod,
                     }
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "config", "exec"), namespace)
        cfg = namespace["M20OnePolicyEnvCfg"]()
        cfg.__post_init__()
        self.assertEqual(cfg.high_platform.terrain_type_ids, (16, 17, 18, 19))
        self.assertIn("gravel", cfg.one_policy_column_names)
        self.assertNotIn("random_rough", cfg.one_policy_column_names)
        self.assertEqual(cfg.one_policy_columns["rough"], tuple(
            i for i, name in enumerate(cfg.one_policy_column_names) if name in ("boxes", "gravel")))
        self.assertEqual(cfg.scene.terrain.terrain_generator.sub_terrains["boxes"].grid_height_range, (0.0, 0.05))
        self.assertEqual(cfg.scene.terrain.terrain_generator.sub_terrains["gravel"].grid_width, 0.16)
        self.assertEqual(cfg.scene.terrain.terrain_generator.sub_terrains["gravel"].grid_height_range, (0.0, 0.025))
        stairs = cfg.scene.terrain.terrain_generator.sub_terrains
        self.assertEqual(stairs["hf_pyramid_slope"].proportion, .05)
        self.assertEqual(stairs["hf_pyramid_slope_inv"].proportion, .05)
        self.assertEqual(set(name for name in stairs if name.startswith("pyramid_stairs")),
                         {key if i == 0 else f"{key}_depth{int(depth*100)}"
                          for key in ("pyramid_stairs", "pyramid_stairs_inv")
                          for i, depth in enumerate((.25,.30,.35,.40))})
        for name in ("pyramid_stairs", "pyramid_stairs_inv"):
            self.assertEqual(stairs[name].proportion, .05)
            self.assertEqual(stairs[name].step_width, .25)
            self.assertEqual(stairs[name].step_height_range, (.08, .22))
            self.assertTrue(callable(stairs[name].function))
        self.assertEqual(cfg.one_policy_columns["stairs"], tuple(range(2, 10)))
        self.assertEqual(tuple(cfg.one_policy_stair_depths[2:10]), (.25,.30,.35,.40) * 2)
        # Execute actual configured gates across stairs, rough and both platform
        # phases: inheritance must not silently reactivate posture penalties.
        env = NS(cfg=cfg, scene=NS(terrain=NS(terrain_types=torch.tensor([6, 10, 16, 17]))),
                 command_manager=NS(get_term=lambda name: NS(phase_mode=torch.tensor([3, 0, 4, 5]))))
        for name in ('flat_orientation_l2', 'lin_vel_z_l2', 'ang_vel_xy_l2',
                     'hipy_joint_pos_penalty', 'knee_joint_pos_penalty'):
            torch.testing.assert_close(getattr(cfg.rewards, name).func(env), torch.tensor([1., .5, 0., 0.]))
        for name in ('action_rate_l2', 'action_smooth_l2'):
            torch.testing.assert_close(getattr(cfg.rewards, name).func(env), torch.tensor([1., .5, 1., .25]))
        torch.testing.assert_close(cfg.rewards.track_lin_vel_xy_exp.func(env), torch.tensor([1., 1., 1., 0.]))
        torch.testing.assert_close(cfg.rewards.contact_forces.func(env), torch.tensor([1., 1., 1., .25]))
        torch.testing.assert_close(cfg.rewards.hipx_joint_pos_penalty.func(env), torch.tensor([1., .5, 1., 1.]))
        torch.testing.assert_close(cfg.rewards.joint_pos_limits.func(env), torch.ones(4))
        self.assertTrue(set(cfg.high_platform.terrain_type_ids).isdisjoint(cfg.v11_perception.stair_terrain_type_ids))
        self.assertEqual(cfg.scene.terrain.terrain_generator.num_rows, 8)
        self.assertIsNone(cfg.observations.policy.terrain_history)
        self.assertIsNone(cfg.curriculum.v11_front_collision_event_rate)
        self.assertIs(cfg.observations.critic.platform_context.func, hp.platform_critic_context)
        self.assertEqual(stairs["high_platform"].height_levels, (.3,.3,.4,.4,.5,.5,.6,.7))
        self.assertEqual(cfg.rewards.high_platform_success.weight, 12.0)
        self.assertEqual(cfg.high_platform.incomplete_shaping_retention, .5)
        self.assertEqual(cfg.rewards.rear_braced_front_lift.weight, 1.5)
        self.assertEqual(cfg.rewards.front_pair_clearance.weight, 1.5)
        self.assertEqual(cfg.rewards.rear_pair_clearance.weight, 1.5)
        self.assertIsNone(cfg.rewards.premature_rear_lift)
        self.assertEqual(cfg.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs_inv"].step_height_range, (0.08, 0.22))
        self.assertEqual(cfg.rewards.stair_heading_error.weight, -1.0)
        self.assertTrue(cfg.v11_perception.soft_alternation)
        self.assertFalse(cfg.v11_perception.soft_alternation_curriculum_gate)
        self.assertTrue(cfg.v11_perception.enable_persistent_descent_rear_phase)
        self.assertEqual(cfg.rewards.landing_event.weight, 1.0)
        self.assertEqual(cfg.rewards.stair_alternating_bonus.weight, .5)
        self.assertEqual(cfg.rewards.platform_exit_success.weight, 5.0)
        self.assertIsNone(cfg.terminations.invalid_stair_motion)
        self.assertTrue(callable(cfg.terminations.stair_cross_step.func))
        self.assertIs(cfg.observations.policy.height_scan.func, namespace['randomized_actor_perception'])
        self.assertIsNone(cfg.observations.policy.height_scan.noise)
        self.assertFalse(hasattr(cfg.observations.policy, 'stair_heading_error'))


if __name__ == "__main__":
    unittest.main(verbosity=2)
