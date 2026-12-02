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

    def test_reset_curriculum_and_disturbance_dispatch(self):
        ids = torch.tensor([0, 1, 2, 3])
        self.ns["mixed_reset"](self.env, ids)
        apply = self.ns["only_non_platform_event"](
            lambda env, selected: self.calls.append(("push", selected.tolist())))
        apply(self.env, None)
        self.assertEqual(self.calls, [("regular", [0, 2]), ("platform", [1, 3]), ("push", [0, 2])])

    def test_terrain_columns_include_all_families(self):
        fn = load_functions("one_policy_env_cfg.py", {"column_names"})["column_names"]
        names = ("flat", "pyramid_stairs", "pyramid_stairs_inv", "boxes", "random_rough",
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
                    sub_terrains={k: NS(proportion=v, function=lambda d,c: None) for k, v in zip(names, proportions)})),
                    v10_pgtt_scanner=NS(offset=NS(pos=None)))
                self.v11_perception = NS()
                self.v10_perception = NS()
                self.commands = NS(base_velocity=NS())
                self.events = NS(randomize_reset_base=Term(), randomize_push_robot=Term(func=lambda: None),
                                 randomize_apply_external_force_torque=Term(func=lambda: None))
                self.curriculum = NS()
                self.observations = NS(policy=NS())
                self.rewards = NS(landing_event=Term(func=lambda env: None),
                                  world_forward_progress=Term(func=lambda env: None))
                self.terminations = NS(front_riser_collision=Term(func=lambda env: None))
        hp = NS(**{name: (lambda env: None) for name in (
            "platform_success_reward", "rear_braced_front_lift_reward", "front_support_event_reward",
            "rear_lift_after_front_reward", "front_support_loss_penalty", "premature_rear_lift_penalty",
            "platform_out_of_bounds")})
        heading = NS(heading_error_observation=lambda env: None,
                     heading_error_penalty=lambda env: None,
                     yaw_rate_tracking_penalty=lambda env: None,
                     yaw_snap_penalty=lambda env: None)
        mixed = NS(**{name: (lambda func: func) for name in ("only_platform", "only_non_platform", "only_non_platform_event")})
        mixed.only_stair_climb = lambda func: func
        mixed.entry_hesitation = lambda env: None
        for name in ("OnePolicyVelocityCommand", "mixed_reset", "mixed_curriculum", "failure_termination",
                     "mixed_bad_orientation", "platform_success"):
            setattr(mixed, name, lambda *args: None)
        task_cfg = lambda: NS(height_levels=(.5, .55, .6, .65, .7, .75, .8))
        terrain_cfg = lambda **kw: NS(**kw)
        source = ast.parse((PACKAGE / "one_policy_env_cfg.py").read_text(encoding="utf-8"))
        nodes = [x for x in source.body if isinstance(x, (ast.FunctionDef, ast.ClassDef))]
        namespace = {"__name__": "config_double", "configclass": lambda cls: cls,
                     "Elevation6DCfg": lambda: NS(randomization=True),
                     "randomized_actor_perception": lambda env: None,
                     "MultiTerrainV11GuardedEnvCfg": Parent, "HighPlatformTaskCfg": task_cfg,
                     "HighPlatformTerrainCfg": terrain_cfg, "CurrTerm": Term, "ObsTerm": Term,
                     "RewTerm": Term, "DoneTerm": Term, "mixed": mixed, "hp": hp,
                     "heading": heading, "math": __import__("math"), "copy": __import__("copy"),
                     "terrain_history_observation": lambda env: None,
                     "schedule": NS(register_stair_functions=lambda *args: None,
                                    ascending_stairs=lambda d,c: None, descending_stairs=lambda d,c: None,
                                    STAIR_DEPTHS=(.25, .30, .35, .40))}
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), "config", "exec"), namespace)
        cfg = namespace["M20OnePolicyEnvCfg"]()
        cfg.__post_init__()
        self.assertEqual(cfg.high_platform.terrain_type_ids, (16, 17, 18, 19))
        self.assertTrue(set(cfg.high_platform.terrain_type_ids).isdisjoint(cfg.v11_perception.stair_terrain_type_ids))
        self.assertEqual(cfg.scene.terrain.terrain_generator.num_rows, 7)
        self.assertIs(cfg.observations.policy.terrain_history.func, namespace["terrain_history_observation"])
        self.assertEqual(cfg.rewards.high_platform_success.weight, 8.0)
        self.assertEqual(cfg.rewards.rear_braced_front_lift.weight, 3.0)
        self.assertEqual(cfg.scene.terrain.terrain_generator.sub_terrains["pyramid_stairs_inv"].step_height_range, (0.08, 0.22))
        self.assertEqual(cfg.rewards.stair_heading_error.weight, -1.0)
        self.assertIs(cfg.observations.policy.height_scan.func, namespace['randomized_actor_perception'])
        self.assertIsNone(cfg.observations.policy.height_scan.noise)
        self.assertEqual(tuple(cfg.one_policy_stair_depths[6:10]), (.25, .30, .35, .40))
        self.assertIs(cfg.observations.policy.stair_heading_error.func, heading.heading_error_observation)


if __name__ == "__main__":
    unittest.main(verbosity=2)
