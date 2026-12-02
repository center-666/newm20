"""Deterministic CPU tests for staged sampling, height and checkpoint state."""
import importlib.util
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import torch

path = Path(__file__).resolve().parents[1] / "source/m20_v11/m20_v11/one_policy_curriculum.py"
spec = importlib.util.spec_from_file_location("schedule", path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.columns = {key: (i,) for i, key in enumerate(mod.GROUPS)}
        self.schedule = mod.TerrainSchedule(4096, "cpu", self.columns)

    def test_all_stair_rows_and_true_16cm_geometry(self):
        heights = []
        def generator(difficulty, cfg):
            heights.append(cfg.step_height_range)
            return cfg.step_height_range
        mod.register_stair_functions(generator, generator)
        for i, height in enumerate(mod.STAIR_HEIGHTS):
            for offset in (0.0, 0.5, 0.999):
                result = mod.ascending_stairs((i + offset) / 7, NS(step_height_range=(.08, .22)))
                self.assertEqual(result, (height, height))
        self.assertEqual(mod.STAIR_HEIGHTS[4], .16)
        self.assertEqual(mod.STAIR_HEIGHTS[-1], .22)

    def test_no_platform_until_all_gates_pass(self):
        s = self.schedule
        s.observe("flat", [True] * 23)
        self.assertEqual(s.advance(), 0)
        s.observe("flat", [True])
        self.assertEqual(s.advance(), 1)
        s.observe("flat", [True] * 24)
        s.observe("rough", [True] * 24)
        self.assertEqual(s.advance(), 2)
        s.observe("slope", [True]*24)
        s.observe("stairs08", [True]*24)
        self.assertEqual(s.advance(), 3)
        s.observe("stairs12", [True]*24)
        self.assertEqual(s.advance(), 4)
        s.observe("stairs16", [True]*20 + [False]*12)
        self.assertEqual(s.advance(), 4)
        s.observe("stairs16", [True]*32)
        self.assertEqual(s.advance(), 5)
        s.observe("platform", [True]*12 + [False]*12)
        self.assertEqual(s.advance(), 6)
        s.observe("platform", [True]*21 + [False]*11)
        self.assertEqual(s.advance(), 7)
        self.assertEqual(mod.STAGE_WEIGHTS[7][-1], .20)

    def test_sampling_prevents_premature_platform_and_keeps_old_terrains(self):
        s = self.schedule
        ids = torch.arange(4096)
        terrain = NS(terrain_types=torch.zeros(4096, dtype=torch.long),
                     terrain_levels=torch.zeros(4096, dtype=torch.long),
                     env_origins=torch.zeros(4096, 3), terrain_origins=torch.randn(7, 5, 3))
        for stage in range(8):
            s.stage = stage
            torch.manual_seed(13)
            s.assign(ids, terrain)
            for group, probability in enumerate(mod.STAGE_WEIGHTS[stage]):
                observed = (terrain.terrain_types == group).float().mean().item()
                if probability == 0:
                    self.assertEqual(observed, 0)
                else:
                    self.assertAlmostEqual(observed, probability, delta=.035)

    def test_schedule_checkpoint_and_different_environment_count(self):
        s = self.schedule
        s.stage = 3
        s.observe("stairs16", [True] * 32)
        s.levels[0, 3] = 4
        snapshot = s.snapshot()
        resumed = mod.TerrainSchedule(4096, "cpu", self.columns)
        resumed.restore(snapshot)
        self.assertEqual(resumed.stage, 3)
        self.assertEqual(resumed.levels[0, 3].item(), 4)
        self.assertTrue(resumed.ready("stairs16"))
        fewer = mod.TerrainSchedule(2, "cpu", self.columns)
        fewer.restore(snapshot)
        self.assertEqual(fewer.stage, 3)
        self.assertFalse(fewer.levels.any())

    def test_environment_gate_counts_only_actual_16cm_ascent(self):
        source = path.parent / "one_policy_mdp.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        nodes = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name in {"platform_mask", "mixed_curriculum"}]
        gait_updates = []
        ns = {"torch": torch, "GROUPS": mod.GROUPS, "TerrainSchedule": mod.TerrainSchedule,
              "STAGE_GATES": mod.STAGE_GATES,
              "update_gait_level_from_terrain_mean": lambda level: gait_updates.append(level.clone()),
              "hp": NS(platform_curriculum=lambda env, ids: None),
              "v11_teacher_gated_terrain_levels": lambda env, ids: None}
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(source), "exec"), ns)
        n = 32
        terrain = NS(terrain_types=torch.full((n,), 3, dtype=torch.long),
                     terrain_levels=torch.full((n,), 3, dtype=torch.long),
                     env_origins=torch.zeros(n, 3), terrain_origins=torch.zeros(7, 5, 3))
        env = NS(device="cpu", num_envs=n, step_dt=.02, episode_length_buf=torch.full((n,), 100),
                 scene=NS(terrain=terrain),
                 cfg=NS(one_policy_columns=self.columns, high_platform=NS(terrain_type_ids=(4,)),
                        v11_perception=NS(ascending_stair_terrain_type_ids=(3,))),
                 reward_manager=NS(_episode_sums={"track_lin_vel_xy_exp": torch.ones(n),
                                                  "track_ang_vel_z_exp": torch.ones(n)}),
                 termination_manager=NS(time_outs=torch.ones(n, dtype=torch.bool), terminated=torch.zeros(n, dtype=torch.bool)),
                 command_manager=NS(get_command=lambda key: torch.tensor([[.3, 0., 0.]]).repeat(n, 1)),
                 _v11_landing={"platform_confirmed": torch.ones(n, dtype=torch.bool),
                               "episode_front_collision": torch.zeros(n, dtype=torch.bool)},
                 _multi_terrain_guard={"episode_violation": torch.zeros(n, dtype=torch.bool),
                                       "descent_completions": torch.zeros(n, dtype=torch.long)})
        env._one_policy_schedule = mod.TerrainSchedule(n, "cpu", self.columns)
        env._one_policy_schedule.stage = 4
        ids = torch.arange(n)
        ns["mixed_curriculum"](env, ids)
        self.assertEqual(env._one_policy_schedule.stage, 4)
        self.assertEqual(len(env._one_policy_schedule.outcomes["stairs16"]), 0)
        terrain.terrain_types[:] = 3
        terrain.terrain_levels[:] = 4
        ns["mixed_curriculum"](env, ids)
        self.assertEqual(env._one_policy_schedule.stage, 5)
        self.assertEqual(len(env._one_policy_schedule.outcomes["stairs16"]), 0)
        self.assertEqual(len(gait_updates), 2)
        torch.testing.assert_close(gait_updates[-1], terrain.terrain_levels.float().mean())


if __name__ == "__main__":
    unittest.main(verbosity=2)
