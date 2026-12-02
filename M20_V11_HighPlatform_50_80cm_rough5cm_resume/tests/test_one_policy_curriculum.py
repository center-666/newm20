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
diag_spec = importlib.util.spec_from_file_location('diagnostics_cpu', path.parent / 'one_policy_diagnostics.py')
diagnostics = importlib.util.module_from_spec(diag_spec)
diag_spec.loader.exec_module(diagnostics)


class ScheduleTests(unittest.TestCase):
    def test_stage_zero_samples_both_stair_directions_immediately(self):
        n = 8192
        columns = {'flat': (0,), 'rough': (1, 2), 'slope': (3, 4),
                   'stairs': tuple(range(5, 13)), 'platform': (13, 14)}
        schedule = mod.TerrainSchedule(n, 'cpu', columns)
        terrain = NS(terrain_types=torch.zeros(n, dtype=torch.long),
                     terrain_levels=torch.zeros(n, dtype=torch.long), env_origins=torch.zeros(n, 3),
                     terrain_origins=torch.zeros(8, 15, 3))
        torch.manual_seed(42)
        schedule.assign(torch.arange(n), terrain)
        down = ((terrain.terrain_types >= 5) & (terrain.terrain_types < 9)).float().mean()
        up = ((terrain.terrain_types >= 9) & (terrain.terrain_types < 13)).float().mean()
        self.assertAlmostEqual(down.item(), .25, delta=.025)
        self.assertAlmostEqual(up.item(), .25, delta=.025)
        flat = (terrain.terrain_types == 0).float().mean()
        rough = ((terrain.terrain_types == 1) | (terrain.terrain_types == 2)).float().mean()
        self.assertAlmostEqual(flat.item(), .15, delta=.025)
        self.assertAlmostEqual(rough.item(), .15, delta=.025)
        self.assertAlmostEqual(((terrain.terrain_types >= 5) & (terrain.terrain_types < 13)).float().mean().item(),
                               .50, delta=.025)
        self.assertFalse((terrain.terrain_types >= 13).any())
        self.assertFalse(terrain.terrain_levels.any())

    def test_stair_height_depth_grid_and_single_platform_rows(self):
        self.assertEqual(mod.STAIR_HEIGHTS, (.08,.10,.12,.14,.16,.18,.20,.22))
        self.assertEqual(mod.STAIR_DEPTHS, (.25,.30,.35,.40))
        self.assertEqual(sorted(set(mod.PLATFORM_ROW_HEIGHTS)), [.3,.4,.5,.6,.7])
        def original(difficulty, cfg):
            return cfg.step_height_range, cfg.step_width
        mod.register_stair_functions(original, original)
        for i, height in enumerate(mod.STAIR_HEIGHTS):
            for depth in mod.STAIR_DEPTHS:
                for jitter in (0., .5, .999):
                    for generator in (mod.ascending_stairs, mod.descending_stairs):
                        self.assertEqual(generator((i+jitter)/8, NS(step_width=depth)),
                                         ((height,height), depth))

    def setUp(self):
        self.columns = {key: (i,) for i, key in enumerate(mod.GROUPS)}
        self.schedule = mod.TerrainSchedule(4096, "cpu", self.columns)

    def test_stair_gates_remain_separate_from_inherited_v11_geometry(self):
        # Stair mesh generation and dimensions now come directly from V11.
        # The shared-policy curriculum still tracks its 8-10, 12-14 and 16 cm
        # performance gates independently from terrain generation.
        self.assertEqual(mod.STAGE_GATES[2], (("slope", 24, .60), ("stairs08", 24, .55)))
        self.assertEqual(mod.STAGE_GATES[3], (("stairs12", 24, .60),))
        self.assertEqual(mod.STAGE_GATES[4], (("stairs16", 64, .65),))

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
        s.observe("stairs16", [True]*40 + [False]*24)
        self.assertEqual(s.advance(), 4)
        s.observe("stairs16", [True]*64)
        self.assertEqual(s.advance(), 5)
        # Aggregate successes have no authority to unlock a higher platform.
        s.observe("platform", [True]*64)
        self.assertEqual(s.advance(), 5)
        s.observe_platform(torch.zeros(64, dtype=torch.long), torch.tensor([True]*32 + [False]*32))
        self.assertEqual(s.advance(), 6)
        s.observe_platform(torch.full((64,), 2), torch.tensor([True]*39 + [False]*25))
        self.assertEqual(s.advance(), 7)
        self.assertEqual(mod.STAGE_WEIGHTS[7][-1], .20)
        self.assertEqual(s.platform_cap(), 4)  # 50cm, not 70cm

    def test_exact_height_gates_cannot_be_filled_by_easy_replay(self):
        s = self.schedule
        s.stage = 5
        s.observe_platform(torch.zeros(64, dtype=torch.long), torch.ones(64, dtype=torch.bool))
        self.assertEqual(s.advance(), 6)
        self.assertEqual(s.platform_cap(), 2)
        for _ in range(3):
            s.observe_platform(torch.zeros(64, dtype=torch.long), torch.ones(64, dtype=torch.bool))
            self.assertEqual(s.advance(), 6)
        self.assertEqual(s.outcomes['platform40'], [])
        for row, expected_stage, cap in ((2, 7, 4), (4, 7, 6), (6, 7, 7)):
            s.observe_platform(torch.full((64,), row), torch.ones(64, dtype=torch.bool))
            self.assertEqual(s.advance(), expected_stage)
            self.assertEqual(s.platform_cap(), cap)
        self.assertEqual(s.platform_frontier, 4)

    def test_platform_streaks_are_height_specific_and_skip_duplicate_rows(self):
        s = self.schedule
        s.stage = 7; s.platform_frontier = 4
        ids = torch.tensor([0, 1]); rows = torch.zeros(2, dtype=torch.long)
        success = torch.ones(2, dtype=torch.bool)
        s.update_platform_levels(ids, rows, success)
        s.update_platform_levels(ids, rows, success)
        self.assertEqual(s.levels[ids, -1].tolist(), [2, 2])  # directly 40cm
        # Easy 30cm successes and failures neither promote nor demote 40cm.
        for value in (True, False, False, False, True):
            s.update_platform_levels(ids, rows, torch.full((2,), value))
        self.assertEqual(s.levels[ids, -1].tolist(), [2, 2])
        self.assertEqual(s.platform_wins[ids].tolist(), [0, 0])
        s.update_platform_levels(ids, torch.tensor([2, 3]), success)
        s.update_platform_levels(ids, torch.tensor([3, 2]), success)
        self.assertEqual(s.levels[ids, -1].tolist(), [4, 4])  # duplicates are same height
        for _ in range(3):
            s.update_platform_levels(ids, torch.full((2,), 4), ~success)
        self.assertEqual(s.levels[ids, -1].tolist(), [2, 2])

    def test_platform_caps_streak_checkpoint_and_legacy_requalification(self):
        s = self.schedule
        s.stage = 5
        ids = torch.tensor([0]); rows = torch.tensor([0]); success = torch.tensor([True])
        for _ in range(8):
            s.update_platform_levels(ids, rows, success)
        self.assertEqual(s.levels[0, -1].item(), 0)
        s.stage = 6; s.platform_frontier = 1
        s.update_platform_levels(ids, rows, success)
        restored = mod.TerrainSchedule(4096, 'cpu', self.columns)
        restored.restore(s.snapshot())
        self.assertEqual(restored.platform_frontier, 1)
        restored.update_platform_levels(ids, rows, success)
        self.assertEqual(restored.levels[0, -1].item(), 2)
        legacy = s.snapshot(); legacy['version'] = 4; legacy['stage'] = 7
        for key in ('platform_frontier', 'platform_wins', 'platform_losses', 'platform_streak_rows'):
            legacy.pop(key)
        restored = mod.TerrainSchedule(4096, 'cpu', self.columns)
        restored.restore(legacy)
        self.assertEqual(restored.stage, 5)
        self.assertEqual(restored.platform_cap(), 0)

    def test_rough_gate_uses_fifty_percent_success(self):
        s = self.schedule
        self.assertEqual(mod.STAGE_GATES[1][1], ("rough", 24, .50))
        s.stage = 1
        s.observe("flat", [True] * 64)
        s.observe("rough", [True] * 31 + [False] * 33)
        self.assertEqual(s.advance(), 1)
        s.observe("rough", [True] * 32)
        self.assertEqual(s.advance(), 2)

    def test_per_terrain_diagnostics_track_samples_gates_and_rewards(self):
        s = self.schedule
        s.register_terrain_types(("boxes", "gravel"))
        s.record_terrain("boxes", [True, False, True], {
            "tracking_score": [.8, .2, .5], "episode_return": [10.0, -2.0, 4.0],
            "termination_illegal_contact_rate": [0.0, 1.0, 0.0],
        })
        state = s.diagnostic_state(torch.tensor([0, 1, 2, 2]), torch.tensor([0, 1, 0, 0]),
                                  ("boxes", "boxes", "gravel"))
        self.assertEqual(state["type_boxes_env_count"], 2.0)
        self.assertNotIn('type_boxes_episodes_n', state)
        self.assertNotIn('type_boxes_tracking_score', state)
        self.assertNotIn('type_boxes_episode_return', state)
        self.assertEqual(state["gate_flat_required_rate"], .65)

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

    def test_stair_counts_and_force_peaks_survive_checkpoint_and_stage_change(self):
        s = self.schedule
        s.record_terrain('pyramid_stairs_inv', [False,True], {
            'stair_first_lift_count': [1,1], 'stair_first_landing_count': [0,1],
            'stair_face_fl_peak_n': [40,12],
        })
        report = s.diagnostic_state(torch.tensor([0]),torch.tensor([0]),('pyramid_stairs_inv',))
        self.assertFalse(any('stair_first_' in key or 'peak_n' in key for key in report))
        other = mod.TerrainSchedule(4096,'cpu',self.columns)
        other.restore(s.snapshot())
        self.assertEqual(other.stair_totals['pyramid_stairs_inv']['stair_first_lift_count'],2)
        other.observe('flat',[True]*24); other.advance()
        self.assertEqual(other.stair_totals['pyramid_stairs_inv']['stair_first_landing_count'],1)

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
              "DIAGNOSTIC_REWARD_TERMS": (), "TrainingDiagnostics": diagnostics.TrainingDiagnostics,
              "STAIR_HEIGHTS": mod.STAIR_HEIGHTS, "PLATFORM_ROW_HEIGHTS": mod.PLATFORM_ROW_HEIGHTS,
              "STAGE_GATES": mod.STAGE_GATES,
              "update_gait_level_from_terrain_mean": lambda level: gait_updates.append(level.clone()),
              "hp": NS(platform_curriculum=lambda env, ids: None, platform_episode_metrics=lambda env, ids: {}),
              "v11_teacher_gated_terrain_levels": lambda env, ids: None}
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), str(source), "exec"), ns)
        n = 64
        terrain = NS(terrain_types=torch.full((n,), 3, dtype=torch.long),
                     terrain_levels=torch.full((n,), 3, dtype=torch.long),
                     env_origins=torch.zeros(n, 3), terrain_origins=torch.zeros(8, 5, 3), cfg=NS(terrain_generator=NS(num_rows=8)))
        env = NS(device="cpu", num_envs=n, step_dt=.02, max_episode_length_s=20.,
                 episode_length_buf=torch.full((n,), 100),
                 scene=NS(terrain=terrain),
                 cfg=NS(one_policy_columns=self.columns,
                        one_policy_column_names=("flat", "boxes", "hf_pyramid_slope", "pyramid_stairs_inv", "high_platform"),
                        high_platform=NS(terrain_type_ids=(4,), promote_after=2, demote_after=3),
                        v11_perception=NS(ascending_stair_terrain_type_ids=(3,))),
                 reward_manager=NS(_episode_sums={"track_lin_vel_xy_exp": torch.full((n,), 55.),
                                                  "track_ang_vel_z_exp": torch.full((n,), 33.),
                                                  "world_forward_progress": torch.full((n,), 24.)},
                                   get_term_cfg=lambda name: NS(weight={"track_lin_vel_xy_exp":5.,
                                       "track_ang_vel_z_exp":3., "world_forward_progress":2.}[name])),
                 termination_manager=NS(time_outs=torch.ones(n, dtype=torch.bool),
                                        terminated=torch.zeros(n, dtype=torch.bool),
                                        active_terms=[], get_term=lambda name: torch.zeros(n, dtype=torch.bool)),
                 command_manager=NS(get_command=lambda key: torch.tensor([[.3, 0., 0.]]).repeat(n, 1)),
                 _v11_landing={"platform_confirmed": torch.ones(n, dtype=torch.bool),
                               "episode_front_collision": torch.zeros(n, dtype=torch.bool)},
                 _multi_terrain_guard={"episode_violation": torch.zeros(n, dtype=torch.bool),
                                       "descent_completions": torch.zeros(n, dtype=torch.long)})
        env._one_policy_schedule = mod.TerrainSchedule(n, "cpu", self.columns)
        env._one_policy_schedule.stage = 4
        speed_term = NS(stair_speed_cap=torch.full((n,), .8),
                        stair_speed_probe=torch.ones(n,dtype=torch.bool),
                        stair_speed_exposure_s=torch.ones(n), stair_climb_s=torch.ones(n)*2)
        env.command_manager.get_term = lambda name: speed_term
        ids = torch.arange(n)
        ns["mixed_curriculum"](env, ids)
        self.assertEqual(env._one_policy_schedule.stage, 4)
        independent = env._one_policy_diagnostics
        self.assertEqual(independent.buckets['pyramid_stairs_inv/height_14cm']['total'], n)
        self.assertEqual(independent.buckets['pyramid_stairs_inv']['total'], n)
        self.assertEqual(len(env._one_policy_schedule.outcomes["stairs16"]), 0)
        terrain.terrain_types[:] = 3
        terrain.terrain_levels[:] = 4
        ns["mixed_curriculum"](env, ids)
        self.assertEqual(env._one_policy_schedule.stage, 5)
        self.assertEqual(independent.buckets['pyramid_stairs_inv']['total'], 2*n)
        self.assertEqual(independent.buckets['pyramid_stairs_inv/height_16cm']['total'], n)
        self.assertEqual(len(independent.buckets['pyramid_stairs_inv']['rows']), 64)
        self.assertEqual(env._one_policy_schedule.stair_speed_levels[3,4].item(), 1)
        self.assertEqual(independent.buckets['pyramid_stairs_inv']['rows'][-1]['stair_speed_gate_trial'], 1.)
        self.assertEqual(len(env._one_policy_schedule.outcomes["stairs16"]), 0)
        self.assertEqual(len(gait_updates), 2)
        torch.testing.assert_close(gait_updates[-1], terrain.terrain_levels.float().mean())
        # Exercise the real mixed adapter through each platform height gate.
        terrain.cfg.terrain_generator.sub_terrains = {'high_platform': NS(height_levels=mod.PLATFORM_ROW_HEIGHTS)}
        env._high_platform_state = {'success': torch.ones(n, dtype=torch.bool)}
        for row, stage, cap in ((0, 6, 2), (2, 7, 4), (4, 7, 6), (6, 7, 7)):
            terrain.terrain_types[:] = 4; terrain.terrain_levels[:] = row
            env._one_policy_schedule.levels[:, -1] = row
            ns['mixed_curriculum'](env, ids)
            self.assertEqual(env._one_policy_schedule.stage, stage)
            self.assertEqual(env._one_policy_schedule.platform_cap(), cap)
        self.assertIn('high_platform/height_60cm', independent.buckets)


if __name__ == "__main__":
    unittest.main(verbosity=2)
