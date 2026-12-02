"""Exact episode denominators, missing-data handling and TensorBoard round trip."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace as NS
import unittest

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter

path = Path(__file__).resolve().parents[1] / 'source/m20_v11/m20_v11/one_policy_diagnostics.py'
spec = importlib.util.spec_from_file_location('training_diagnostics_cpu', path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


class TrainingMetricsTests(unittest.TestCase):
    def test_episode_weighting_is_not_mean_of_reset_batch_means(self):
        diag = mod.TrainingDiagnostics()
        diag.record('high_platform/height_30cm', [True], {'reward_high_platform_success': [8.]})
        diag.record('high_platform/height_30cm', [False] * 9, {'reward_high_platform_success': [0.] * 9})
        diag.record('high_platform/height_70cm', [True], {'reward_high_platform_success': [8.]})
        result = diag.scalars()
        a = 'TrainingMetrics/high_platform/height_30cm'
        b = 'TrainingMetrics/high_platform/height_70cm'
        self.assertEqual(result[a + '/outcome/success_rate'], .1)
        self.assertEqual(result[b + '/outcome/success_rate'], 1.)
        self.assertEqual(result[a + '/reward/high_platform_success_return_per_episode'], .8)
        self.assertEqual(result[a + '/samples/completed_episodes_total'], 10)
        self.assertFalse(any(key.startswith('Curriculum/') for key in result))
        # No fresh episodes: retain count, omit the rate instead of inventing 0%.
        again = diag.scalars()
        self.assertNotIn(a + '/outcome/success_rate', again)
        self.assertEqual(again[a + '/samples/new_episodes'], 0)

    def test_conditionals_use_joint_outcomes_and_time_excludes_unreached(self):
        diag = mod.TrainingDiagnostics()
        diag.record('high_platform', [False, False, True, False], {
            'platform_front_lift_complete': [1, 1, 0, 0],
            'platform_front_clearance_paid': [1, 0, 1, 0],
            'milestone_time_front_crossing': [2., -1., 6., -1.],
        })
        r = diag.scalars(); p = 'TrainingMetrics/high_platform'
        tag = p + '/conversion/platform_front_lift_complete_to_platform_front_clearance_paid'
        self.assertEqual(r[tag + '_denominator_episodes'], 2)
        self.assertEqual(r[tag + '_numerator_episodes'], 1)
        self.assertEqual(r[tag + '_rate'], .5)
        self.assertEqual(r[p + '/timing/front_crossing_reached_episodes'], 2)
        self.assertEqual(r[p + '/timing/front_crossing_seconds_mean_when_reached'], 4.)

    def test_contact_force_uses_valid_control_sample_weights_and_preserves_peaks(self):
        diag = mod.TrainingDiagnostics()
        diag.record('up', [False] * 3, {
            'stair_face_fl_mean_n': [10., 100., 0.],
            'stair_face_fl_peak_n': [20., 120., 0.],
            'stair_face_valid_samples': [9., 1., 0.],
            'stair_first_landing_count': [1., 0., 0.],
        })
        r = diag.scalars(); p = 'TrainingMetrics/up'
        self.assertEqual(r[p + '/contact/fl_valid_control_samples'], 10)
        self.assertEqual(r[p + '/contact/fl_face_normal_force_n_sample_mean'], 19.)
        self.assertEqual(r[p + '/contact/stair_face_fl_peak_n_window_max'], 120.)
        self.assertEqual(r[p + '/events/stair_first_landing_count_total'], 1.)
        diag.record('no_contacts', [False], {'stair_face_fl_mean_n': [0.], 'stair_face_valid_samples': [0.]})
        self.assertNotIn('TrainingMetrics/no_contacts/contact/fl_face_normal_force_n_sample_mean', diag.scalars())

    def test_window_counters_survive_checkpoint_and_no_stage_reset(self):
        diag = mod.TrainingDiagnostics(window=2)
        diag.record('up', [True, False, True], {'stair_first_landing_count': [1., 0., 1.]})
        other = mod.TrainingDiagnostics(window=2)
        other.restore(json.loads(json.dumps(diag.snapshot())))
        r = other.scalars(); p = 'TrainingMetrics/up'
        self.assertEqual(r[p + '/samples/completed_episodes_total'], 3)
        self.assertEqual(r[p + '/samples/window_episodes'], 2)
        self.assertEqual(r[p + '/outcome/success_rate'], .5)
        self.assertEqual(r[p + '/events/stair_first_landing_count_total'], 2)
        self.assertEqual(r[p + '/events/stair_first_landing_count_window_sum'], 1)
        with self.assertRaises(ValueError):
            diag.record('bad', [True], {'x': [float('nan')]})

    def test_native_logger_kept_and_real_tensorboard_tags_read_back(self):
        with TemporaryDirectory() as directory:
            writer = SummaryWriter(directory)
            calls = []
            native = NS(writer=writer, log=lambda **kw: calls.append(kw['it']))
            diag = mod.TrainingDiagnostics()
            env = NS(_one_policy_diagnostics=diag)
            logger = mod.DiagnosticsLogger(native, env)
            diag.record('high_platform/height_30cm', [True, False], {'platform_front_latched': [1., 0.]})
            logger.log(it=17)
            logger.log(it=18)
            writer.flush(); writer.close()
            events = EventAccumulator(directory); events.Reload()
            tag = 'TrainingMetrics/high_platform/height_30cm/outcome/success_rate'
            self.assertEqual([(e.step, e.value) for e in events.Scalars(tag)], [(17, .5)])
            self.assertEqual(calls, [17, 18])
            self.assertFalse(any(t.startswith('Curriculum/') for t in events.Tags()['scalars']))


if __name__ == '__main__':
    unittest.main()
