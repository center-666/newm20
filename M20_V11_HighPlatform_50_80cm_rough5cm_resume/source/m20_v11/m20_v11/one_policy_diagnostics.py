"""Episode-weighted training metrics, independent of curriculum gates.

Records contain completed episodes, including failures/timeouts. Windows never
reset on a course change. No-sample rates are omitted, not replaced by zero.
"""
from collections import deque
import math


class TrainingDiagnostics:
    def __init__(self, window=64):
        self.window = window
        self.buckets = {}

    def record(self, name, outcomes, metrics):
        n = len(outcomes)
        if any(len(values) != n for values in metrics.values()):
            raise ValueError('Metric vectors must match completed episode count')
        rows = [dict(success=float(success), **{key: float(values[i]) for key, values in metrics.items()})
                for i, success in enumerate(outcomes)]
        if any(not math.isfinite(value) for row in rows for value in row.values()):
            raise ValueError('Non-finite training metric')
        b = self.buckets.setdefault(name, dict(rows=deque(maxlen=self.window), total=0, new=0, totals={}))
        for row in rows:
            b['rows'].append(row)
            b['total'] += 1
            b['new'] += 1
            for key, value in row.items():
                if key == 'success' or key.endswith('_count'):
                    b['totals'][key] = b['totals'].get(key, 0.) + value

    def scalars(self):
        result = {}
        for name, bucket in self.buckets.items():
            prefix = f'TrainingMetrics/{name}'
            result[f'{prefix}/samples/completed_episodes_total'] = bucket['total']
            result[f'{prefix}/samples/new_episodes'] = bucket['new']
            if not bucket['new']:
                continue
            rows = list(bucket['rows'])
            result[f'{prefix}/samples/window_episodes'] = len(rows)
            result[f'{prefix}/outcome/success_rate'] = sum(r['success'] for r in rows) / len(rows)
            for key in sorted(set().union(*(r.keys() for r in rows)) - {'success'}):
                values = [r[key] for r in rows if key in r]
                if key.startswith('reward_'):
                    tag = f'reward/{key[7:]}_return_per_episode'
                elif key.startswith('termination_'):
                    tag = f'failure/{key[12:]}'
                elif key.startswith('milestone_time_'):
                    # -1 denotes an unreached milestone, never zero-time success.
                    values = [v for v in values if v >= 0]
                    result[f'{prefix}/timing/{key[15:]}_reached_episodes'] = len(values)
                    tag = f'timing/{key[15:]}_seconds_mean_when_reached'
                elif key.endswith('_count'):
                    result[f'{prefix}/events/{key}_window_sum'] = sum(values)
                    result[f'{prefix}/events/{key}_total'] = bucket['totals'][key]
                    tag = f'events/{key}_per_episode'
                elif key.endswith('_peak_n'):
                    result[f'{prefix}/contact/{key}_window_max'] = max(values)
                    tag = f'contact/{key}_episode_peak_mean'
                elif key.endswith('_mean_n'):
                    # Per-episode contact means need sample weighting, handled below.
                    continue
                else:
                    flags = {'platform_front_clearance_paid', 'platform_rear_clearance_paid',
                             'platform_front_latched', 'platform_front_support_lost_latched',
                             'platform_success', 'platform_front_lift_complete', 'platform_rear_lift_complete',
                             'platform_personal_frontier_episode', 'platform_unlock_gate_episode',
                             'stair_speed_gate_trial', 'stair_speed_gate_qualified',
                             'stair_speed_probe_episode', 'stair_physical_contact_episode',
                             'stair_face_collision_episode', 'stair_body_collision_episode'}
                    tag = f'process/{key}_rate' if key in flags else f'process/{key}_mean'
                    if key in flags:
                        result[f'{prefix}/process/{key}_window_episodes'] = sum(values)
                if values:
                    result[f'{prefix}/{tag}'] = sum(values) / len(values)
            # Stair mean force: ratio of force-sample sums, not a mean of
            # episode means; zero active samples is distinct from measured 0 N.
            for side in ('fl', 'fr'):
                key = f'stair_face_{side}_mean_n'
                valid = [r for r in rows if key in r and r.get('stair_face_valid_samples', 0) > 0]
                n = sum(r['stair_face_valid_samples'] for r in valid)
                result[f'{prefix}/contact/{side}_valid_control_samples'] = n
                if n:
                    result[f'{prefix}/contact/{side}_face_normal_force_n_sample_mean'] = sum(
                        r[key] * r['stair_face_valid_samples'] for r in valid) / n
            for previous, following in (
                ('stair_speed_gate_trial', 'stair_speed_gate_qualified'),
                ('platform_front_lift_complete', 'platform_front_clearance_paid'),
                ('platform_front_clearance_paid', 'platform_front_latched'),
                ('platform_front_latched', 'platform_rear_lift_complete'),
                ('platform_rear_lift_complete', 'platform_rear_clearance_paid'),
                ('platform_rear_clearance_paid', 'success'),
                ('stair_first_lift_count', 'stair_first_clearance_count'),
                ('stair_first_clearance_count', 'stair_first_crossing_count'),
                ('stair_first_crossing_count', 'stair_first_landing_count'),
            ):
                eligible = [r for r in rows if r.get(previous, 0) > .5 and following in r]
                if not eligible:
                    continue
                hits = sum(r[following] > .5 for r in eligible)
                tag = f'{prefix}/conversion/{previous}_to_{following}'
                result[f'{tag}_denominator_episodes'] = len(eligible)
                result[f'{tag}_numerator_episodes'] = hits
                result[f'{tag}_rate'] = hits / len(eligible)
            bucket['new'] = 0
        return result

    def snapshot(self):
        return dict(version=1, window=self.window, buckets={name: dict(
            rows=list(b['rows']), total=b['total'], new=b['new'], totals=b['totals'].copy())
            for name, b in self.buckets.items()})

    def restore(self, data):
        if data.get('version') != 1:
            raise ValueError('Unsupported diagnostics checkpoint')
        self.buckets = {name: dict(rows=deque(b['rows'][-self.window:], maxlen=self.window),
                                  total=b['total'], new=b['new'], totals=b['totals'].copy())
                        for name, b in data['buckets'].items()}


class DiagnosticsLogger:
    """Keep the native RSL logger and write exact scalars once per PPO iteration."""
    def __init__(self, logger, env):
        self.native = logger
        self.env = env

    def __getattr__(self, name):
        return getattr(self.native, name)

    def log(self, *args, **kwargs):
        result = self.native.log(*args, **kwargs)
        diagnostics = getattr(self.env, '_one_policy_diagnostics', None)
        if self.native.writer is not None and diagnostics is not None:
            iteration = kwargs.get('it', args[0] if args else None)
            if iteration is None:
                raise RuntimeError('RSL logger did not provide iteration index')
            for name, value in diagnostics.scalars().items():
                self.native.writer.add_scalar(name, value, iteration)
        return result
