"""Offline analysis of the immutable downloaded TensorBoard snapshot."""
from pathlib import Path
import csv
import gzip
import json
import math
import statistics
import time
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent
start = time.monotonic()
ea = EventAccumulator(str(ROOT / 'events'), size_guidance={'scalars': 0})
ea.Reload()
series = {tag: ea.Scalars(tag) for tag in ea.Tags()['scalars']}
# RSL also writes */time with elapsed seconds on the x axis. Never interpret
# those ~30,000-second steps as ~30,000 PPO iterations.
last = series['Train/mean_episode_length'][-1].step
windows = {'early_0_499': (0, 499), 'middle_4500_4999': (4500, 4999),
           'previous_1000': (last-999, last-500), 'latest_500': (last-499, last)}
summary = {'last_iteration': last, 'scalar_tags': len(series), 'windows': windows, 'tags': {}}
with gzip.open(ROOT / 'scalars.csv.gz', 'wt', encoding='utf-8', newline='') as stream:
    writer = csv.writer(stream)
    writer.writerow(('tag', 'iteration', 'wall_time_unix', 'value'))
    for tag, events in series.items():
        for event in events:
            writer.writerow((tag, event.step, event.wall_time, event.value))
        values = [event.value for event in events if math.isfinite(event.value)]
        item = dict(count=len(events), first_step=events[0].step, last_step=events[-1].step,
                    x_axis='elapsed_seconds' if tag.endswith('/time') else 'ppo_iteration',
                    latest=events[-1].value, maximum=max(values), minimum=min(values),
                    nonfinite_count=sum(not math.isfinite(event.value) for event in events))
        for name, (lower, upper) in windows.items():
            selected = [event.value for event in events if not tag.endswith('/time')
                        and lower <= event.step <= upper and math.isfinite(event.value)]
            item[name] = dict(n=len(selected), mean=statistics.fmean(selected) if selected else None,
                              min=min(selected) if selected else None, max=max(selected) if selected else None,
                              nonzero=sum(value != 0 for value in selected))
        summary['tags'][tag] = item
summary['first_wall_time'] = min(events[0].wall_time for events in series.values())
summary['last_wall_time'] = max(events[-1].wall_time for events in series.values())
env = yaml.load((ROOT / 'env.yaml').read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
summary['configuration'] = dict(episode_length_s=env['episode_length_s'], decimation=env['decimation'],
                                physics_dt=env['sim']['dt'], num_envs=env['scene']['num_envs'],
                                max_control_steps=float(env['episode_length_s']) /
                                (float(env['decimation']) * float(env['sim']['dt'])))
(ROOT / 'scalar_summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False), encoding='utf-8')

def line(ax, tag, label=None, scale=1):
    if tag not in series:
        return
    events = series[tag]
    x = np.array([event.step for event in events])
    y = np.array([event.value for event in events]) * scale
    ax.plot(x, y, alpha=.10, linewidth=.45)
    width = 100
    if len(y) >= width:
        ax.plot(x[width-1:], np.convolve(y, np.ones(width)/width, mode='valid'), label=label or tag.split('/')[-1], linewidth=1.3)
    ax.grid(alpha=.25)
    ax.set_xlabel('PPO iteration')

fig, axes = plt.subplots(3, 2, figsize=(14, 11), constrained_layout=True)
line(axes[0, 0], 'Train/mean_episode_length')
axes[0, 0].axhline(1000, color='black', linestyle='--', linewidth=1, label='20 s limit (1000 steps)')
axes[0, 0].set_title('Episode length: global mixture, not stair success')
line(axes[0, 1], 'Train/mean_reward')
axes[0, 1].set_title('Global episode return')
for key in ('time_out', 'front_riser_collision', 'illegal_contact', 'bad_orientation_2'):
    line(axes[1, 0], 'Episode_Termination/' + key)
axes[1, 0].set_title('Termination fractions: logger aggregates')
for key in ('terrain_levels', 'terrain_tracking_score_mean', 'terrain_forward_progress_score_mean', 'terrain_platform_success_rate'):
    line(axes[1, 1], 'Curriculum/' + key)
axes[1, 1].set_title('Global difficulty and V11 curriculum diagnostics')
for key in ('track_lin_vel_xy_exp', 'track_ang_vel_z_exp', 'world_forward_progress', 'action_smooth_l2'):
    line(axes[2, 0], 'Episode_Reward/' + key)
axes[2, 0].set_title('Logged weighted rewards (per configured 20 s)')
for key in ('landing_event', 'clearance_progress', 'descent_step_complete', 'platform_exit_success'):
    line(axes[2, 1], 'Episode_Reward/' + key)
axes[2, 1].set_title('Stair event rewards: inspect magnitudes, not global return')
for ax in axes.flat:
    ax.legend(fontsize=7)
fig.savefig(ROOT / 'v11_training_overview.png', dpi=160)
plt.close(fig)
print(json.dumps({'last_iteration': last, 'tags': list(series), 'elapsed_seconds': time.monotonic()-start}, indent=2))
