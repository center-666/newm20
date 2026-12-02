"""Inspect recorded actor inputs and first-tread landing evidence; no training.

The bypass replay assumes a valid B1 reward lock, and uses recorded upward
terrain contact force, not Isaac net contact force. It is a conditional probe.
"""
from pathlib import Path
import importlib.util
import json
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT/'artifacts/model_comparison_20261119_192153'
OUT = SOURCE/'stair_entry_diagnosis'


def main():
    OUT.mkdir(exist_ok=True)
    path = ROOT/'source/rl_training/rl_training/v11_stair_entry.py'
    spec = importlib.util.spec_from_file_location('entry', path)
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    report = json.loads((SOURCE/'report.json').read_text(encoding='utf8'))
    results = []
    for case in report['results']:
        if not case['case'].startswith('stairs-up'):
            continue
        t = np.load(SOURCE/str(case['iteration'])/(case['case']+'.npz'))
        f = t['obs'][:, -6:]  # Saved height_scan scale is 1.
        # Observation precedes the saved post-step pose by one control period.
        prebase = np.concatenate((t['base'][:1], t['base'][:-1]))
        preyaw = np.r_[t['angles'][0, 2], t['angles'][:-1, 2]]
        face_x = prebase[:, 0]+f[:, 2]*np.cos(np.deg2rad(preyaw))
        start, depth, h = [case['station'][k] for k in ('start', 'depth', 'height')]
        ids = np.rint((face_x-start)/depth).astype(int)+1
        residual = abs(face_x-(start+(ids-1)*depth))
        ids[(f[:, 0] <= .5) | (residual > .12)] = 0
        first = int(np.flatnonzero(ids)[0])
        fltime = case['first_front_landings']['fl']['time_s']
        frtime = case['first_front_landings']['fr']['time_s']
        flidx = int(np.argmin(abs(t['time']-fltime)))
        count = torch.zeros(1, 2, dtype=torch.long)
        paid = torch.zeros(1, dtype=torch.bool)
        event_times = []
        for i in range(len(f)):
            count, paid, event = entry.first_tread_bypass(
                torch.tensor(t['wheels'][i:i+1, :2, 2]-.09),
                torch.tensor(t['force'][i:i+1, :2] > 1.),
                torch.tensor([h]), torch.tensor([i >= first]),
                torch.tensor([False]), count, paid, confirmation=3, tolerance=.04)
            if event.item():
                event_times.append(float(t['time'][i]))
        switches = []
        for i in range(len(ids)):
            if i == 0 or ids[i] != ids[i-1]:
                switches.append({'time_s':float(t['time'][i]), 'slot1_physical_id':int(ids[i])})
        begin = (t['time'] >= t['time'][first]) & (t['time'] <= fltime)
        in_b1 = (t['wheels'][:, 0, 0] >= start+.10) & (t['wheels'][:, 0, 0] <= start+depth-.10)
        in_b1 &= t['time'] <= fltime
        row = dict(iteration=case['iteration'], case=case['case'],
                   first_actor_valid_time_s=float(t['time'][first]), first_actor_physical_id=int(ids[first]),
                   actor_slot1_id_at_first_fl_landing=int(ids[flidx]),
                   pre_fl_non_b1_samples=int((ids[begin] != 1).sum()),
                   first_fl_landing_time_s=fltime, first_fr_landing_time_s=frtime,
                   first_front_landings=case['first_front_landings'],
                   front_B1_loaded_samples=int(((t['surface'][:, :2] == 1) & (t['force'][:, :2] > 5)).sum()),
                   first_fl_pass_B1_window_bottom_above_B1_m=(
                       [float(np.min(t['wheels'][in_b1, 0, 2]-.09-h)),
                        float(np.max(t['wheels'][in_b1, 0, 2]-.09-h))] if in_b1.any() else None),
                   conditional_bypass_event_times_s=event_times, actor_slot1_switches=switches)
        results.append(row)
        if case['iteration'] == 10200 and case['case'] == 'stairs-up_18cm_v0.9':
            fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
            axes[0].step(t['time'], ids, where='post', label='Actor slot1 physical ID (0=invalid)')
            for j, label in enumerate(('FL', 'FR')):
                axes[1].plot(t['time'], t['wheels'][:, j, 2]-.09, label=label+' wheel bottom')
                axes[2].step(t['time'], np.where(t['force'][:, j] > 5, t['surface'][:, j], -1), where='post', label=label+' loaded surface (-1=none)')
            for k in (1, 2, 3):
                axes[1].axhline(k*h, color='gray', alpha=.3)
            for ax in axes:
                ax.axvline(fltime, color='red', linestyle='--', label='FL first stable landing')
                ax.set_xlim(0, 3); ax.grid(alpha=.2); ax.legend(fontsize=8)
            axes[1].set_ylabel('height (m)'); axes[2].set_xlabel('time (s)')
            fig.tight_layout(); fig.savefig(OUT/'entry_timeline.png', dpi=150); plt.close(fig)
    (OUT/'diagnostics.json').write_text(json.dumps({'scope':'Recorded paired traces; conditional bypass probe is not an Isaac reward replay', 'results':results}, indent=2), encoding='utf8')
    for row in results:
        print(row['iteration'], row['case'], 'target', row['first_actor_physical_id'], row['actor_slot1_id_at_first_fl_landing'], 'nonB1', row['pre_fl_non_b1_samples'], 'B1 margin', row['first_fl_pass_B1_window_bottom_above_B1_m'], 'bypass', row['conditional_bypass_event_times_s'])


if __name__ == '__main__':
    main()
