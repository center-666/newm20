"""Run a saved policy from a spawn point across every local terrain station."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import mujoco
import numpy as np
import torch

from sim2sim_bridge import PROJECT, contract, digest, load_actor
from sim2sim_m20 import DEFAULT_BUNDLE, DEFAULT_MODEL, Simulation
from sim2sim_arena import build_arena


def evaluate(bundle: Path, model_path: Path, seconds: float, vx: float, noise: bool):
    c = contract(bundle / 'env.yaml', bundle / 'agent.yaml')
    actor, iteration = load_actor(bundle / 'checkpoint.pt', c)
    model, scene_xml, stations = build_arena(c)
    results = []
    for station in stations:
        sim = Simulation(model, c, station, delay=1, noise=noise)
        wheel_ids = [model.body(f'{side}_wheel').id for side in ('fl', 'fr', 'hl', 'hr')]
        wheel_radius = .09
        held_steps = 0
        max_held_steps = 0
        platform_geom_id = (model.geom(f"high_{station['id']-1}").id
                            if station.get('platform_height') is not None else None)
        fallen = False
        saturated_steps = 0
        max_x = float(sim.data.xpos[sim.base, 0])
        started = time.perf_counter()
        max_steps = round(seconds / c['control_dt'])
        for _ in range(max_steps):
            sample = sim.read_sample()
            x, y, _ = sim.data.xpos[sim.base]
            terrain = station['terrain']
            heading_active = (
                terrain.startswith(('stairs', 'platform'))
                and station['start'] - .65 <= x <= station['end'] + .6
                and abs(y - station['spawn_y']) < 1.4
            )
            obs = sim.obs.build(
                sample.omega_body, sample.gravity_body, sample.joint_pos, sample.joint_vel,
                sample.elevation_points_yaw, sample.yaw, sim.control_step,
                [vx, 0., 0.], heading_active,
            )
            with torch.inference_mode():
                action = actor(torch.from_numpy(obs)[None]).numpy()[0]
            _, saturated, fallen = sim.step(action)
            saturated_steps += int(saturated > 0)
            max_x = max(max_x, float(sim.data.xpos[sim.base, 0]))

            platform_height = station.get('platform_height')
            if platform_height is not None:
                wheel_pos = sim.data.xpos[wheel_ids]
                inside = np.all(
                    (wheel_pos[:, 0] >= station['start'] + wheel_radius)
                    & (wheel_pos[:, 0] <= station['end'] - wheel_radius)
                    & (np.abs(wheel_pos[:, 1] - station['spawn_y']) <= 1.0)
                )
                supported = np.all(np.abs(wheel_pos[:, 2] - (platform_height + wheel_radius)) <= .035)
                contacting = {f'{side}_wheel' for side in ('fl','fr','hl','hr')}
                platform_contacts=set()
                for contact_index in range(sim.data.ncon):
                    contact=sim.data.contact[contact_index]
                    for wheel_geom,other_geom in ((contact.geom1,contact.geom2),(contact.geom2,contact.geom1)):
                        body_id=int(model.geom_bodyid[wheel_geom])
                        body_name=model.body(body_id).name
                        if (body_name in contacting and int(other_geom)==platform_geom_id):
                            platform_contacts.add(body_name)
                all_supported=inside and supported and platform_contacts==contacting
                held_steps = held_steps + 1 if all_supported else 0
                max_held_steps = max(max_held_steps, held_steps)
                if max_held_steps >= round(.4 / c['control_dt']):
                    break
            else:
                route_done = (
                    sim.data.xpos[sim.base, 0] >= station['end'] + .6
                    and abs(sim.data.xpos[sim.base, 1] - station['spawn_y']) < 1.2
                )
                if route_done:
                    break
            if fallen:
                break

        if fallen:
            outcome = 'FALL'
        elif station.get('platform_height') is not None and max_held_steps >= round(.4 / c['control_dt']):
            outcome = 'PLATFORM_ALL_WHEELS_SUPPORTED_0.4S'
        elif station.get('platform_height') is None and max_x >= station['end'] + .6 and abs(sim.data.xpos[sim.base, 1] - station['spawn_y']) < 1.2:
            outcome = 'ROUTE_EXIT'
        else:
            outcome = 'TIME_LIMIT'
        results.append({
            'station': station['id'], 'terrain': station['terrain'], 'title': station['title'],
            'platform_height_m': station.get('platform_height'), 'outcome': outcome,
            'simulated_s': float(sim.data.time), 'wall_s': time.perf_counter() - started,
            'final_position': sim.data.xpos[sim.base].tolist(), 'max_x': max_x,
            'all_wheels_supported_max_s': max_held_steps * c['control_dt'],
            'saturated_control_steps': saturated_steps,
            'mujoco_warning_counts': [int(w.number) for w in sim.data.warning],
        })
    return {
        'policy_iteration': iteration, 'bundle': str(bundle.resolve()),
        'checkpoint_sha256': digest(bundle / 'checkpoint.pt'),
        'model_sha256': digest(model_path), 'seconds_per_station': seconds,
        'command_vx_mps': vx, 'noise': noise, 'control_dt_s': c['control_dt'],
        'stations': results,
        'passed': sum(item['outcome'] in ('ROUTE_EXIT', 'PLATFORM_ALL_WHEELS_SUPPORTED_0.4S') for item in results),
        'total': len(results), 'note': 'A completed route/top-support check is a MuJoCo rollout result, not Isaac/PhysX or sim2real certification.',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument('--model', type=Path, default=DEFAULT_MODEL)
    parser.add_argument('--seconds', type=float, default=20.)
    parser.add_argument('--vx', type=float, default=.4)
    parser.add_argument('--noise', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not 0 < args.seconds <= 120 or not np.isfinite(args.vx):
        parser.error('Use 0 < --seconds <= 120 and a finite --vx')
    torch.set_num_threads(1)
    report = evaluate(args.bundle, args.model, args.seconds, args.vx, args.noise)
    output = args.output or PROJECT / 'sim2sim_artifacts' / f'{datetime.now():%Y%m%d_%H%M%S_%f}_terrain_policy_evaluation.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf8')
    print(json.dumps({'output': str(output), **report}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
