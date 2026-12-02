"""Reproduce logged V11 contracts using the collected source, without PhysX."""
from pathlib import Path
import ast
import hashlib
import json
from types import SimpleNamespace as NS
import torch
import yaml

ROOT = Path(__file__).resolve().parent
ns = dict(torch=torch, SceneEntityCfg=lambda name: NS(name=name))
functions = ('v11_alternating_reward_event', 'v11_descent_phase_active',
             'v11_confirmed_front_riser_contact', 'v11_landing_event_reward',
             'v11_platform_exit_success_reward')
command_only_geometry = False
for source in ('v11_landing.py', 'v11_continuous.py'):
    tree = ast.parse((ROOT / 'server_source' / source).read_text(encoding='utf-8'))
    nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in functions]
    exec(compile(ast.Module(body=nodes, type_ignores=[]), source, 'exec'), ns)
    if source == 'v11_continuous.py':
        state_fn = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'v11_state')
        assignment = next(node for node in state_fn.body if isinstance(node, ast.Assign)
                          and any(isinstance(target, ast.Name) and target.id == 'geometry_active' for target in node.targets))
        command_only_geometry = isinstance(assignment.value, ast.Name) and assignment.value.id == 'command_forward'
        assert command_only_geometry

true, false = torch.tensor([True]), torch.tensor([False])
first = ns['v11_alternating_reward_event'](true, false)
second = ns['v11_alternating_reward_event'](true, true)
assert not first.item() and second.item()
without_hold = ns['v11_descent_phase_active'](true, true, false, true, false, False)
with_hold = ns['v11_descent_phase_active'](true, true, false, true, false, True)
assert not without_hold.item() and with_hold.item()
landing = dict(vertical_contact=torch.zeros(1, 2, dtype=torch.bool),
               alternation_violation_confirmed=true, alternating_reward_event=false,
               platform_exit_event=true)
ns['v11_state'] = lambda env, **kwargs: dict(landing=landing)
env = NS(cfg=NS(v11_perception=NS(soft_alternation=False, front_completion_mode='alternating_risers')))
style_terminates = ns['v11_confirmed_front_riser_contact'](env)
assert style_terminates.item()
config = yaml.load((ROOT / 'env.yaml').read_text(encoding='utf-8'), Loader=yaml.BaseLoader)
dt = float(config['sim']['dt']) * int(config['decimation'])
top_payout = ns['v11_platform_exit_success_reward'](env).item() * float(config['rewards']['platform_exit_success']['weight']) * dt
assert abs(top_payout - .1) < 1e-7

terrain = config['scene']['terrain']['terrain_generator']
names = list(terrain['sub_terrains'])
weights = [float(terrain['sub_terrains'][name]['proportion']) for name in names]
total = sum(weights)
cumulative = []
for value in weights:
    cumulative.append((cumulative[-1] if cumulative else 0) + value / total)
columns = [names[next(i for i, upper in enumerate(cumulative) if col / int(terrain['num_cols'])+.001 < upper)]
           for col in range(int(terrain['num_cols']))]
actual_up = [i for i, name in enumerate(columns) if name == 'pyramid_stairs_inv']
reset_columns = list(range(int(config['v10_perception']['full_stair_column_start']),
                           int(config['v10_perception']['full_stair_column_end'])))
assert actual_up == [6, 7, 8, 9] and reset_columns == [4, 5, 6, 7]
original = ROOT.parents[2] / 'M20_6D_V11_V13_20260921/source/rl_training/rl_training'
# ROOT.parents[2] is DeepRobotics_M20; verify the separately read SSH digest.
events = next(original.rglob('events.py'))
digest = hashlib.sha256(events.read_bytes()).hexdigest()
assert digest == '7346aca0364cabcdffb6bf4545f53e90c50dd048aa944723d6582eab3b944e99'
(ROOT / 'server_source/events.py').write_bytes(events.read_bytes())
evidence = dict(first_completion_main_reward=first.item(), post_first_main_reward=second.item(),
                missing_edge_after_front_support_active_without_hold=without_hold.item(),
                missing_edge_after_front_support_active_with_hold=with_hold.item(),
                style_violation_terminates_without_physical_contact=style_terminates.item(),
                configured_top_reward=5., actual_top_event_payout=top_payout,
                actual_ascending_columns=actual_up, aligned_reset_columns=reset_columns,
                incorrectly_reset_as_ascent=sorted(set(reset_columns)-set(actual_up)),
                missing_aligned_ascent_reset=sorted(set(actual_up)-set(reset_columns)),
                reward_geometry_gate_is_command_only=command_only_geometry,
                events_py_digest_verified_via_ssh=digest)
(ROOT / 'contract_reproductions.json').write_text(json.dumps(evidence, indent=2), encoding='utf-8')
print(json.dumps(evidence, indent=2))
