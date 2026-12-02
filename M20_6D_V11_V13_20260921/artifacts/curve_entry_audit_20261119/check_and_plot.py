"""Read-only source arithmetic probes and plots of recorded TensorBoard samples."""
import ast
import importlib.util
import json
from pathlib import Path
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'source/rl_training/rl_training'
def functions(path,names):
    nodes=[n for n in ast.parse(path.read_text(encoding='utf8')).body
           if isinstance(n,ast.FunctionDef) and n.name in names]
    scope={'torch':torch}
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
    return scope

scope=functions(ROOT/'v11_platform_transition.py',{'adjacent_riser_mask','joint_missed_tread'})
select=functions(ROOT/'tasks/manager_based/locomotion/velocity/mdp/v11_landing.py',
                 {'v11_select_next_uncredited_riser'})['v11_select_next_uncredited_riser']
valid=torch.tensor([[False,True]])
allowed=scope['adjacent_riser_mask'](valid,torch.tensor([[0.,.18]]),torch.tensor([0.]),torch.tensor([False]))
slot=select(allowed,torch.zeros(1,2),torch.tensor([False]),.15)
assert slot.item()==1
missed,_=scope['joint_missed_tread'](torch.tensor([[.36,.36]]),torch.ones(1,2,dtype=torch.bool),torch.tensor([.36]))
assert not missed.item()  # Wrongly acquired L2 cannot diagnose its own initial skip.
progress=functions(ROOT/'v11_high_platform_core.py',{'bounded_front_progress'})['bounded_front_progress']
height=torch.tensor([.25]);best=torch.zeros(1,2,2);enabled=torch.ones(1,2,dtype=torch.bool)
centers=torch.tensor([[[.65,0.,.24],[.65,0.,.24]]])
best,first=progress(centers,height,1.,best,torch.tensor([True]),enabled)
_,retry=progress(centers,height,1.,best,torch.tensor([True]),enabled)
assert first.sum()>0 and retry.sum()==0
probe={'scope':'Pure source-function counterexamples, not observed policy trajectories',
       'initial_L1_invalid_L2_valid_selected_slot':slot.item(),
       'L2_acquired_as_first_target_skip_detected':missed.item(),
       'first_partial_lift_and_reach_credit':first.tolist(),
       'same_height_retry_credit':retry.tolist(),
       'actor_switch_example':{'distance':[.01,.31],'min_distance':.02,'promote_next':True}}
(HERE/'source_probes.json').write_text(json.dumps(probe,indent=2))
d=json.loads((HERE/'curves.json').read_text())
fig,axes=plt.subplots(3,2,figsize=(13,10),sharex=True)
tags=['Train/mean_reward','Train/mean_episode_length','Curriculum/gait_level',
      'HighPlatform/curriculum/level_index_mean','HighPlatform/distance_curriculum/move_up_fraction','Loss/value']
for ax,tag in zip(axes.flat,tags):
    samples=d['data'][tag]
    ax.plot([v[1] for v in samples],[v[2] for v in samples],linewidth=.8)
    ax.axvline(1000,color='orange',linestyle='--');ax.axvline(4000,color='red',linestyle='--')
    ax.set_title(tag,fontsize=10);ax.grid(alpha=.2);ax.set_xlabel('PPO iteration')
fig.suptitle(d['run']+'\nTensorBoard API samples; no smoothing; dashed: 1000 / 4000',fontsize=10)
fig.tight_layout();fig.savefig(HERE/'training_changes.png',dpi=160);plt.close(fig)
print(json.dumps(probe,indent=2))
