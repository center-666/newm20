"""Read-only audit of saved stair traces and restored resume8000 reward contracts.

No training, physics rollout, policy modification or server mutation. Saved
ground-contact force proxies cannot reconstruct Isaac's exact reward state.
"""
from pathlib import Path
import ast
import importlib.util
import json
import sys
from types import SimpleNamespace as NS

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
SIM=ROOT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume'
PKG=ROOT/'source/rl_training/rl_training'
sys.path.insert(0,str(SIM/'scripts/tools'))
from sim2sim_bridge import contract
from sim2sim_arena import build_arena


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def probes():
    tests=module('original_target_tests',ROOT/'scripts/tools/test_v11_stair_target_integration.py')
    tr=module('original_transition',PKG/'v11_platform_transition.py')
    fixture=tests.TargetIntegrationTests();fixture.setUp()
    try:
        fixture.step();fixture.asset.data.body_pos_w[0,:2,0]=1.1
        fixture.asset.data.body_pos_w[0,:2,2]=.45
        for _ in range(fixture.env.cfg.v11_perception.front_support_confirmation_frames):s=fixture.step()
        resync=dict(sequence_started=bool(s['sequence_started']),completed_riser_count=int(s['completed_riser_count']),
            last_completed_upper_z=float(s['last_completed_upper_z']),reference_valid=bool(s['reference_valid']))
    finally:fixture.doCleanups()
    fixture=tests.TargetIntegrationTests();fixture.setUp()
    try:
        fixture.step();s=fixture.env._v11_landing
        s['clearance'][:]=True;s['crossing_clearance_ok'][:]=True
        fixture.asset.data.body_pos_w[0,:2,0]=1.15;fixture.asset.data.body_pos_w[0,:2,2]=.27
        bilateral=None
        for _ in range(4):
            s=fixture.step()
            if s['landing_event'].item():
                seed,later=tr.l1_credit_contract(s['first_completion_event'],s['landing_event'],
                    s['simultaneous_completion_event'],allow_simultaneous_front=False)
                bilateral=dict(landing_event=bool(s['landing_event']),first_completion=bool(s['first_completion_event']),
                    simultaneous_completion=bool(s['simultaneous_completion_event']),first_lead_credit=bool(seed),later_landing_credit=bool(later))
    finally:fixture.doCleanups()
    path=PKG/'tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py'
    tree=ast.parse(path.read_text(encoding='utf8'))
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='v11_world_forward_progress_reward')
    robot=NS(data=NS(root_lin_vel_w=torch.tensor([[.6,0.,0.]])))
    scope=dict(torch=torch,SceneEntityCfg=lambda name:NS(name=name),Articulation=object,
        _v11_path_state=lambda e,a:(torch.tensor([[1.,0.]]),None,None),
        _v11_stair_forward_mask=lambda e:torch.tensor([True]),
        v11_state=lambda e:dict(landing=dict(target_active=torch.tensor([True]),
            sequence_started=torch.tensor([False]),anchor_support_valid=torch.tensor([False]))))
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
    env=NS(scene={'robot':robot},command_manager=NS(get_command=lambda _:torch.tensor([[.6,0.,0.]])))
    progress=float(scope[node.name](env,.5))
    # A valid knee penalty by itself does not participate in the linear/progress
    # quality gate. This is a state-contract probe, not a physical trajectory.
    shadow=dict(descent=torch.tensor([True]),knee_active=torch.tensor([True]),
        thigh_valid=torch.tensor([[True,True]]),thigh_cost=torch.zeros(1,2),
        descent_body_cost=torch.zeros(1),knee_cost=torch.tensor([4.]))
    tr.transition_state=lambda _:shadow
    quality=float(tr.descent_stance_quality(NS(cfg=NS(v11_platform_transition=NS(tracking_floor=.25)))))
    return dict(resync_without_B1_credit=resync,bilateral_B1_main_event_credit=bilateral,
        progress_before_any_first_support=dict(normalized_reward=progress,weighted_reward_per_second=2*progress),
        knee_only_bad_pose_linear_progress_quality=quality)


def summarize(npz,station,cfg,tr):
    t=np.load(npz);dt=cfg['control_dt'];n=len(t['time'])
    start=station['start'];depth=station['depth'];up=station['terrain']=='stairs-up'
    traverse=(t['wheels'][:,:,0].max(1)>=start)&(t['wheels'][:,:,0].min(1)<=start+5*depth+.09)
    prebase=np.vstack(([station['spawn_x'],station['spawn_y'],station['spawn_height']+cfg['spawn_z']],t['base'][:-1]))
    preyaw=np.r_[station.get('spawn_yaw',0.),np.deg2rad(t['angles'][:-1,2])]
    feature=t['obs'][:,-6:]/float(cfg['env']['observations']['policy']['height_scan']['scale'])
    target_x=prebase[:,0]+np.cos(preyaw)*feature[:,2]
    target_id=1+np.rint((target_x-start)/depth).astype(int)
    valid=feature[:,0]>.5
    first=np.flatnonzero(valid)
    def first_time(mask):
        ids=np.flatnonzero(mask)
        return float(t['time'][ids[0]]) if len(ids) else None
    row=dict(case=npz.stem,samples=n,
        saturation_fraction=float(t['sat'][traverse].sum()/max(1,traverse.sum()*16*cfg['decimation'])))
    if up:
        any_landing=(t['loaded'][:,:2]&(t['surface'][:,:2]>0)).any(1)
        before=np.arange(n)<(np.flatnonzero(any_landing)[0] if any_landing.any() else n)
        row.update(first_actor_target_id=int(target_id[first[0]]) if len(first) else None,
            first_actor_target_time_s=float(t['time'][first[0]]-dt) if len(first) else None,
            actor_B1_samples_before_any_front_step_support=int((valid&(target_id==1)&before).sum()),
            actor_higher_target_samples_before_any_front_step_support=int((valid&(target_id>1)&before).sum()),
            first_any_front_step_support_time_s=first_time(any_landing),
            physical_B1_front_loaded_samples=int((t['loaded'][:,:2]&(t['surface'][:,:2]==1)).sum()))
        return row
    loaded=t['loaded'];rear=loaded[:,2:];knees=t['knee'][:,2:];thigh=t['thigh'][:,2:]
    tucked=thigh<30
    # Call the restored native support-line/body/pitch functions with recorded
    # wheel positions and ground-support masks. Net Isaac contact forces and
    # native phase state are unavailable, so this remains a shadow diagnostic.
    yaw=np.deg2rad(t['angles'][:,2]);delta=t['wheels'][:,:,:2]-t['base'][:,None,:2]
    wheel_x=delta[:,:,0]*np.cos(yaw)[:,None]+delta[:,:,1]*np.sin(yaw)[:,None]
    wx=torch.tensor(wheel_x);bottom=torch.tensor(t['wheels'][:,:,2]-.09);load=torch.tensor(loaded)
    plane,plane_valid=tr.loaded_support_plane(wx,bottom,load)
    body,_,body_valid=tr.descent_body_clearance_cost(torch.tensor(t['base'][:,2]),plane,
        torch.where(plane_valid,load.sum(1),0),torch.ones(n,dtype=torch.bool),.43,.12)
    w,x,y,z=t['qpos'][:,3:7].T
    gravity=torch.tensor(np.stack((2*(w*y-x*z),-2*(y*z+w*x),-(1-2*(x*x+y*y))),1))
    pitchcost,pitch,reference,pitch_valid=tr.descent_pitch_cost(gravity,wx,bottom,load,.25)
    valid_geometry=(body_valid&pitch_valid).numpy();body=body.numpy();pitchcost=pitchcost.numpy()
    thighcost=((np.maximum(30-thigh,0)/12)**2).clip(0,4)
    kneecost=((np.maximum(80-knees,0)+np.maximum(knees-140,0))/20)**2
    kneecost=kneecost.clip(0,4)
    # Costs below assume the phase gate ALWAYS active. Actual gated costs may
    # be smaller, so these do not reconstruct the live reward ledger.
    thigh_covered=(thighcost*rear).sum(1)/rear.sum(1).clip(1)
    knee_covered=(kneecost*rear).sum(1)/rear.sum(1).clip(1)
    relative=(pitch-reference).numpy()
    sel=traverse
    row.update(traverse_samples=int(sel.sum()),support_geometry_valid_fraction=float(valid_geometry[sel].mean()),
        rear_tucked_unloaded_fraction_of_tucked=float((tucked&~rear&sel[:,None]).sum()/max(1,(tucked&sel[:,None]).sum())),
        tucked_frame_no_rear_loaded_fraction=float((tucked.any(1)&~rear.any(1)&sel).sum()/max(1,(tucked.any(1)&sel).sum())),
        body_deficit_fraction_given_valid=float((body[sel&valid_geometry]>0).mean()),
        body_weighted_cost_per_traverse_second_if_always_armed=float(2*np.nan_to_num(body)[sel].mean()),
        thigh_weighted_cost_per_traverse_second_if_always_armed=float(.75*thigh_covered[sel].mean()),
        knee_weighted_cost_per_traverse_second_if_always_armed=float(.5*knee_covered[sel].mean()),
        pitch_weighted_cost_per_traverse_second_if_always_armed=float(.5*np.nan_to_num(pitchcost)[sel].mean()),
        speed_quality_mean_if_always_armed=float((.25+.75*np.exp(-thigh_covered-np.nan_to_num(body)))[sel].mean()),
        support_relative_nose_up_gt14deg_fraction_given_valid=float((relative[sel&valid_geometry]<-.25).mean()))
    return row


def main():
    torch.set_num_threads(1)
    output=ROOT/'artifacts/stair_root_cause_audit_20261120';output.mkdir(exist_ok=True)
    traces=SIM/'sim2sim_artifacts/model_comparison_10200_vs_20400_20261120_rerun'
    bundles={'10200':SIM/'sim2sim_artifacts/model_resume8000_10200_20261119_192036',
        '20400':SIM/'sim2sim_artifacts/model_resume_latest_20400_20261120'}
    result=dict(scope='Saved MuJoCo traces; approximate observation target identity and ideal-gate cost coverage, not Isaac reward replay',
        source=str(traces.resolve()),contract_probes=probes(),traces=[])
    tr=module('native_transition_shadow',PKG/'v11_platform_transition.py')
    for label,bundle in bundles.items():
        cfg=contract(bundle/'env.yaml',bundle/'agent.yaml')
        for height in (.16,.18,.20):
            _,_,stations=build_arena(cfg,height=height,depth=.30,steps=6,seed=42)
            for station in stations:
                if station['terrain'] not in ('stairs-up','stairs-down'):continue
                for speed in (.6,.9):
                    name=f"{station['terrain']}_{round(height*100)}cm_v{speed}.npz"
                    row=summarize(traces/label/name,station,cfg,tr);row['iteration']=int(label)
                    result['traces'].append(row)
    (output/'offline_evidence.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
