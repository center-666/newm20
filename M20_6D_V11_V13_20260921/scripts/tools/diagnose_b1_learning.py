"""Read-only MuJoCo rollouts with native B1 state-machine shadow accounting.

Native state functions receive MuJoCo ray/contact data, not live Isaac state.
Keep the actor unchanged; neither the reward nor the shadow state drives it.
"""
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import json,sys
import numpy as np
import torch
import mujoco

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/b1_learning_diagnosis_20261121'
sys.path.insert(0,str(ROOT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume/scripts/tools'))
from sim2sim_bridge import contract,load_actor,read_config,platform_module
from sim2sim_arena import build_arena
from sim2sim_m20 import Simulation
from audit_stair_posture import contacts
from audit_platform_contact_credit import wheel_forces
import test_v11_stair_target_integration as native


def converted(x):
    if isinstance(x,dict):return {k:converted(v) for k,v in x.items()}
    if isinstance(x,list):return [converted(v) for v in x]
    try:return json.loads(x)
    except (TypeError,ValueError):return x


def run(model,c,station,actor,vx,raw):
    torch.manual_seed(42);np.random.seed(42)
    sim=Simulation(model,c,station,delay=1,noise=False)
    f=native.TargetIntegrationTests();f.setUp()
    names=['fl_wheel','fr_wheel','hl_wheel','hr_wheel','fl_hipy','fr_hipy','fl_knee','fr_knee']
    bids=[model.body(n).id for n in names]
    f.env.step_dt=c['control_dt'];f.env.cfg.v11_perception=NS(**raw['v11_perception'])
    f.env.cfg.v11_platform_transition=NS(**raw['v11_platform_transition'])
    fs_module=platform_module('v11_first_swing');tr=platform_module('v11_platform_transition')
    records=[];entries=[];previous_record=None
    try:
        with patch.dict('sys.modules',{'rl_training.v11_first_swing':fs_module}):
            for k in range(round(9/c['control_dt'])):
                prebase=sim.data.xpos[sim.base].copy()
                obs=sim.observation([vx,0.,0.])
                with torch.inference_mode():action=actor(torch.from_numpy(obs)[None]).numpy()[0]
                _,sat,fallen=sim.step(action);mujoco.mj_forward(model,sim.data)
                points,yaw=sim.scan();points=torch.tensor(points[None],dtype=torch.float32)
                cfg=f.env.cfg.v11_perception
                pool=sim.obs.extractor(points,corridor_half_width=cfg.corridor_half_width,
                    h_min=cfg.min_step_height-cfg.height_valid_tolerance,d_end=cfg.passed_distance,
                    min_separation=cfg.min_riser_separation,signed_edges=True,
                    edge_mask=sim.obs.platform_edges.stair_edge_mask(points,sim.obs.platform_edge_cfg))
                f.risers={key:value[:,:2] for key,value in pool.items() if value.ndim==2 and value.shape[1]>=2}
                f.risers['valid'] &= (f.risers['riser_height']>=cfg.min_step_height-cfg.height_valid_tolerance)&(f.risers['riser_height']<=cfg.max_step_height+cfg.height_valid_tolerance)
                net,_,_=wheel_forces(model,sim.data,bids[:4],-1)
                f.asset.data.root_pos_w[:]=torch.tensor(sim.data.xpos[sim.base],dtype=torch.float32)
                f.asset.data.root_quat_w[:]=torch.tensor(sim.data.qpos[3:7],dtype=torch.float32)
                f.asset.data.body_pos_w[:]=torch.tensor(sim.data.xpos[bids],dtype=torch.float32)
                f.env.scene.sensors['contact_forces'].data.net_forces_w[:,:4]=torch.tensor(net,dtype=torch.float32)
                s=f.step();fs=f.env._v11_first_swing
                force,z,surface=contacts(model,sim.data,bids[:4],station)
                # Reproduce only the two new rewards and unweighted route gate.
                correction=bool(fallen)*float(s['b1_descent_phi'])*.99
                placement=.25*(float(s['b1_descent_delta'])-correction)
                rec=dict(time=float(sim.data.time),base=sim.data.xpos[sim.base].copy(),
                    wheels=sim.data.xpos[bids[:4]].copy(),obs=obs,prebase=prebase,surface=surface,force=force,
                    reference=bool(s['reference_valid']),target_x=float(s['reference_riser_world_xy'][0,0]),
                    next_x=float(s['locked_next_world_xy'][0,0]),target_z=float(s['locked_upper_z']),
                    next_valid=bool(s['locked_next_valid']),support=s['support'][0].numpy().copy(),
                    clearance=s['clearance'][0].numpy().copy(),b1_event=bool(s['first_completion_event']),
                    route_gate=float(tr.b1_route_progress_credit(s['first_tread_window'],s['entry_bypass_event'])),
                    first_done=bool(s['first_tread_completed']),
                    fs_started=bool(fs['started']),fs_done=bool(fs['done']),fs_B1=bool(fs['b1_event']),fs_B2=bool(fs['b2_event']),
                    fs_height_cost=float(fs['height_cost'])*.75*c['control_dt'],fs_settlement=float(fs['landing_reward']),
                    placement_reward=placement,load_reward=.5*float(s['b1_load_delta']),
                    qpos=sim.data.qpos.copy(),qvel=sim.data.qvel.copy())
                records.append(rec)
                if (not previous_record or rec['fs_started']!=previous_record['fs_started'] or rec['fs_done']!=previous_record['fs_done'] or rec['b1_event']):
                    entries.append({key:rec[key] for key in ['time','fs_started','fs_done','fs_B1','fs_B2','b1_event','route_gate','target_x','next_x','target_z']})
                previous_record=rec
                if fallen or sim.data.xpos[bids[:4],0].min()>station['end']+.5:break
    finally:f.doCleanups()
    arrays={key:np.asarray([r[key] for r in records]) for key in records[0]}
    name=f"up_{round(station['height']*100)}cm_v{vx}"
    np.savez_compressed(OUT/(name+'.npz'),**arrays)
    x=arrays['wheels'][:,:2,0]-station['start'];bottom=arrays['wheels'][:,:2,2]-.09
    region=(x>=.10)&(x<=station['depth']-.10);gap=bottom-station['height']
    post=arrays['fs_done']&~arrays['first_done']
    occupancy=[]
    for j in range(2):
        ids=np.flatnonzero(region[:,j]);occupancy.append(dict(wheel=['FL','FR'][j],samples=len(ids),
            minimum_gap_cm=float(gap[ids,j].min()*100) if len(ids) else None,
            wheel_speed_x=float(np.median(np.diff(arrays['wheels'][:,:,0],axis=0)[np.maximum(ids-1,0),j]/c['control_dt'])) if len(ids) else None))
    return dict(case=name,events=entries,B1_loaded_samples=int(((arrays['surface'][:,:2]==1)&(arrays['force'][:,:2]>5)).sum()),
        B1_shadow_events=int(arrays['b1_event'].sum()),new_B1_events=int(arrays['fs_B1'].sum()),new_B2_events=int(arrays['fs_B2'].sum()),
        height_total=float(arrays['fs_height_cost'].sum()),landing_total=float(arrays['fs_settlement'].sum()),
        placement_total=float(arrays['placement_reward'].sum()),load_total=float(arrays['load_reward'].sum()),
        route_gate_post_failed_max=float(arrays['route_gate'][post].max()) if post.any() else None,
        occupation=occupancy)


def main():
    torch.set_num_threads(1);OUT.mkdir(exist_ok=True)
    source=json.loads((OUT/'source.json').read_text());bundle=Path(source['bundle']);c=contract(bundle/'env.yaml',bundle/'agent.yaml')
    actor,it=load_actor(bundle/'checkpoint.pt',c);raw=converted(read_config(bundle/'env.yaml'))
    result=dict(iteration=it,source=source,scope='6 nominal fixed-seed MuJoCo stair-up rollouts; native reward-state shadow, not Isaac causal ablation',cases=[])
    for height in [.16,.18,.20]:
        model,xml,stations=build_arena(c,height=height,depth=.30,steps=6,seed=42)
        (OUT/f'scene_{round(height*100)}.xml').write_text(xml,encoding='utf8')
        station=next(s for s in stations if s['terrain']=='stairs-up')
        for vx in [.6,.9]:
            row=run(model,c,station,actor,vx,raw);result['cases'].append(row)
            (OUT/'shadow_report.json').write_text(json.dumps(result,indent=2));print(json.dumps(row),flush=True)


if __name__=='__main__':main()
