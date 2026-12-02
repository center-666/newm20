"""Read-only policy rollout with shadow credit checks; no training or weight edits.

Compare real MuJoCo deck contacts with the historical swept-clearance gate.
The checkpoints, geometry and physics differ from the live Isaac run, so this
diagnoses a possible classification failure, not its frequency on that server.
"""
from pathlib import Path
import argparse,datetime,importlib.util,json,sys
import numpy as np
import torch
import mujoco

PROJECT=Path(__file__).resolve().parents[2]
SIM=PROJECT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume'
sys.path.insert(0,str(SIM/'scripts/tools'))
from sim2sim_bridge import contract,load_actor,digest
from sim2sim_arena import build_arena
from sim2sim_m20 import Simulation
spec=importlib.util.spec_from_file_location('credit_core',PROJECT/'source/rl_training/rl_training/v11_high_platform_core.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)

def wheel_forces(model,data,ids,deck):
    net=np.zeros((4,3));top=np.zeros(4);wall=np.zeros(4)
    for ci in range(data.ncon):
        contact=data.contact[ci];g1,g2=int(contact.geom1),int(contact.geom2)
        b1,b2=int(model.geom_bodyid[g1]),int(model.geom_bodyid[g2])
        force=np.zeros(6);mujoco.mj_contactForce(model,data,ci,force)
        world=contact.frame.reshape(3,3).T@force[:3]
        for wi,bid in enumerate(ids):
            if b1!=bid and b2!=bid:continue
            sign=1. if b2==bid else -1.
            net[wi]+=sign*world
            if deck not in (g1,g2):continue
            normal=sign*contact.frame[:3]
            if normal[2]>.8:top[wi]+=max(float(force[0]),0.)
            if abs(normal[0])>.8:wall[wi]+=max(float(force[0]),0.)
    return net,top,wall

def rollout(model,c,station,actor,seconds,speed):
    sim=Simulation(model,c,station,delay=1)
    ids=[model.body(name+'_wheel').id for name in ('fl','fr','hl','hr')]
    deck=model.geom('high_'+str(station['id']-1)).id
    height=torch.tensor([station['platform_height']]);face=station['start']-station['spawn_x']
    end=station['end']-station['spawn_x'];origin=np.array([station['spawn_x'],station['spawn_y'],0.])
    previous=torch.zeros(1,4,3);valid=torch.tensor([False]);active=torch.zeros(1,4,dtype=torch.bool)
    minimum=torch.zeros(1,4);crossed=active.clone();physical_frames=np.zeros(4);old_frames=np.zeros(4)
    seen=np.zeros(4,dtype=bool);old_seen=seen.copy();real_seen=seen.copy();wall_seen=seen.copy();denied=seen.copy()
    examples=[];records=[];fallen=False
    for _ in range(round(seconds/c['control_dt'])):
        obs=sim.observation([speed,0.,0.])
        with torch.inference_mode():action=actor(torch.from_numpy(obs)[None]).numpy()[0]
        _,_,fallen=sim.step(action)
        # Recompute contacts/poses at the same post-integration timestamp.
        mujoco.mj_forward(model,sim.data)
        force,top,wall=wheel_forces(model,sim.data,ids,deck)
        bottom=sim.data.xpos[ids].copy()-origin;bottom[:,2]-=.09
        curr=torch.tensor(bottom[None],dtype=torch.float32)
        active,minimum,crossed=core.swept_cross(previous,curr,height,face,.09,valid,active,minimum,crossed)
        support=core.support_on_top(curr,torch.tensor(force[None],dtype=torch.float32),height,face,end)[0].numpy()
        physical_frames=np.where(support,physical_frames+1,0)
        old_frames=np.where(support&crossed[0].numpy(),old_frames+1,0)
        confirmed=physical_frames*c['control_dt']>=.06
        old_confirmed=old_frames*c['control_dt']>=.06
        real=(top>15.)&confirmed
        wall_seen|=wall>15.;real_seen|=real;seen|=confirmed;old_seen|=old_confirmed
        missing=real&~crossed[0].numpy();new_missing=missing&~denied;denied|=missing
        if new_missing.any():
            examples.append(dict(time_s=float(sim.data.time),wheel_indices=np.flatnonzero(new_missing).tolist(),
                bottom=bottom.tolist(),net_forces=force.tolist(),deck_normal_force=top.tolist(),
                wall_contact_seen=wall_seen.tolist(),strict_crossed=crossed[0].tolist()))
        records.append(np.concatenate(([sim.data.time],sim.data.xpos[sim.base]-origin,
            bottom.ravel(),force.ravel(),top,wall,crossed[0].numpy(),support.astype(float))))
        previous=curr;valid[:]=True
        if fallen or sim.data.xpos[sim.base,0]>station['end']-.5:break
    return dict(height_m=station['platform_height'],command_mps=speed,simulated_s=float(sim.data.time),
        physical_confirmed_wheels=seen.tolist(),old_credited_wheels=old_seen.tolist(),
        actual_deck_contact_confirmed_wheels=real_seen.tolist(),
        actual_support_rejected_by_sweep=denied.tolist(),wall_contact_seen=wall_seen.tolist(),
        examples=examples,fallen=bool(fallen),warnings=sum(int(w.number) for w in sim.data.warning)),np.asarray(records)

def main():
    p=argparse.ArgumentParser();p.add_argument('--bundle',type=Path,default=SIM/'sim2sim_artifacts/model_v11_platform_15000')
    p.add_argument('--seconds',type=float,default=20.)
    p.add_argument('--replay',type=Path,help='Replay recorded real contact traces through the repaired credit predicate')
    args=p.parse_args();torch.set_num_threads(1);torch.manual_seed(42);np.random.seed(42)
    if args.replay:
        original=json.loads((args.replay/'report.json').read_text(encoding='utf8'));results=[]
        for case in original['results']:
            trace=np.load(args.replay/f"{round(case['height_m']*100)}cm_v{case['command_mps']}.npz")['trace']
            frames=torch.zeros(1,4);paid=torch.zeros(1,4,dtype=torch.bool);total=torch.zeros(4)
            four_frames=longest=0;real_denied=torch.zeros(4,dtype=torch.bool)
            for row in trace:
                # Geometry follows the evaluated station (1.2 m approach, 5 m exit).
                bottom=torch.tensor(row[4:16].reshape(1,4,3),dtype=torch.float32)
                forces=torch.tensor(row[16:28].reshape(1,4,3),dtype=torch.float32)
                physical=core.support_on_top(bottom,forces,torch.tensor([case['height_m']]),1.2,5.)
                frames,paid,event,confirmed=core.confirmed_support_credit(physical,frames,paid,torch.tensor([True]),.02,.06)
                total+=event[0]
                actual=torch.tensor(row[28:32]>15.)&confirmed[0]
                real_denied |= actual&~torch.tensor(row[36:40]>.5)
                all_four=bool(physical.all()) and bool((row[28:32]>15.).all())
                four_frames=four_frames+1 if all_four else 0;longest=max(longest,four_frames)
            results.append(dict(height_m=case['height_m'],command_mps=case['command_mps'],
                old_credited_wheels=case['old_credited_wheels'],new_support_events=total.tolist(),
                actual_support_rejected_by_sweep=real_denied.tolist(),
                longest_actual_four_wheel_support_s=longest*.02))
        report={'source_report':str(args.replay/'report.json'),'checkpoint_sha256':original['checkpoint_sha256'],
                'limitations':original['limitations'],'results':results}
        (args.replay/'post_fix_shadow.json').write_text(json.dumps(report,indent=2),encoding='utf8')
        print(json.dumps(report,indent=2));return
    c=contract(args.bundle/'env.yaml',args.bundle/'agent.yaml');actor,iteration=load_actor(args.bundle/'checkpoint.pt',c)
    model,xml,stations=build_arena(c)
    out=PROJECT/'artifacts'/('contact_credit_audit_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))
    out.mkdir(parents=True,exist_ok=False);results=[]
    for height in (.25,.30):
        station=next(s for s in stations if s.get('platform_height')==height)
        for speed in (.3,.6,.9):
            result,trace=rollout(model,c,station,actor,args.seconds,speed);results.append(result)
            name=f'{round(height*100)}cm_v{speed}'
            np.savez_compressed(out/(name+'.npz'),trace=trace)
            print(json.dumps({k:v for k,v in result.items() if k!='examples'}),flush=True)
    report=dict(checkpoint=str(args.bundle),iteration=iteration,checkpoint_sha256=digest(args.bundle/'checkpoint.pt'),
        results=results,limitations=['MuJoCo shadow audit, not live Isaac measurements',
        'Nominal physics; deploy-time 6D band adapted for old checkpoint',
        'Fixed-speed cases, not success-rate evaluation'],
        trace_columns='time, base_xyz, wheel_bottom_xyz(4x3), net_force_xyz(4x3), deck_normal(4), wall_normal(4), strict_crossed(4), physical_support(4)')
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
    print('REPORT',out/'report.json')

if __name__=='__main__':main()
