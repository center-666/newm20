"""Nominal fixed-checkpoint MuJoCo evaluation; no training or observation changes."""
from pathlib import Path
import sys,json,datetime,hashlib
import numpy as np
import torch
import mujoco
from PIL import Image

PROJECT=Path(__file__).resolve().parents[2]
SIM=PROJECT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume'
sys.path.insert(0,str(SIM/'scripts/tools'))
from sim2sim_bridge import contract,load_actor,digest
from sim2sim_arena import build_arena
from sim2sim_m20 import Simulation
from audit_platform_contact_credit import wheel_forces
from audit_stair_posture import contacts

def run(model,c,station,actor,speed,out):
    np.random.seed(42);torch.manual_seed(42)
    sim=Simulation(model,c,station,delay=1,noise=False)
    ids=[model.body(s+'_wheel').id for s in ('fl','fr','hl','hr')]
    platform=station['platform_height'] is not None
    deck=model.geom('high_'+str(station['id']-1)).id if platform else None
    rows=[];seen=np.zeros(4,bool);hold=longest=0;landings=[]
    candidate=np.full(4,-1);stable=np.zeros(4,int);last=np.full(4,-1)
    wall_events=np.zeros(4,int);wall_prev=np.zeros(4,bool)
    stop='TIME_LIMIT';route=False
    for tick in range(round(20/c['control_dt'])):
        obs=sim.observation([speed,0.,0.])
        with torch.inference_mode():action=actor(torch.from_numpy(obs)[None]).numpy()[0]
        _,saturation,fallen=sim.step(action);mujoco.mj_forward(model,sim.data)
        data=sim.data;base=data.xpos[sim.base].copy();wheels=data.xpos[ids].copy()
        R=data.xmat[sim.base].reshape(3,3)
        angles=np.array([np.arctan2(R[2,1],R[2,2]),np.arctan2(-R[2,0],np.hypot(R[0,0],R[1,0])),np.arctan2(R[1,0],R[0,0])])*180/np.pi
        if platform:
            net,top,wall=wheel_forces(model,data,ids,deck)
            support=(top>15)&(abs(wheels[:,2]-.09-station['platform_height'])<.055)&(wheels[:,0]>station['start']+.12)&(wheels[:,0]<station['end']-.15)
            surface=np.where(support,1,-1);force=top
            wall_now=wall>40;wall_events+=(wall_now&~wall_prev);wall_prev=wall_now
        else:
            force,contact_z,surface=contacts(model,data,ids,station)
            support=(force>5)&(surface==station['steps'])
            wall=np.zeros(4)
        seen|=support;hold=hold+1 if support.all() else 0;longest=max(longest,hold)
        for i in range(4):
            ok=force[i]>5 and surface[i]>=0
            stable[i]=stable[i]+1 if ok and surface[i]==candidate[i] else int(ok)
            candidate[i]=surface[i] if ok else -1
            if stable[i]*c['control_dt']>=.06 and candidate[i]!=last[i]:
                landings.append(dict(time=float(data.time),wheel=('fl','fr','hl','hr')[i],previous=int(last[i]),step=int(candidate[i])))
                last[i]=candidate[i]
        route=(base[0]-station['spawn_x']>4 if platform else base[0]>station['end']+.6)
        rows.append(dict(time=float(data.time),base=base,wheels=wheels,angles=angles,force=force,wall=wall,support=support,
                         surface=surface,obs=obs,action=action,qpos=data.qpos.copy(),qvel=data.qvel.copy(),saturation=saturation))
        if fallen:stop='FALL';break
        if abs(base[1]-station['spawn_y'])>1.2:stop='LEFT_LANE';break
        if route and (not platform or longest*c['control_dt']>=.4):stop='PASS';break
        if platform and base[0]>station['end']-.2:stop='DECK_END_WITHOUT_CONFIRMED_PASS';break
    trace={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
    name=f"{station['terrain']}_{round(station['height']*100) if not platform else round(station['platform_height']*100)}cm_v{speed}"
    np.savez_compressed(out/(name+'.npz'),**trace)
    result=dict(case=name,outcome=stop,seconds=float(data.time),command_mps=speed,station=station,
                final_progress_m=float(base[0]-station['spawn_x']),max_progress_m=float(trace['base'][:,0].max()-station['spawn_x']),
                max_four_support_s=longest*c['control_dt'],top_support_seen=seen.tolist(),landings=landings,
                wall_measurement_available=platform,
                wall_contact_episode_starts=wall_events.tolist(),max_wall_force_n=trace['wall'].max(0).tolist(),
                max_abs_roll_pitch_deg=abs(trace['angles'][:,:2]).max(0).tolist(),
                final_6d=trace['obs'][-1,-6:].tolist(),warning_count=sum(int(w.number) for w in data.warning),
                saturated_control_fraction=float(np.mean(trace['saturation']>0)))
    try:
        renderer=mujoco.Renderer(model,height=480,width=720)
        frames=sorted(set([int(np.argmin(abs(trace['base'][:,0]-(station['start']-.2)))),len(rows)//2,len(rows)-1]))
        try:
            for i,j in enumerate(frames):
                data.qpos[:]=trace['qpos'][j];data.qvel[:]=trace['qvel'][j];mujoco.mj_forward(model,data)
                cam=mujoco.MjvCamera();cam.lookat[:]=data.xpos[sim.base];cam.distance=2.8;cam.azimuth=100;cam.elevation=-18
                renderer.update_scene(data,camera=cam);Image.fromarray(renderer.render()).save(out/(name+f'_frame{i}.png'))
        finally:renderer.close()
    except Exception as e:result['render_error']=repr(e)
    return result

if __name__=='__main__':
    torch.set_num_threads(1)
    record=json.loads((PROJECT/'artifacts/latest_requested_sim2sim_bundle.json').read_text())
    bundle=Path(record['bundle']);c=contract(bundle/'env.yaml',bundle/'agent.yaml');actor,it=load_actor(bundle/'checkpoint.pt',c)
    out=PROJECT/'artifacts'/f'requested_sim2sim_{datetime.datetime.now():%Y%m%d_%H%M%S}';out.mkdir()
    report=dict(bundle=str(bundle),iteration=it,sha256=digest(bundle/'checkpoint.pt'),seed=42,noise=False,
                seconds_limit=20,action_delay_substeps=1,stairs_depth=.30,stairs_count=6,
                observation_guard=c['env'].get('v11_perception',{}).get('stair_entry_geometry_guard','absent/disabled'),
                proprioceptive_noise=False,stair_feature_noise='Saved YAML noise/hold remain active in existing bridge; seed fixed per case',
                scope='Fixed-seed cases, not statistical success rates; existing sim2sim high-platform observation delay retained.',results=[])
    print('OUTPUT',out,flush=True)
    for height in [.16,.18,.20]:
        model,xml,stations=build_arena(c,height=height,depth=.30,steps=6,seed=42)
        (out/f'scene_stairs_{round(height*100)}.xml').write_text(xml,encoding='utf8')
        targets=[s for s in stations if s['terrain']=='stairs-up']
        if height==.16:targets += [s for s in stations if s['terrain'] in ['platform50','platform60']]
        for station in targets:
            for speed in [.6,.9]:
                result=run(model,c,station,actor,speed,out);report['results'].append(result)
                (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
                print(json.dumps({k:result[k] for k in ['case','outcome','seconds','final_progress_m','top_support_seen','warning_count']}),flush=True)
    (PROJECT/'artifacts/latest_requested_sim2sim_report.json').write_text(json.dumps({'report':str((out/'report.json').resolve())}))
