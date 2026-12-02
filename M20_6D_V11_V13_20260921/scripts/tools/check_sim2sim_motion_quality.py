"""Fixed policy inspection: first tread, loaded leg posture, and exit recovery."""
from pathlib import Path
import datetime,json,sys,hashlib
import numpy as np
import torch
import mujoco
from PIL import Image,ImageDraw

PROJECT=Path(__file__).resolve().parents[2]
SIM=PROJECT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume'
sys.path.insert(0,str(SIM/'scripts/tools'))
from sim2sim_bridge import contract,load_actor,digest
from sim2sim_m20 import Simulation
from sim2sim_arena import build_arena
from audit_stair_posture import contacts
from audit_platform_contact_credit import wheel_forces
SIDES=('fl','fr','hl','hr')

def run(model,c,st,actor,vx,out):
    np.random.seed(42);torch.manual_seed(42)
    sim=Simulation(model,c,st,delay=1,noise=False);dt=c['control_dt']
    wi=[model.body(x+'_wheel').id for x in SIDES]
    hj=[model.joint(x+'_hipy_joint').id for x in SIDES]
    kj=[model.joint(x+'_knee_joint').id for x in SIDES]
    wj=[model.joint(x+'_wheel_joint').id for x in SIDES]
    hp=st['platform_height'] is not None
    deck=model.geom('high_'+str(st['id']-1)).id if hp else None
    final_height=st['platform_height'] if hp else (0. if st['terrain']=='stairs-down' else st['height']*st['steps'])
    edge=st['start'] if hp else st.get('last_riser_x',st['start']+(st['steps']-1)*st['depth'])
    name=f"{st['terrain']}_{int(round(st['height']*100)) if not hp else int(round(st['platform_height']*100))}cm_v{vx}"
    last=np.full(4,-1);cand=last.copy();count=np.zeros(4,int);landings=[];rows=[]
    exit_time=None;exit_count=0;stop='TIME_LIMIT';front_time=None
    for k in range(round(25/dt)):
        obs=sim.observation([vx,0.,0.])
        with torch.inference_mode():action=actor(torch.from_numpy(obs)[None]).numpy()[0]
        _,sat,fall=sim.step(action);mujoco.mj_forward(model,sim.data)
        d=sim.data;base=d.xpos[sim.base].copy();wheels=d.xpos[wi].copy();R=d.xmat[sim.base].reshape(3,3)
        pitch=np.arctan2(-R[2,0],np.hypot(R[0,0],R[1,0]));roll=np.arctan2(R[2,1],R[2,2])
        yaw=np.arctan2(R[1,0],R[0,0])
        hip=d.xanchor[hj];knee=d.xanchor[kj];wheel=d.xanchor[wj]
        a,b=hip-knee,wheel-knee
        knee_angle=np.rad2deg(np.arccos(np.clip((a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)).clip(1e-8),-1,1)))
        thigh=(knee-hip)@R;thigh_angle=np.rad2deg(np.arctan2(abs(thigh[:,2]),abs(thigh[:,0])))
        wall=np.zeros(4);top=np.zeros(4)
        if hp:
            net,top,wall=wheel_forces(model,d,wi,deck);force=np.maximum(net[:,2],0)
            on=(top>15)&(abs(wheels[:,2]-.09-final_height)<.055)&(wheels[:,0]>st['start']+.12)&(wheels[:,0]<st['end']-.15)
            z=np.where(on,final_height,wheels[:,2]-.09);surface=np.where(on,1,np.where((force>5)&(wheels[:,0]<st['start']),0,-1))
        else:
            force,z,surface=contacts(model,d,wi,st)
            on=(force>5)&(surface==st['steps'])&(wheels[:,0]>edge+.09)
        loaded=force>5
        for i in range(4):
            ok=loaded[i] and surface[i]>=0
            count[i]=count[i]+1 if ok and cand[i]==surface[i] else int(ok)
            cand[i]=surface[i] if ok else -1
            if count[i]*dt>=.06 and cand[i]!=last[i]:
                landings.append(dict(time_s=float(d.time),wheel=SIDES[i],previous=int(last[i]),tread=int(cand[i])))
                last[i]=cand[i]
        if front_time is None and on[:2].all():front_time=float(d.time)
        exit_ok=on.sum()>=3 and (wheels[:,0]>edge+.09).all()
        exit_count=exit_count+1 if exit_ok else 0
        if exit_time is None and exit_count*dt>=.06:exit_time=float(d.time)
        # Fit the loaded front/rear support line in the robot heading direction.
        support_pitch=np.nan;clearance=np.nan
        if loaded.sum()>=3 and loaded[:2].any() and loaded[2:].any():
            heading=np.array([np.cos(yaw),np.sin(yaw)])
            fx=np.mean((wheels[:2,:2]-base[:2])[loaded[:2]]@heading)
            rx=np.mean((wheels[2:,:2]-base[:2])[loaded[2:]]@heading)
            fz=np.mean(z[:2][loaded[:2]]);rz=np.mean(z[2:][loaded[2:]])
            if fx-rx>.1:
                support_pitch=np.arctan2(rz-fz,fx-rx)
                plane=rz+(fz-rz)*np.clip(-rx/(fx-rx),0,1);clearance=base[2]-plane
        q=d.qpos[sim.qids].copy();deviation=abs(q[:12].reshape(4,3)[:,1:]-c['default_q'][:12].reshape(4,3)[:,1:])
        joint_excess=np.mean(np.maximum(deviation-.35,0)**2)
        good=exit_ok and base[2]-final_height>=.45 and R[2,2]>.97 and joint_excess<.03
        rows.append(dict(time=float(d.time),base=base,wheels=wheels,obs=obs,action=action,force=force,wall=wall,
                         top=top,surface=surface,loaded=loaded,on=on,knee=knee_angle,thigh=thigh_angle,
                         angles=np.rad2deg([roll,pitch,yaw]),support_pitch=np.rad2deg(support_pitch),
                         support_clearance=clearance,default_error=deviation.mean(),joint_excess=joint_excess,
                         good=good,qpos=d.qpos.copy(),qvel=d.qvel.copy(),sat=sat))
        if fall:stop='FALL';break
        if abs(base[1]-st['spawn_y'])>1.2:stop='LEFT_LANE';break
        if hp and wheels[:,0].max()>st['end']-.15:stop='DECK_END';break
        if exit_time is not None and d.time-exit_time>=3:stop='THREE_SECONDS_AFTER_EXIT';break
        if not hp and base[0]>st['spawn_x']+7:stop='LANE_END';break
    t={key:np.asarray([r[key] for r in rows]) for key in rows[0]}
    np.savez_compressed(out/(name+'.npz'),**t)
    def stats(sel):
        n=int(sel.sum())
        if not n:return {'samples':0}
        loaded=t['loaded'][sel];knees=t['knee'][sel];thighs=t['thigh'][sel]
        delta=t['angles'][sel,1]-t['support_pitch'][sel];valid=np.isfinite(delta)
        clear=t['support_clearance'][sel];clear=clear[np.isfinite(clear)]
        return dict(samples=n,duration_s=n*dt,pitch_abs_max_deg=float(abs(t['angles'][sel,1]).max()),
                    support_relative_pitch_abs_median_deg=float(np.median(abs(delta[valid]))) if valid.any() else None,
                    support_clearance_p05_m=float(np.percentile(clear,5)) if len(clear) else None,
                    mean_default_hipy_knee_error_rad=float(t['default_error'][sel].mean()),
                    good_pose_fraction=float(t['good'][sel].mean()),
                    loaded_knee_outside_80_140=[float(np.mean((knees[:,i][loaded[:,i]]<80)|(knees[:,i][loaded[:,i]]>140))) if loaded[:,i].any() else None for i in range(4)],
                    loaded_thigh_below30=[float(np.mean(thighs[:,i][loaded[:,i]]<30)) if loaded[:,i].any() else None for i in range(4)])
    phases={};elapsed=t['time']-(exit_time if exit_time is not None else 1e10)
    approach=t['wheels'][:,:,0].max(1)<st['start']
    phases['traverse']=stats(~approach & (elapsed<0))
    phases['exit_first_second']=stats((elapsed>=0)&(elapsed<1))
    phases['exit_after_one_second']=stats(elapsed>=1)
    first={side:next((e for e in landings if e['wheel']==side and e['tread']>0),None) for side in SIDES[:2]}
    snapshots=[]
    for label,idx in [('max_pitch',int(abs(t['angles'][:,1]).argmax())),('max_wall',int(t['wall'].max(1).argmax())) if hp else ('entry',int(np.argmin(abs(t['base'][:,0]-st['start'])))),('final',len(rows)-1)]:snapshots.append((label,idx))
    if exit_time is not None:
        for offset in [0,.5,1,2]:
            if exit_time+offset<=t['time'][-1]:snapshots.append((f'exit_{offset:g}s',int(np.argmin(abs(t['time']-exit_time-offset)))))
    result=dict(case=name,stop=stop,elapsed_s=float(t['time'][-1]),station=st,speed=vx,exit_time_s=exit_time,
                first_front_landings=first,landings=landings,phases=phases,
                max_wall_force_n=t['wall'].max(0).tolist() if hp else None,
                wall_contact_control_seconds=(t['wall']>40).sum(0).tolist() if hp else None,
                warning_count=sum(int(w.number) for w in d.warning),snapshots=[])
    if hp:result['wall_contact_control_seconds']=[x*dt for x in result['wall_contact_control_seconds']]
    try:
        renderer=mujoco.Renderer(model,height=480,width=720)
        try:
            for label,idx in snapshots:
                d.qpos[:]=t['qpos'][idx];d.qvel[:]=t['qvel'][idx];mujoco.mj_forward(model,d)
                cam=mujoco.MjvCamera();cam.lookat[:]=d.xpos[sim.base];cam.distance=2.6;cam.azimuth=100;cam.elevation=-18
                renderer.update_scene(d,camera=cam);file=name+'_'+label+'.png';Image.fromarray(renderer.render()).save(out/file)
                result['snapshots'].append(dict(label=label,time_s=float(t['time'][idx]),file=file))
        finally:renderer.close()
    except Exception as e:result['render_error']=repr(e)
    return result

if __name__=='__main__':
    torch.set_num_threads(1)
    bundle=Path(json.loads((PROJECT/'artifacts/latest_requested_sim2sim_bundle.json').read_text())['bundle'])
    c=contract(bundle/'env.yaml',bundle/'agent.yaml');actor,it=load_actor(bundle/'checkpoint.pt',c)
    out=PROJECT/'artifacts'/f'motion_quality_{datetime.datetime.now():%Y%m%d_%H%M%S}';out.mkdir()
    report=dict(iteration=it,bundle=str(bundle),checkpoint_sha256=digest(bundle/'checkpoint.pt'),seed=42,
                conditions='Existing bridge, old saved observation contract; proprioceptive noise off but native 6D noise/hold retained; fixed seed, 0.6/0.9mps, 6 risers, .30m depth; nominal friction; no training.',results=[])
    print('OUTPUT',out,flush=True)
    for height in [.16,.18,.20]:
        model,xml,stations=build_arena(c,height=height,depth=.30,steps=6,seed=42)
        (out/f'scene_{int(height*100)}.xml').write_text(xml,encoding='utf8')
        targets=[s for s in stations if s['terrain'] in ('stairs-up','stairs-down')]
        if height==.16:targets += [s for s in stations if s['terrain'] in ('platform50','platform60')]
        for st in targets:
            for speed in [.6,.9]:
                x=run(model,c,st,actor,speed,out);report['results'].append(x)
                (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
                print(json.dumps({k:x[k] for k in ['case','stop','elapsed_s','exit_time_s','first_front_landings','warning_count']}),flush=True)
    (PROJECT/'artifacts/latest_motion_quality.json').write_text(json.dumps({'report':str((out/'report.json').resolve())}))
