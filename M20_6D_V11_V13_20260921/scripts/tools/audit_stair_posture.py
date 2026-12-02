"""Actual nominal MuJoCo rollouts, with support-conditioned posture telemetry.

No training, model edits or artificial pose correction. The geometric envelope
is diagnostic, not a claim that an individual swing frame is a failure.
"""
from pathlib import Path
import argparse, datetime, json, sys
import numpy as np
import torch
import mujoco
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

PROJECT = Path(__file__).resolve().parents[2]
SIM = PROJECT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume'
sys.path.insert(0, str(SIM/'scripts/tools'))
from sim2sim_bridge import contract, load_actor, digest, JOINT_NAMES
from sim2sim_arena import build_arena
from sim2sim_m20 import Simulation

SIDES = ('fl', 'fr', 'hl', 'hr')


def contacts(model, data, wheel_ids, station):
    force = np.zeros(4); height = np.zeros(4); surface = np.full(4, -1)
    strongest = np.zeros(4); idx = station['id']-1
    for ci in range(data.ncon):
        con = data.contact[ci]; g1, g2 = int(con.geom1), int(con.geom2)
        for wi, bid in enumerate(wheel_ids):
            if model.geom_bodyid[g1] == bid: other, sign = g2, -1.
            elif model.geom_bodyid[g2] == bid: other, sign = g1, 1.
            else: continue
            if model.geom_group[other] != 0 or sign*con.frame[2] < .8: continue
            f = np.zeros(6); mujoco.mj_contactForce(model, data, ci, f)
            fz = max(float((sign*(con.frame.reshape(3,3).T@f[:3]))[2]), 0.)
            force[wi] += fz; height[wi] += fz*con.pos[2]
            if fz > strongest[wi]:
                strongest[wi] = fz; name = model.geom(other).name
                if name == f'pad_{idx}': surface[wi] = 0
                elif name == f'exit_{idx}': surface[wi] = station['steps']
                elif name.startswith(f'stair_{idx}_'): surface[wi] = int(name.rsplit('_',1)[1])+1
    return force, np.divide(height, force, out=np.full(4,np.nan), where=force>0), surface


def run_case(model, c, station, actor, speed, seconds, out):
    sim = Simulation(model,c,station,delay=1,noise=False)
    wheel_ids = [model.body(s+'_wheel').id for s in SIDES]
    hip_ids = [model.joint(s+'_hipy_joint').id for s in SIDES]
    knee_ids = [model.joint(s+'_knee_joint').id for s in SIDES]
    wheel_jids = [model.joint(s+'_wheel_joint').id for s in SIDES]
    final_edge = station['start']+(station['steps']-1)*station['depth']
    dt = c['control_dt']; records = []; landings = []
    stable = np.zeros(4,int); candidate = np.full(4,-1); last = np.full(4,-1)
    front_frames = flat_frames = 0; front_time = flat_time = None
    stop = 'time_limit'
    for _ in range(round(seconds/dt)):
        obs = sim.observation([speed,0.,0.])
        with torch.inference_mode(): action = actor(torch.from_numpy(obs)[None]).numpy()[0]
        peak, saturated, fallen = sim.step(action)
        mujoco.mj_forward(model,sim.data)
        data = sim.data; base = data.xpos[sim.base].copy(); R = data.xmat[sim.base].reshape(3,3)
        hip = data.xanchor[hip_ids].copy(); knee = data.xanchor[knee_ids].copy(); wheel = data.xanchor[wheel_jids].copy()
        a,b = hip-knee,wheel-knee
        angle = np.rad2deg(np.arccos(np.clip(np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)),-1,1)))
        thigh = (knee-hip)@R
        thigh_angle = np.rad2deg(np.arctan2(abs(thigh[:,2]),abs(thigh[:,0])))
        pitch = np.rad2deg(np.arctan2(-R[2,0],np.hypot(R[0,0],R[1,0])))
        roll = np.rad2deg(np.arctan2(R[2,1],R[2,2])); yaw = np.arctan2(R[1,0],R[0,0])
        force, contact_z, surface = contacts(model,data,wheel_ids,station); supported = force>5.
        support_pitch = np.nan
        if supported.sum()>=3 and supported[:2].any() and supported[2:].any():
            zf = np.mean(contact_z[:2][supported[:2]]); zr = np.mean(contact_z[2:][supported[2:]])
            xf = np.mean(wheel[:2,:2][supported[:2]],axis=0); xr = np.mean(wheel[2:,:2][supported[2:]],axis=0)
            length = np.dot(xf-xr,[np.cos(yaw),np.sin(yaw)])
            if length>.1: support_pitch = np.rad2deg(np.arctan2(zr-zf,length))
        geom = np.zeros(1,np.int32); origin = base+np.array([0.,0.,10.])
        distance = mujoco.mj_ray(model,data,origin,np.array([0.,0.,-1.]),np.array([1,0,0,0,0,0],np.uint8),True,sim.base,geom)
        root_clearance = base[2]-(origin[2]-distance) if distance>=0 else np.nan
        for wi in range(4):
            valid = supported[wi] and surface[wi]>=0
            stable[wi] = stable[wi]+1 if valid and surface[wi]==candidate[wi] else int(valid)
            candidate[wi] = surface[wi] if valid else -1
            if stable[wi]*dt>=.06 and candidate[wi]!=last[wi]:
                landings.append(dict(time_s=float(data.time),wheel=SIDES[wi],previous=int(last[wi]),step=int(candidate[wi])))
                last[wi] = candidate[wi]
        on_final = supported & (surface==station['steps']) & (wheel[:,0]>final_edge+.09)
        front_frames = front_frames+1 if on_final[:2].all() else 0
        flat_frames = flat_frames+1 if (wheel[:,0]>final_edge+.09).all() and on_final.sum()>=3 else 0
        if front_time is None and front_frames*dt>=.06: front_time=float(data.time)
        if flat_time is None and flat_frames*dt>=.06: flat_time=float(data.time)
        phase = 0 if (wheel[:,0]<station['start']).all() else 1
        if front_time is not None and flat_time is None: phase=2
        if flat_time is not None: phase=3 if data.time-flat_time<1 else 4
        records.append(dict(time=float(data.time),base=base,angles=np.array([roll,pitch,np.rad2deg(yaw)]),
            support_pitch=support_pitch,root_clearance=root_clearance,knee=angle,thigh=thigh_angle,
            force=force,contact_z=contact_z,surface=surface,wheel=wheel,q=data.qpos[sim.qids].copy(),
            dq=data.qvel[sim.vids].copy(),qpos=data.qpos.copy(),qvel=data.qvel.copy(),
            torque=data.ctrl[sim.aids].copy(),observation=obs,action=action,phase=phase,
            saturation=saturated))
        if fallen: stop='fall';break
        if abs(base[1]-station['spawn_y'])>1.15: stop='left_lane';break
        if flat_time is not None and data.time-flat_time>=5: stop='five_seconds_after_flat';break
        if base[0]>station['spawn_x']+7: stop='end_of_safe_lane';break
    trace = {key:np.asarray([row[key] for row in records]) for key in records[0]}
    name = station['terrain']+f'_v{speed:g}'; np.savez_compressed(out/(name+'.npz'),**trace)
    phases = {}
    for pi, label in enumerate(('approach','stairs','front_flat_rear_pending','flat_first_second','flat_later')):
        mask=trace['phase']==pi
        if not mask.any(): phases[label]={'samples':0};continue
        f=trace['force'][mask]>5; k=trace['knee'][mask]; th=trace['thigh'][mask]
        sp=trace['support_pitch'][mask]; pitch=trace['angles'][mask,1]
        phases[label]=dict(samples=int(mask.sum()),duration_s=float(mask.sum()*dt),
            pitch_median_deg=float(np.median(pitch)),pitch_p05_p95_deg=np.percentile(pitch,[5,95]).tolist(),
            support_relative_pitch_p05_p95_deg=np.percentile((pitch-sp)[np.isfinite(sp)],[5,95]).tolist() if np.isfinite(sp).any() else None,
            root_clearance_p05_p50_m=np.percentile(trace['root_clearance'][mask],[5,50]).tolist(),
            knee_supported_median_deg=[float(np.median(k[:,i][f[:,i]])) if f[:,i].any() else None for i in range(4)],
            knee_supported_outside_80_140_fraction=[float(np.mean((k[:,i][f[:,i]]<80)|(k[:,i][f[:,i]]>140))) if f[:,i].any() else None for i in range(4)],
            thigh_supported_median_deg=[float(np.median(th[:,i][f[:,i]])) if f[:,i].any() else None for i in range(4)],
            hipy_knee_mean_abs_default_error_rad=float(np.mean(abs(trace['q'][mask,:12].reshape(-1,4,3)[:,:,1:]-np.asarray(c['default_q'])[:12].reshape(4,3)[:,1:]))))
    front_landings=[e for e in landings if e['wheel'] in ('fl','fr') and e['step']>0]
    summary=dict(case=name,command_mps=speed,simulated_s=float(data.time),stop=stop,
        progress_m=float(base[0]-station['spawn_x']),front_on_final_s=front_time,all_on_final_s=flat_time,
        first_front_landing=front_landings[0] if front_landings else None,landings=landings,phases=phases,
        warning_count=sum(int(w.number) for w in data.warning))
    fig,axes=plt.subplots(4,1,figsize=(12,13),sharex=True); t=trace['time']
    axes[0].plot(t,trace['angles'][:,1],label='body pitch (+nose down)');axes[0].plot(t,trace['support_pitch'],label='loaded support plane');axes[0].legend()
    axes[1].plot(t,trace['root_clearance'],label='root above terrain directly below');axes[1].legend()
    for i,s in enumerate(SIDES): axes[2].plot(t,trace['knee'][:,i],label=s);axes[3].plot(t,trace['thigh'][:,i],label=s)
    axes[2].axhspan(80,140,alpha=.1,color='green');axes[2].set_ylabel('Knee geometry deg');axes[2].legend()
    axes[3].axhline(20,color='gray',linestyle='--');axes[3].set_ylabel('Thigh/body sagittal deg');axes[3].set_xlabel('seconds')
    for ax in axes:
        ax.grid(alpha=.2)
        if flat_time is not None:ax.axvline(flat_time,color='black',linestyle='--')
    fig.suptitle(name+' | 18 cm / 30 cm, checkpoint 10600');fig.tight_layout();fig.savefig(out/(name+'_posture.png'));plt.close(fig)
    fig,axes=plt.subplots(4,1,figsize=(12,11),sharex=True)
    for i,s in enumerate(SIDES):
        for j,label in enumerate(('hipx','hipy','knee')):axes[i].plot(t,np.rad2deg(trace['q'][:,3*i+j]),label=label)
        axes[i].set_ylabel(s+' deg');axes[i].legend();axes[i].grid(alpha=.2)
    fig.tight_layout();fig.savefig(out/(name+'_joints.png'));plt.close(fig)
    # Re-render actual states, including final recovery if reached.
    candidates=[int(np.argmin(abs(trace['base'][:,0]-(station['start']+.9))))]
    if flat_time is not None:candidates += [int(np.argmin(abs(t-flat_time))),int(np.argmin(abs(t-flat_time-2)))]
    else:candidates += [len(t)//2,len(t)-1]
    renderer=mujoco.Renderer(model,height=600,width=900)
    try:
        for si,frame in enumerate(candidates):
            data.qpos[:]=trace['qpos'][frame];data.qvel[:]=trace['qvel'][frame];mujoco.mj_forward(model,data)
            camera=mujoco.MjvCamera();camera.lookat[:]=data.xpos[sim.base];camera.distance=2.7;camera.azimuth=100;camera.elevation=-15
            renderer.update_scene(data,camera=camera);Image.fromarray(renderer.render()).save(out/(name+f'_frame{si}.png'))
    finally:renderer.close()
    return summary


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--seconds',type=float,default=40.)
    parser.add_argument('--bundle',type=Path,default=SIM/'sim2sim_artifacts/model_v11_fresh_10600_0e476945');args=parser.parse_args()
    torch.set_num_threads(1);torch.manual_seed(42);np.random.seed(42)
    c=contract(args.bundle/'env.yaml',args.bundle/'agent.yaml');actor,iteration=load_actor(args.bundle/'checkpoint.pt',c)
    model,xml,stations=build_arena(c,height=.18,depth=.30,steps=6)
    out=PROJECT/'artifacts'/('stair_posture_audit_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'));out.mkdir(parents=True)
    report=dict(checkpoint=str(args.bundle),iteration=iteration,sha256=digest(args.bundle/'checkpoint.pt'),
        height_m=.18,depth_m=.30,steps=6,seed=42,control_dt=c['control_dt'],joint_order=JOINT_NAMES,
        limits=['Nominal MuJoCo, not live Isaac training or sim-to-real certification',
        'Four deterministic cases, not a success-rate estimate','Root clearance is not belly mesh clearance',
        'Single-wheel 2-step advance may be normal alternating gait: inspect both front landing histories'],results=[])
    (out/'scene.xml').write_text(xml,encoding='utf8')
    print('OUTPUT',out,flush=True)
    for terrain in ('stairs-up','stairs-down'):
        station=next(s for s in stations if s['terrain']==terrain)
        for speed in (.3,.6):
            result=run_case(model,c,station,actor,speed,args.seconds,out);report['results'].append(result)
            (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf8')
            print(json.dumps({k:v for k,v in result.items() if k not in ('landings','phases')}),flush=True)
    print('REPORT',out/'report.json',flush=True)


if __name__=='__main__': main()
