"""Run a saved M20 V11/OnePolicy Isaac Lab actor in local MuJoCo."""
from __future__ import annotations

import argparse
from collections import deque
import csv
from datetime import datetime
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch

from sim2sim_bridge import PROJECT, JOINT_NAMES, ObservationBridge, contract, digest, load_actor
from deployment_interface import RobotSample, motor_targets

DEFAULT_MODEL = PROJECT.parent / 'rl_training/deep_robotics_model/M20/mjcf/M20.xml'
DEFAULT_BUNDLE = PROJECT / 'sim2sim_artifacts/model_200'


def build_scene(path,c,terrain='flat',height=.08,depth=.30,steps=6,seed=42):
    if not .0 < height <= .22 or not .20 <= depth <= .50 or not 1 <= steps <= 12:
        raise ValueError('Unsupported staircase dimensions')
    path=Path(path).resolve();root=ET.parse(path).getroot()
    for node in root.findall('compiler'):
        if 'meshdir' in node.attrib:node.set('meshdir',str((path.parent/node.get('meshdir')).resolve()))
    option=root.find('option')
    if option is None:option=ET.SubElement(root,'option')
    option.attrib.update(timestep=str(c['physics_dt']),gravity='0 0 -9.81',integrator='implicitfast',iterations='80')
    world=root.find('worldbody');floor=world.find("geom[@name='floor']")
    floor.attrib.update(contype='2',conaffinity='1',group='0',friction='1 .01 .001')
    robot=world.find("body[@name='base_link']")
    for geom in robot.iter('geom'):
        visual=geom.get('class')=='visual' or geom.get('type')=='mesh'
        geom.attrib.update(contype='0' if visual else '1',conaffinity='0' if visual else '2',group='2' if visual else '1')
    for joint in robot.iter('joint'):
        joint.set('damping','0');joint.set('frictionloss','0')
        name=joint.get('name')
        if name in JOINT_NAMES:joint.set('armature',str(c['armature'][JOINT_NAMES.index(name)]))
    for motor in root.find('actuator'):
        i=JOINT_NAMES.index(motor.get('joint'));limit=c['effort'][i]
        motor.attrib.update(gear='1',ctrllimited='true',ctrlrange=f'{-limit} {limit}')
    def box(name,x,y,top,sx,sy,rgba='.45 .48 .52 1',bottom=-.10):
        if top <= bottom:return
        ET.SubElement(world,'geom',name=name,type='box',pos=f'{x} {y} {(top+bottom)/2}',
                      size=f'{sx} {sy} {(top-bottom)/2}',contype='2',conaffinity='1',
                      group='0',friction='1 .01 .001',rgba=rgba)
    start=1.2;end=start+steps*depth;spawn=0.
    if terrain=='stairs-up':
        for i in range(steps):box(f'step_{i}',start+(i+.5)*depth,0,(i+1)*height,depth/2,1.5)
        box('top_platform',end+2.,0,steps*height,2.,1.5)
    elif terrain=='stairs-down':
        spawn=steps*height;box('start_platform',(start-4)/2,0,spawn,(start+4)/2,1.5)
        for i in range(steps-1):box(f'step_{i}',start+(i+.5)*depth,0,(steps-i-1)*height,depth/2,1.5)
    elif terrain=='rough':
        # Fixed block terrain with a flat starting pad, not loose rubble dynamics.
        floor.set('pos','0 0 -.05')
        box('start_pad',-.65,0,0.,1.65,2.)
        rng=np.random.default_rng(seed)
        for i in range(25):
            for j in range(14):box(f'rough_{i}_{j}',1.1+.20*i,-1.3+.20*j,float(rng.uniform(-.05,.05)),.10,.10)
    elif terrain!='flat':raise ValueError(terrain)
    xml=ET.tostring(root,encoding='unicode')
    model=mujoco.MjModel.from_xml_string(xml)
    return model,xml,dict(start=start,end=end,spawn_height=spawn,terrain=terrain,height=height,depth=depth,steps=steps)


class Simulation:
    def __init__(self,model,c,course,delay=1,noise=False):
        self.model,self.c,self.course=model,c,course
        self.data=mujoco.MjData(model);self.delay=delay
        self.jids=np.array([model.joint(n).id for n in JOINT_NAMES])
        self.qids=model.jnt_qposadr[self.jids];self.vids=model.jnt_dofadr[self.jids]
        self.aids=np.array([model.actuator(n).id for n in JOINT_NAMES])
        self.base=model.body('base_link').id
        if model.nu!=16 or model.nq!=23:raise ValueError('Expected a free-base, 16-joint M20')
        self.obs=ObservationBridge(c,noise=noise)
        self.reset()

    def reset(self):
        mujoco.mj_resetData(self.model,self.data)
        yaw=self.course.get('spawn_yaw',0.)
        self.data.qpos[:3]=[self.course.get('spawn_x',0.),self.course.get('spawn_y',0.),self.course['spawn_height']+self.c['spawn_z']]
        self.data.qpos[3:7]=[np.cos(yaw/2),0.,0.,np.sin(yaw/2)];self.data.qpos[self.qids]=self.c['default_q']
        self.obs.reset();self.control_step=0
        self.obs.target_yaw=yaw
        self.targets=deque([np.zeros(16) for _ in range(self.delay+1)],maxlen=self.delay+1)
        mujoco.mj_forward(self.model,self.data)

    def scan(self):
        rotation=self.data.xmat[self.base].reshape(3,3)
        yaw=np.arctan2(rotation[1,0],rotation[0,0]);cy,sy=np.cos(yaw),np.sin(yaw)
        offset=self.c['env']['scene']['v10_pgtt_scanner']['offset']['pos']
        x=np.linspace(1+float(offset[0]),-1+float(offset[0]),21)
        y=np.linspace(.7,-.7,15)
        points=np.zeros((21,15,3),dtype=np.float32)
        groups=np.array([1,0,0,0,0,0],dtype=np.uint8)
        geom=np.zeros(1,dtype=np.int32)
        position=self.data.xpos[self.base]
        for i,xx in enumerate(x):
            for j,yy in enumerate(y):
                origin=np.array([position[0]+cy*xx-sy*yy,position[1]+sy*xx+cy*yy,position[2]+20.])
                distance=mujoco.mj_ray(self.model,self.data,origin,np.array([0.,0.,-1.]),groups,True,self.base,geom)
                points[i,j]=[xx,yy,origin[2]-distance if distance>=0 else np.nan]
        return points,yaw

    def read_sample(self):
        # Equivalent to synchronized local odometry on hardware. Never use the
        # commanded velocity to compensate the measured terrain geometry.
        self.obs.odometry_xy=self.data.xpos[self.base,:2].copy()
        self.obs.odometry_step=self.control_step
        velocity=np.zeros(6)
        mujoco.mj_objectVelocity(self.model,self.data,mujoco.mjtObj.mjOBJ_BODY,self.base,velocity,1)
        rotation=self.data.xmat[self.base].reshape(3,3)
        gravity=rotation.T @ np.array([0.,0.,-1.])
        points,yaw=self.scan()
        sample=RobotSample(float(self.data.time),velocity[:3].copy(),gravity,
                           self.data.qpos[self.qids].copy(),self.data.qvel[self.vids].copy(),points,yaw)
        sample.validate()
        return sample

    def observation(self,requested):
        sample=self.read_sample();x=self.data.xpos[self.base,0]
        # A known straight evaluation course defines entry/exit, not a hidden
        # perfect terrain feature. Height features are always obtained by mj_ray.
        heading_active=(self.course['terrain'].startswith(('stairs','platform'))
                        and self.course['start']-.65<=x<=self.course['end']+.6
                        and abs(self.data.xpos[self.base,1]-self.course.get('spawn_y',0.))<1.4)
        obs=self.obs.build(sample.omega_body,sample.gravity_body,sample.joint_pos,sample.joint_vel,
                           sample.elevation_points_yaw,sample.yaw,self.control_step,requested,heading_active)
        return obs

    def step(self,action):
        action=np.asarray(action,dtype=np.float64)
        if action.shape!=(16,) or not np.isfinite(action).all():raise ValueError('Nonfinite or incorrectly shaped action')
        action=np.clip(action,-self.c['action_clip'],self.c['action_clip'])
        self.obs.previous_action=action.astype(np.float32)
        torque_peak=0.;saturated=0
        for _ in range(self.c['decimation']):
            self.targets.append(action.copy())
            target_q,target_dq=motor_targets(self.targets[0],self.c)
            torque=self.c['kp']*(target_q-self.data.qpos[self.qids])+self.c['kd']*(target_dq-self.data.qvel[self.vids])
            saturated+=int((np.abs(torque)>self.c['effort']).sum())
            applied=np.clip(torque,-self.c['effort'],self.c['effort'])
            self.data.ctrl[self.aids]=applied
            torque_peak=max(torque_peak,float(np.abs(applied).max()))
            mujoco.mj_step(self.model,self.data)
        self.control_step+=1
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():raise RuntimeError('Nonfinite MuJoCo state')
        up=self.data.xmat[self.base].reshape(3,3)[2,2]
        return torque_peak,saturated,up<.4


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,default=DEFAULT_BUNDLE,help='checkpoint.pt + env.yaml + agent.yaml')
    parser.add_argument('--model',type=Path,default=DEFAULT_MODEL)
    parser.add_argument('--terrain',choices=['flat','rough','stairs-up','stairs-down'],default='flat')
    parser.add_argument('--height',type=float,default=.08);parser.add_argument('--depth',type=float,default=.30)
    parser.add_argument('--stairs',type=int,default=6);parser.add_argument('--seconds',type=float,default=10.)
    parser.add_argument('--vx',type=float,default=.2);parser.add_argument('--vy',type=float,default=0.)
    parser.add_argument('--yaw-rate',type=float,default=0.);parser.add_argument('--delay',type=int,choices=[0,1],default=1)
    parser.add_argument('--noise',action='store_true');parser.add_argument('--viewer',action='store_true')
    parser.add_argument('--stand',action='store_true',help='zero-action PD smoke test, not learned policy')
    parser.add_argument('--seed',type=int,default=42);parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not 0<args.seconds<=3600 or not np.isfinite([args.vx,args.vy,args.yaw_rate]).all():parser.error('Invalid duration or command')
    if args.terrain.startswith('stairs') and (abs(args.vy)>0 or abs(args.yaw_rate)>0):
        parser.error('Straight stair evaluation currently supports vx only')
    torch.set_num_threads(1);torch.manual_seed(args.seed);np.random.seed(args.seed)
    c=contract(args.bundle/'env.yaml',args.bundle/'agent.yaml')
    actor,iteration=(None,None) if args.stand else load_actor(args.bundle/'checkpoint.pt',c)
    output=args.output or PROJECT/'sim2sim_artifacts'/f'{datetime.now():%Y%m%d_%H%M%S_%f}_{args.terrain}'
    output.mkdir(parents=True,exist_ok=False)
    model,xml,course=build_scene(args.model,c,args.terrain,args.height,args.depth,args.stairs,args.seed)
    (output/'scene.xml').write_text(xml,encoding='utf8')
    sim=Simulation(model,c,course,args.delay,args.noise)
    metadata=dict(terrain=course,seed=args.seed,policy_iteration=iteration,policy='zero_action_PD' if args.stand else str(args.bundle/'checkpoint.pt'),
                  model=str(args.model),model_sha256=digest(args.model),mass_kg=float(model.body_mass.sum()),
                  checkpoint_sha256=None if args.stand else digest(args.bundle/'checkpoint.pt'),
                  physics_dt=c['physics_dt'],control_dt=c['control_dt'],joint_order=JOINT_NAMES,
                  mjcf_qpos_indices=sim.qids.tolist(),mjcf_actuator_indices=sim.aids.tolist(),
                  hidden_dims=c['agent']['policy']['actor_hidden_dims'],observation_dim=c['observation_dim'],action_dim=16,
                  noise=args.noise,actuator_delay_physics_steps=args.delay,
                  limitations=['MJCF is a local official model; USD inertial/collision parity has not been certified.',
                               'Straight evaluation course uses configured entry/exit heading gates; not the training curriculum.',
                               'Nominal dynamics: no mass/friction randomization; PhysX velocity caps are not reproduced.'])
    (output/'metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf8')
    viewer=None;observations=[];actions=[];fallen=False;start=time.perf_counter();warnings=[]
    try:
        if args.viewer:
            from mujoco import viewer as mj_viewer
            viewer=mj_viewer.launch_passive(model,sim.data)
            viewer.cam.distance=3.;viewer.cam.azimuth=135.;viewer.cam.elevation=-20
        with (output/'trajectory.csv').open('w',newline='',encoding='utf8') as f:
            writer=csv.writer(f);writer.writerow(['time_s','x','y','z','vx_world','vy_world','vz_world','torque_peak_nm','saturated_actuator_substeps','fallen'])
            for step in range(round(args.seconds/c['control_dt'])):
                tick=time.perf_counter()
                requested=[0.,0.,0.] if args.stand else [args.vx,args.vy,args.yaw_rate]
                obs=sim.observation(requested)
                with torch.inference_mode():
                    action=np.zeros(16) if args.stand else actor(torch.from_numpy(obs)[None]).numpy()[0]
                observations.append(obs);actions.append(action.copy())
                peak,saturated,fallen=sim.step(action)
                velocity=np.zeros(6);mujoco.mj_objectVelocity(model,sim.data,mujoco.mjtObj.mjOBJ_BODY,sim.base,velocity,0)
                writer.writerow([sim.data.time,*sim.data.xpos[sim.base],*velocity[3:],peak,saturated,int(fallen)])
                if viewer:
                    if not viewer.is_running():break
                    viewer.cam.lookat[:]=sim.data.xpos[sim.base];viewer.sync()
                    time.sleep(max(0,c['control_dt']-(time.perf_counter()-tick)))
                if fallen:break
        warnings=[int(w.number) for w in sim.data.warning]
        np.savez_compressed(output/'policy_io.npz',observations=np.asarray(observations),actions=np.asarray(actions))
        result=dict(status='FALL' if fallen else 'ROLLOUT_FINISHED',simulated_s=float(sim.data.time),
                    wall_s=time.perf_counter()-start,control_steps=len(actions),final_position=sim.data.xpos[sim.base].tolist(),
                    mujoco_warning_counts=warnings,policy_iteration=iteration,
                    route_exit_reached=None if not args.terrain.startswith('stairs') else bool(sim.data.xpos[sim.base,0]>course['end']+.6 and abs(sim.data.xpos[sim.base,1])<1.2 and not fallen),
                    note='Finite rollout/interface check, not certification of trained walking or staircase success.')
        (output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8')
        print(json.dumps({'output':str(output),**result},ensure_ascii=False,indent=2))
        if any(warnings):raise RuntimeError('MuJoCo emitted numerical warnings; inspect result.json')
    finally:
        if viewer:viewer.close()


if __name__=='__main__':main()
