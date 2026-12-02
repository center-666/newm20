"""M20 torque-controlled standing MPC. Simulation only; no hardware interface."""
import argparse
import csv
import json
import os
from pathlib import Path
import time

# Small dense MPC matrices suffer from BLAS thread startup/oversubscription.
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(variable,'1')

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from model import build_model, LEGS
from centroidal_mpc import StandingMPC


def run(args):
    model = build_model()
    data = mujoco.MjData(model)
    base = model.body('base_link').id
    wheels = [model.body(f'{leg}_wheel').id for leg in LEGS]
    joints = [model.joint(model.actuator(i).name).id for i in range(model.nu)]
    qids = model.jnt_qposadr[joints]
    vids = model.jnt_dofadr[joints]
    neutral = np.zeros(model.nu)
    is_wheel = np.array(['wheel' in model.actuator(i).name for i in range(model.nu)])
    for i in range(model.nu):
        name = model.actuator(i).name
        front = name.startswith(('fl','fr'))
        if 'hipy' in name:
            neutral[i] = -.3 if front else .3
        if 'knee' in name:
            neutral[i] = .6 if front else -.6
    data.qpos[2] = .6
    data.qpos[qids] = neutral
    mujoco.mj_forward(model, data)
    # Official wheel collision radius is 0.09 m; start just touching the floor.
    data.qpos[2] += .09 - np.mean(data.xpos[wheels, 2])
    mujoco.mj_forward(model, data)
    mass = float(model.body_mass.sum())
    mpc = StandingMPC(mass)
    reference = np.zeros(12)
    reference[3:6] = data.subtree_com[base]
    inertia = np.zeros((3,3))
    for b in range(1, model.nbody):
        r = data.xipos[b] - data.subtree_com[base]
        rot = data.ximat[b].reshape(3,3)
        inertia += rot @ np.diag(model.body_inertia[b]) @ rot.T
        inertia += model.body_mass[b]*(r@r*np.eye(3)-np.outer(r,r))
    viewer = None
    if args.viewer:
        from mujoco import viewer as mjviewer
        viewer = mjviewer.launch_passive(model, data)
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2.5, 130, -20
        viewer.cam.lookat[:] = [0,0,.35]
        viewer.opt.geomgroup[1] = 0  # mesh visuals, collision bodies remain physical
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    samples, solve_ms = [], []
    dt = model.opt.timestep
    stride = round(mpc.dt/dt)
    forces = np.tile([0,0,mass*9.81/4],(4,1))
    jp, jr = np.zeros((3,model.nv)), np.zeros((3,model.nv))
    com_jac = np.zeros((3,model.nv))
    for step in range(round(args.seconds/dt)):
        wall = time.perf_counter()
        if viewer is not None and not viewer.is_running():
            break
        com = data.subtree_com[base].copy()
        rot = data.xmat[base].reshape(3,3)
        rpy = Rotation.from_matrix(rot).as_euler('xyz')
        mujoco.mj_jacSubtreeCom(model,data,com_jac,base)
        mujoco.mj_jacBody(model,data,jp,jr,base)
        state = np.r_[rpy,com,jr@data.qvel,com_jac@data.qvel]
        if step % stride == 0:
            contacts = data.xpos[wheels].copy()
            contacts[:,2] -= .09
            start = time.perf_counter()
            forces = mpc.solve(state, reference, contacts-com, rot@inertia@rot.T)
            solve_ms.append((time.perf_counter()-start)*1000)
        # Force at a wheel-ground point includes the wheel-axis moment.
        torque = data.qfrc_bias[vids].copy()
        for b, force in zip(wheels, forces):
            point = data.xpos[b].copy()
            point[2] -= .09
            mujoco.mj_jac(model,data,jp,jr,point,b)
            torque -= jp[:,vids].T @ force
        # Modest posture regularization; wheel angle PD represents active braking.
        kp = np.where(is_wheel, 12., 35.)
        kd = np.where(is_wheel, 1.5, 5.)
        torque += kp*(neutral-data.qpos[qids])-kd*data.qvel[vids]
        data.ctrl[:] = np.clip(torque, model.actuator_ctrlrange[:,0], model.actuator_ctrlrange[:,1])
        data.xfrc_applied[:] = 0
        if args.push and 3.0 <= data.time < 3.2:
            data.xfrc_applied[base,:3] = [args.push,0,0]
        if step % 10 == 0:
            samples.append([data.time,*data.xpos[base],*rpy,*com,
                            np.max(np.abs(data.ctrl)),data.ncon,*forces.ravel()])
        if args.debug and step % 50 == 0:
            print('debug',round(data.time,3),'rpy',rpy.round(3),'f',forces.round(1),'q',data.qpos[qids].round(2),'tau',data.ctrl.round(1),'ncon',data.ncon)
        if not np.isfinite(data.qpos).all() or data.xpos[base,2]<.25 or np.max(np.abs(rpy[:2]))>.7:
            raise RuntimeError(f'Robot fell or invalid state at t={data.time:.3f}; base={data.xpos[base]}, rpy={rpy}')
        mujoco.mj_step(model,data)
        if viewer is not None:
            viewer.sync()
            time.sleep(max(0, dt-(time.perf_counter()-wall)))
    if viewer is not None:
        viewer.close()
    names = ['time','base_x','base_y','base_z','roll','pitch','yaw','com_x','com_y','com_z','max_torque','contacts']
    names += [f'{leg}_f{axis}' for leg in LEGS for axis in 'xyz']
    with (output/'trajectory.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.writer(f); writer.writerow(names); writer.writerows(samples)
    values=np.asarray(samples)
    report=dict(duration_s=float(data.time),mass_kg=mass,solver_status=mpc.status,
                solver_failures=mpc.failures,mpc_solves=len(solve_ms),
                mean_solve_ms=float(np.mean(solve_ms)),max_solve_ms=float(np.max(solve_ms)),
                max_abs_roll_pitch_deg=float(np.rad2deg(np.abs(values[:,4:6])).max()),
                min_base_height_m=float(values[:,3].min()),
                max_com_height_error_m=float(np.abs(values[:,9]-reference[5]).max()),
                max_xy_displacement_m=float(np.linalg.norm(values[:,1:3]-values[0,1:3],axis=1).max()),
                push_N=args.push,sim_only=True)
    (output/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
    axes[0].plot(values[:,0],values[:,3]);axes[0].set_ylabel('Base height (m)')
    axes[1].plot(values[:,0],np.rad2deg(values[:,4:6]),label=['Roll','Pitch']);axes[1].legend();axes[1].set_ylabel('Angle (deg)')
    axes[2].plot(values[:,0],values[:,14::3],label=LEGS);axes[2].legend();axes[2].set_ylabel('MPC Fz (N)');axes[2].set_xlabel('Time (s)')
    fig.tight_layout();fig.savefig(output/'standing.png',dpi=150);plt.close(fig)
    if args.snapshot:
        camera=mujoco.MjvCamera()
        camera.lookat[:]=data.xpos[base]
        camera.distance,camera.azimuth,camera.elevation=2.,125.,-20.
        with mujoco.Renderer(model,height=480,width=640) as renderer:
            option=mujoco.MjvOption()
            option.geomgroup[1]=0
            renderer.update_scene(data,camera=camera,scene_option=option)
            from PIL import Image
            Image.fromarray(renderer.render()).save(output/'m20_preview.png')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seconds',type=float,default=10.)
    parser.add_argument('--viewer',action='store_true')
    parser.add_argument('--debug',action='store_true')
    parser.add_argument('--snapshot',action='store_true',help='Render a final-frame PNG using OpenGL')
    parser.add_argument('--push',type=float,default=0.,help='World +x disturbance (N), t=3.0..3.2 s')
    parser.add_argument('--output',default=str(Path(__file__).parent/'results'))
    args=parser.parse_args()
    if args.seconds<=0:
        parser.error('--seconds must be positive')
    run(args)
