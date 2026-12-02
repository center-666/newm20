"""Persistent MuJoCo terrain arena plus a Chinese desktop control panel."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
from pathlib import Path
import queue
import time
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import mujoco
from mujoco_desktop_view import DesktopView, global_hotkey_code
import numpy as np
import torch

from sim2sim_m20 import Simulation, DEFAULT_BUNDLE
from sim2sim_bridge import PROJECT, contract, load_actor, digest
from sim2sim_arena import build_arena

DEFAULT_WORKBENCH_BUNDLE = PROJECT / 'sim2sim_artifacts/model_v11_1000_candidate'
COMMAND_LIMITS = np.array([1.5,.5,1.0],dtype=float)
MAX_CATCH_UP_STEPS = 4
STAIR_HEIGHT_CM = (8,10,12,14,16,18,20,22)
STAIR_TREAD_CM = (25,30,35,40)
SLOPE_DEGREES = (10,15,20,25,30)


def adjust_command_component(value,axis,delta):
    if axis not in (0,1,2):raise ValueError('command axis must be 0, 1 or 2')
    return float(np.clip(float(value)+float(delta),-COMMAND_LIMITS[axis],COMMAND_LIMITS[axis]))


from deployment_interface import MuJoCoBackend


def cycle_station_index(index, direction, count):
    if count <= 0 or direction not in (-1, 1):
        raise ValueError('Station cycling needs a positive count and direction +/-1')
    return (int(index) + direction) % count


def control_steps_due(now, next_control_time, control_dt, max_catch_up=4):
    """Advance policy control at the configured rate independently of rendering."""
    if control_dt <= 0.0 or max_catch_up < 1:
        raise ValueError("Invalid control scheduling settings")
    if now < next_control_time:
        return 0, next_control_time
    due = int((now - next_control_time) / control_dt) + 1
    steps = min(due, max_catch_up)
    next_control_time += steps * control_dt
    if due > max_catch_up:
        next_control_time = now + control_dt
    return steps, next_control_time


class Workbench:
    def __init__(self,bundle,root,auto_close=0):
        self.root=root;self.bundle=bundle;self.auto_close=auto_close;self.created=time.perf_counter()
        self.c=contract(bundle/'env.yaml',bundle/'agent.yaml');self.actor,self.iteration=load_actor(bundle/'checkpoint.pt',self.c)
        self.actions=queue.SimpleQueue();self.viewer=None;self.closed=False;self.paused=False;self.policy=False
        self.latest_obs=np.zeros(63,dtype=np.float32)
        self.follow=False;self.selected=0;self.episode=0;self.last_status=0.;self.last_flush=0.
        self.next_control_time=time.perf_counter()
        self.output=PROJECT/'sim2sim_artifacts'/f'{datetime.now():%Y%m%d_%H%M%S_%f}_workbench'
        self.output.mkdir(parents=True,exist_ok=False)
        self.events=(self.output/'events.jsonl').open('a',encoding='utf8')
        self.trajectory=(self.output/'trajectory.jsonl').open('a',encoding='utf8')
        self.height=tk.StringVar(value='8');self.depth=tk.StringVar(value='30');self.slope=tk.StringVar(value='10')
        self.station=tk.StringVar();self.status=tk.StringVar(value='正在创建 MuJoCo 场景…')
        self.vx=tk.DoubleVar(value=0.);self.vy=tk.DoubleVar(value=0.);self.yaw=tk.DoubleVar(value=0.)
        self.mode_text=tk.StringVar(value='站立 PD');self.pause_text=tk.StringVar(value='暂停仿真')
        self.build_panel();self.root.bind_all('<KeyPress>',self.on_global_key,add='+')
        self.rebuild();self.root.protocol('WM_DELETE_WINDOW',self.close)
        self.root.after(20,self.tick)

    def on_global_key(self,event):
        code=global_hotkey_code(event)
        if code is None:return None
        self.key(code)
        return 'break'

    def event(self,name,**values):
        record=dict(time=datetime.now().astimezone().isoformat(),event=name,episode=self.episode,**values)
        self.events.write(json.dumps(record,ensure_ascii=False)+'\n');self.events.flush()

    def build_panel(self):
        r=self.root;r.title('M20 MuJoCo · 多地形工作台');r.geometry('480x800+1190+40');r.minsize(460,740)
        style=ttk.Style();style.theme_use('clam');style.configure('.',font=('Microsoft YaHei UI',10))
        frame=ttk.Frame(r,padding=16);frame.pack(fill='both',expand=True)
        ttk.Label(frame,text='M20 多地形仿真工作台',font=('Microsoft YaHei UI',17,'bold')).pack(anchor='w')
        ttk.Label(frame,text='同一场景显示全部地形站。',padding=(0,6)).pack(anchor='w')
        ttk.Label(frame,text='选择区域并重置机器人').pack(anchor='w',pady=(10,4))
        self.station_box=ttk.Combobox(frame,textvariable=self.station,state='readonly',width=44)
        self.station_box.pack(fill='x');self.station_box.bind('<<ComboboxSelected>>',lambda e:self.reset_station(self.station_box.current()))
        self.terrain_help=tk.StringVar()
        ttk.Label(frame,textvariable=self.terrain_help,wraplength=440).pack(anchor='w',pady=3)
        ttk.Button(frame,text='重置到区域起点  [R]',command=lambda:self.reset_station(self.selected)).pack(fill='x',pady=5)
        row=ttk.Frame(frame);row.pack(fill='x')
        ttk.Button(row,text='全场鸟瞰  [O]',command=self.overview).pack(side='left',fill='x',expand=True)
        ttk.Button(row,text='跟随机器人  [F]',command=self.follow_camera).pack(side='left',fill='x',expand=True)
        ttk.Separator(frame).pack(fill='x',pady=12)
        row=ttk.Frame(frame);row.pack(fill='x')
        ttk.Label(row,text='楼梯高度 cm').grid(row=0,column=0);ttk.Label(row,text='踏深 cm').grid(row=0,column=1)
        ttk.Label(row,text='坡度 °').grid(row=0,column=2)
        ttk.Combobox(row,textvariable=self.height,values=STAIR_HEIGHT_CM,width=10,state='readonly').grid(row=1,column=0,padx=3)
        ttk.Combobox(row,textvariable=self.depth,values=STAIR_TREAD_CM,width=10,state='readonly').grid(row=1,column=1,padx=3)
        ttk.Combobox(row,textvariable=self.slope,values=SLOPE_DEGREES,width=10,state='readonly').grid(row=1,column=2,padx=3)
        ttk.Button(frame,text='应用地形参数并重置场景',command=self.apply_terrain).pack(fill='x',pady=6)
        ttk.Label(frame,text='楼梯 8–22 cm（2 cm 间隔）×踏深 25–40 cm（5 cm 间隔）；坡度 10–30°。块地峰谷差 ≤5 cm，固定碎石凸起 ≤5 cm；单级高台 25–75 cm（5 cm 间隔）。',wraplength=440).pack(anchor='w')
        ttk.Separator(frame).pack(fill='x',pady=12)
        row=ttk.Frame(frame);row.pack(fill='x')
        self.policy_button=ttk.Button(row,text='启用策略  [P]',command=self.toggle_policy)
        self.policy_button.pack(side='left',fill='x',expand=True)
        ttk.Button(row,textvariable=self.pause_text,command=self.toggle_pause).pack(side='left',fill='x',expand=True)
        ttk.Label(frame,textvariable=self.mode_text,foreground='#125d85').pack(anchor='w',pady=4)
        for axis,(label,var) in enumerate([('前进 vx  m/s',self.vx),('侧移 vy  m/s',self.vy),('转向 yaw  rad/s',self.yaw)]):
            lo,hi=-COMMAND_LIMITS[axis],COMMAND_LIMITS[axis]
            row=ttk.Frame(frame);row.pack(fill='x',pady=3)
            ttk.Label(row,text=label,width=17).pack(side='left')
            ttk.Scale(row,variable=var,from_=lo,to=hi).pack(side='left',fill='x',expand=True)
            ttk.Spinbox(row,textvariable=var,from_=lo,to=hi,increment=.05,width=6,format='%.2f').pack(side='right')
        ttk.Button(frame,text='速度归零 / 停止前进  [X]',command=self.zero_command).pack(fill='x',pady=4)
        ttk.Button(frame,text='加载另一组 checkpoint + env.yaml + agent.yaml',command=self.load_bundle).pack(fill='x',pady=4)
        ttk.Label(frame,text='在场景或面板中按 P 启用策略。\nW/S 或 ↑↓ 调前后；A/D 或 ←→ 调转向；\nQ/E 调侧移；X 停止；空格暂停；F11 全屏。\n速度上限 vx±1.5、vy±0.5 m/s、yaw±1 rad/s；1–9 切区，[/]遍历，R 重置。',wraplength=440).pack(anchor='w',pady=8)
        ttk.Label(frame,textvariable=self.status,wraplength=440,justify='left',relief='groove',padding=8).pack(fill='both',expand=True)
        ttk.Label(frame,text='当前仅连接 MuJoCo，没有实机发送功能。',foreground='#606060').pack(anchor='w',pady=(8,0))

    def key(self,code):
        self.actions.put(code)
        self.event('keyboard_input',key_code=int(code))

    def rebuild(self):
        model,xml,stations=build_arena(self.c,height=float(self.height.get())/100,depth=float(self.depth.get())/100,
                                       slope_degrees=float(self.slope.get()))
        if self.viewer:self.viewer.close()
        self.model,self.stations=model,stations
        heights=[round(s['platform_height']*100) for s in stations if s.get('platform_height') is not None]
        self.terrain_help.set(f'共 {len(stations)} 个区域；1–9 直接选择，[/]循环切换。高台 cm：'+', '.join(map(str,heights)))
        self.selected=min(self.selected,len(stations)-1)
        self.sim=Simulation(model,self.c,stations[self.selected]);self.backend=MuJoCoBackend(self.sim)
        self.next_control_time=time.perf_counter()
        self.station_box['values']=[f"{s['id']} · {s['title']}" for s in stations];self.station_box.current(self.selected)
        (self.output/f'scene_{self.episode}.xml').write_text(xml,encoding='utf8')
        self.viewer=DesktopView(self.root,model,self.sim.data,self.key)
        with self.viewer.lock():
            self.viewer.opt.label=mujoco.mjtLabel.mjLABEL_SITE
            self.viewer.opt.sitegroup[:]=0;self.viewer.opt.sitegroup[3]=1
        self.overview();self.policy=False;self.update_mode();self.zero_command()
        self.event('scene_created',stations=stations,policy_iteration=self.iteration,bundle=str(self.bundle),
                   checkpoint_sha256=digest(self.bundle/'checkpoint.pt'))
        self.root.lift()

    def apply_terrain(self):
        try:
            self.episode+=1;self.rebuild()
        except Exception as e:self.paused=True;messagebox.showerror('地形创建失败',str(e),parent=self.root)

    def reset_station(self,index):
        if not 0<=index<len(self.stations):return
        self.selected=index;self.station_box.current(index);self.episode+=1
        with self.viewer.lock():
            self.sim.course=self.stations[index];self.sim.reset()
        self.next_control_time=time.perf_counter()
        self.policy=False;self.paused=False;self.pause_text.set('暂停仿真');self.zero_command();self.update_mode()
        self.follow_camera();self.event('reset',station=index+1,title=self.stations[index]['title'])

    def overview(self):
        self.follow=False
        if self.viewer:
            with self.viewer.lock():
                self.viewer.cam.lookat[:]=[15,-5,.25];self.viewer.cam.distance=44.
                self.viewer.cam.azimuth=90.;self.viewer.cam.elevation=-65.

    def follow_camera(self):
        self.follow=True
        if self.viewer:
            with self.viewer.lock():
                self.viewer.cam.lookat[:]=self.sim.data.xpos[self.sim.base];self.viewer.cam.distance=3.8
                self.viewer.cam.azimuth=135.;self.viewer.cam.elevation=-25.

    def zero_command(self):self.vx.set(0.);self.vy.set(0.);self.yaw.set(0.)

    def toggle_pause(self):
        self.paused=not self.paused;self.pause_text.set('继续仿真' if self.paused else '暂停仿真')
        self.event('pause',paused=self.paused)

    def update_mode(self):
        self.mode_text.set(f"{'策略回放' if self.policy else '站立 PD'} · checkpoint 第 {self.iteration} 轮 · {self.c['observation_dim']}→16")
        self.policy_button['text']='切回站立 PD  [P]' if self.policy else '启用策略  [P]'

    def toggle_policy(self):
        self.policy=not self.policy;self.sim.obs.previous_action[:]=0;self.update_mode()
        self.event('control_mode',policy=self.policy)

    def load_bundle(self):
        folder=filedialog.askdirectory(title='选择包含 checkpoint.pt、env.yaml、agent.yaml 的目录',parent=self.root)
        if not folder:return
        try:
            c=contract(Path(folder)/'env.yaml',Path(folder)/'agent.yaml');actor,iteration=load_actor(Path(folder)/'checkpoint.pt',c)
            self.c,self.actor,self.iteration,self.bundle=c,actor,iteration,Path(folder)
            self.episode+=1;self.rebuild()
        except Exception as e:messagebox.showerror('权重加载失败',str(e),parent=self.root)

    def process_keys(self):
        while not self.actions.empty():
            code=self.actions.get()
            if 49<=code<=57:self.reset_station(code-49)
            elif code in (82,):self.reset_station(self.selected)
            elif code==91:self.reset_station(cycle_station_index(self.selected,-1,len(self.stations)))
            elif code==93:self.reset_station(cycle_station_index(self.selected,1,len(self.stations)))
            elif code==80:self.toggle_policy()
            elif code==32:self.toggle_pause()
            elif code==88:self.zero_command()
            elif code==79:self.overview()
            elif code==70:self.follow_camera()
            elif code in (87,83):self.vx.set(adjust_command_component(self.vx.get(),0,.05 if code==87 else -.05))
            elif code in (65,68):self.yaw.set(adjust_command_component(self.yaw.get(),2,.1 if code==65 else -.1))
            elif code in (81,69):self.vy.set(adjust_command_component(self.vy.get(),1,.05 if code==81 else -.05))

    def tick(self):
        if self.closed:return
        started=time.perf_counter()
        try:
            self.process_keys()
            if not self.viewer.is_running():self.close();return
            if self.auto_close and started-self.created>self.auto_close:self.close();return
            command=np.array([self.vx.get(),self.vy.get(),self.yaw.get()],dtype=float)
            if not np.isfinite(command).all():raise ValueError('速度指令必须是有限数字')
            command=np.clip(command,-COMMAND_LIMITS,COMMAND_LIMITS)
            if not self.paused:
                steps, self.next_control_time = control_steps_due(
                        started, self.next_control_time, self.c['control_dt'], MAX_CATCH_UP_STEPS)
                for _ in range(steps):
                    with self.viewer.lock():
                        # Keep observation, policy inference and actuation at the trained control rate.
                        sample=self.backend.read_sample()
                        course=self.sim.course
                        x,y,_=self.sim.data.xpos[self.sim.base]
                        climb=(course['terrain'].startswith(('stairs','platform')) and course['start']-.65<=x<=course['end']+.6
                               and abs(y-course['spawn_y'])<1.4)
                        obs=self.sim.obs.build(sample.omega_body,sample.gravity_body,sample.joint_pos,sample.joint_vel,
                            sample.elevation_points_yaw,sample.yaw,self.sim.control_step,command if self.policy else [0.,0.,0.],climb)
                        self.latest_obs[:]=obs[:63]
                        self.viewer.set_v11_6d(obs[57:63])
                        with torch.inference_mode():
                            action=self.actor(torch.from_numpy(obs)[None]).numpy()[0] if self.policy else np.zeros(16)
                        peak,saturated,fallen=self.backend.apply_action(action)
                        if self.follow:self.viewer.cam.lookat[:]=self.sim.data.xpos[self.sim.base]
                    if self.sim.control_step%5==0:
                        self.trajectory.write(json.dumps(dict(episode=self.episode,time_s=sample.time_s,station=self.selected+1,
                            policy=self.policy,command=command.tolist(),position=self.sim.data.xpos[self.sim.base].tolist(),
                            obs=obs.tolist(),action=action.tolist(),torque_peak_nm=peak,saturated=saturated,fallen=bool(fallen)))+'\n')
                    if fallen:
                        self.paused=True;self.pause_text.set('Resume simulation');self.event('fall',station=self.selected+1)
                        self.next_control_time=time.perf_counter()+self.c['control_dt']
                        break
            else:
                self.next_control_time=started+self.c['control_dt']
            if started-self.last_status>.3:
                self.last_status=started
                pos=self.sim.data.xpos[self.sim.base]
                self.status.set(f"区域 {self.selected+1}：{self.stations[self.selected]['title']}\n"
                    f"{'已暂停（可按 R 重置）' if self.paused else '运行中'}  |  仿真 {self.sim.data.time:.1f} s\n"
                    f"位置：{pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f} m\n"
                    f"指令：{command[0]:+.2f}, {command[1]:+.2f}, {command[2]:+.2f}\n"
                    f"感知：{'高台模型：坡面过滤 / 25–75 cm高台（部署适配）' if self.c.get('v11_platform_actor',False) else '旧楼梯模型：坡面过滤；高台未专门训练'}\n日志：{self.output.name}")
            if started-self.last_flush>1:
                self.last_flush=started;self.trajectory.flush()
                (self.output/'live_status.json').write_text(json.dumps(dict(state='PAUSED' if self.paused else 'RUNNING',
                    station=self.selected+1,policy=self.policy,time_s=float(self.sim.data.time),
                    command=command.tolist(),perception_6d=self.latest_obs[57:63].tolist(),
                    control_steps=self.sim.control_step,updated_unix=time.time()),indent=2))
            self.viewer.sync()
        except Exception as e:
            self.paused=True;self.pause_text.set('继续仿真');self.status.set('已暂停：'+str(e))
            self.event('error',message=str(e))
        if not self.closed:
            delay=max(1,min(10,int((self.next_control_time-time.perf_counter())*1000)))
            self.root.after(delay,self.tick)

    def close(self):
        if self.closed:return
        self.closed=True;self.event('closed');self.trajectory.close();self.events.close()
        if self.viewer:self.viewer.close()
        self.root.destroy()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,default=DEFAULT_WORKBENCH_BUNDLE)
    parser.add_argument('--auto-close',type=float,default=0,help='GUI test only; zero keeps both windows open')
    args=parser.parse_args();torch.set_num_threads(1)
    root=tk.Tk()
    try:
        Workbench(args.bundle,root,args.auto_close);root.mainloop()
    except Exception as e:
        messagebox.showerror('M20工作台启动失败',str(e),parent=root)
        root.destroy();raise


if __name__=='__main__':main()
