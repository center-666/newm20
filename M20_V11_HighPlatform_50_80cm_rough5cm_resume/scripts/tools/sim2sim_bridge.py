"""CPU bridge for this project's native 63D V11 and 83D OnePolicy actors."""
from __future__ import annotations

import ast
from dataclasses import fields
import hashlib
import importlib.util
from pathlib import Path
import re
import sys
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
import yaml

PROJECT = Path(__file__).resolve().parents[2]
PACKAGE = PROJECT / 'source/m20_v11/m20_v11'
LEG_NAMES = [f'{side}_{joint}_joint' for side in ('fl','fr','hl','hr') for joint in ('hipx','hipy','knee')]
JOINT_NAMES = LEG_NAMES + [f'{side}_wheel_joint' for side in ('fl','fr','hl','hr')]
OBS_ORDER = ('base_ang_vel','projected_gravity','velocity_commands','joint_pos','joint_vel',
             'actions','height_scan','terrain_history','stair_heading_error')
V11_OBS_ORDER = ('base_ang_vel','projected_gravity','velocity_commands','joint_pos','joint_vel',
                 'actions','height_scan')
ONE_POLICY_65_ORDER = V11_OBS_ORDER + ('stair_heading_error',)


def source_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, PACKAGE / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


perception = source_module('sim2sim_elevation', 'one_policy_perception.py')
history = source_module('sim2sim_history', 'one_policy_history.py')
heading = source_module('sim2sim_heading', 'one_policy_heading.py')
commands = source_module('sim2sim_commands', 'one_policy_commands.py')


def load_extractor(native_platform=False):
    """Compile only the original pure torch functions, as the project's parity test does."""
    path = PACKAGE / 'tasks/manager_based/locomotion/velocity/mdp/perceptive_spatial.py'
    if native_platform:
        path = PLATFORM_PACKAGE / 'tasks/manager_based/locomotion/velocity/mdp/perceptive_spatial.py'
    tree = ast.parse(path.read_text(encoding='utf8'))
    wanted = {'extract_two_risers_points', 'extract_three_risers_points'}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    if len(nodes) != 2:
        raise RuntimeError('Original V11 extractor interface changed')
    scope = {'torch': torch}
    exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),scope)
    return scope['extract_three_risers_points']


PLATFORM_PACKAGE = PROJECT.parent / 'M20_6D_V11_V13_20260921/source/rl_training/rl_training'


def platform_module(name):
    path = PLATFORM_PACKAGE / (name+'.py')
    spec = importlib.util.spec_from_file_location('sim2sim_'+name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_config(path):
    # BaseLoader does not instantiate !!python/object values from training YAML.
    return yaml.load(Path(path).read_text(encoding='utf8'), Loader=yaml.BaseLoader)


def resolve_pattern(value, names):
    if not isinstance(value, dict):
        return np.full(len(names),float(value))
    result = []
    for name in names:
        matches = [float(v) for pattern,v in value.items() if re.fullmatch(pattern,name)]
        if len(matches) != 1:
            raise ValueError(f'Expected one value for {name}: {matches}')
        result.append(matches[0])
    return np.array(result)


def contract(env_path, agent_path):
    env, agent = read_config(env_path), read_config(agent_path)
    obs = env['observations']['policy']
    active = tuple(k for k,v in obs.items() if isinstance(v,dict) and 'func' in v)
    if active == OBS_ORDER:
        observation_dim = 83
    elif active == ONE_POLICY_65_ORDER:
        observation_dim = 65
    elif active == V11_OBS_ORDER:
        observation_dim = 63
    else:
        raise ValueError(f'Unsupported actor observation order: {active}')
    if obs['joint_pos']['params']['asset_cfg']['joint_names'] != JOINT_NAMES:
        raise ValueError('Joint position order does not match the trained V11 joint contract')
    if obs['joint_vel']['params']['asset_cfg']['joint_names'] != JOINT_NAMES:
        raise ValueError('Joint velocity order does not match the trained V11 joint contract')
    if agent['policy']['actor_obs_normalization'] != 'false':
        raise ValueError('Normalized actor needs its saved normalizer; refusing silent omission')
    if agent['policy']['activation'] != 'elu':
        raise ValueError('This checkpoint bridge supports ELU MLP actors')
    actions = env['actions']
    if actions['joint_pos']['joint_names'] != LEG_NAMES or actions['joint_vel']['joint_names'] != JOINT_NAMES[12:]:
        raise ValueError('Unexpected action ordering')
    robot = env['scene']['robot']; actuator = robot['actuators']
    q0 = resolve_pattern(robot['init_state']['joint_pos'], JOINT_NAMES)
    scales = np.r_[resolve_pattern(actions['joint_pos']['scale'],LEG_NAMES),
                   resolve_pattern(actions['joint_vel']['scale'],JOINT_NAMES[12:])]
    c = dict(joint_names=JOINT_NAMES, default_q=q0, action_scale=scales,
             obs=obs, env=env, agent=agent,
             physics_dt=float(env['sim']['dt']), decimation=int(env['decimation']),
             control_dt=float(env['sim']['dt'])*int(env['decimation']),observation_dim=observation_dim,
             action_clip=float(agent['clip_actions']), spawn_z=float(robot['init_state']['pos'][2]))
    c['one_policy_actor'] = obs['height_scan'].get('func', '').endswith(':randomized_actor_perception')
    c['v11_platform_actor'] = obs['height_scan'].get('func','') == 'rl_training.v11_high_platform:perception'
    c['position_clip'] = tuple(map(float,actions['joint_pos']['clip']['.*']))
    c['velocity_clip'] = tuple(map(float,actions['joint_vel']['clip']['.*']))
    for dst,key in [('kp','stiffness'),('kd','damping'),('effort','effort_limit'),('armature','armature')]:
        c[dst] = np.r_[resolve_pattern(actuator['joint'][key],LEG_NAMES),
                      resolve_pattern(actuator['wheel'][key],JOINT_NAMES[12:])]
    if c['control_dt'] != .02:
        raise ValueError('History stride assumes the trained 50 Hz control period')
    return c


class Actor(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        layers=[]
        for i,(a,b) in enumerate(zip(sizes[:-1],sizes[1:])):
            layers.append(nn.Linear(a,b))
            if i < len(sizes)-2: layers.append(nn.ELU())
        self.mlp = nn.Sequential(*layers)

    def forward(self, obs):
        return self.mlp(obs)


def load_actor(path, c):
    checkpoint = torch.load(path,map_location='cpu',weights_only=True)
    if 'actor_state_dict' not in checkpoint:
        raise ValueError('Expected the current RSL-RL actor_state_dict checkpoint, not a 57D SDK policy')
    state = checkpoint['actor_state_dict']
    expected = [int(c.get('observation_dim',83))]+[int(n) for n in c['agent']['policy']['actor_hidden_dims']]+[16]
    actor=Actor(expected)
    extras=set(state)-set(actor.state_dict())
    if extras != {'distribution.log_std_param'}:
        raise ValueError(f'Unrecognized actor components/normalizer: {extras}')
    actor.load_state_dict({k:v for k,v in state.items() if k in actor.state_dict()},strict=True)
    actor.eval()
    if not all(torch.isfinite(p).all() for p in actor.parameters()):
        raise ValueError('Nonfinite actor weights')
    return actor, int(checkpoint['iter'])


class ObservationBridge:
    def __init__(self,c,noise=False,stage=2):
        self.c,self.noise,self.stage=c,noise,stage
        self.observation_dim=int(c.get('observation_dim',83))
        self.platform_edges=platform_module('v11_edge_geometry')
        self.stair_entry=platform_module('v11_stair_entry')
        raw_extractor=load_extractor(True)
        self.platform_extractor=raw_extractor
        def slope_filtered_extractor(points,**kwargs):
            # User-requested deployment correction for ALL checkpoint generations.
            # Preserve each model's height ranges; reject continuous ramps first.
            mask=self.platform_edges.abrupt_edge_mask(points,.03)
            if kwargs.get('edge_mask') is not None:mask &= kwargs['edge_mask']
            kwargs['edge_mask']=mask
            return raw_extractor(points,**kwargs)
        self.extractor=slope_filtered_extractor
        if c.get('v11_platform_actor',False):
            self.platform_core=platform_module('v11_high_platform_core')
            raw=c['env']['v11_platform_transition']
            self.platform_edge_cfg=SimpleNamespace(**{key:float(raw[key]) for key in (
                'edge_residual_min_m','stair_min_height_m','stair_max_height_m',
                'stair_height_tolerance_m','edge_corridor_half_width_m')})
        if self.observation_dim in (65,83) or c.get('one_policy_actor', False):
            settings={}
            for f in fields(perception.Elevation6DCfg):
                default=getattr(perception.Elevation6DCfg(),f.name)
                value=c['env']['one_policy_elevation'].get(f.name, str(default))
                settings[f.name] = value=='true' if isinstance(default,bool) else type(default)(value)
            settings['randomization']=noise
            # Historic 83D policies predate high-ledge encoding; preserve their ABI.
            if self.observation_dim == 83:
                settings['high_ledge_threshold'] = float('inf')
            self.elevation=perception.Elevation6D(1,'cpu',perception.Elevation6DCfg(**settings),self.extractor)
            self.history=history.TerrainHistory(1,'cpu')
        else:
            raw=c['env'].get('v11_perception',{})
            self.identity_tracking=str(raw.get('terrain_identity_tracking',False)).lower()=='true'
            self.v11_cfg={
                'stair_entry_geometry_guard':str(raw.get('stair_entry_geometry_guard',False)).lower()=='true',
                'upper_support_tolerance':float(raw.get('upper_support_tolerance',.04)),
                'min_step_height':float(raw.get('min_step_height',.05)),
                'max_step_height':float(raw.get('max_step_height',.23)),
                'height_valid_tolerance':float(raw.get('height_valid_tolerance',.002)),
                'anticipation_distance_min':float(raw.get('anticipation_distance_min',.02)),
                'anticipation_distance_max':float(raw.get('anticipation_distance_max',1.20)),
                'passed_distance':float(raw.get('passed_distance',-.30)),
                'min_riser_separation':float(raw.get('min_riser_separation',.15)),
                'forward_command_threshold':float(raw.get('forward_command_threshold',.05)),
                'corridor_half_width':float(raw.get('corridor_half_width',.20)),
                'confirmation_frames':int(raw.get('confirmation_frames',2)),
                'hysteresis_frames':int(raw.get('hysteresis_frames',2)),
                'perception_delay_steps':int(raw.get('perception_delay_steps',2)),
                'height_noise_std':float(raw.get('height_noise_std',.005)),
                'distance_noise_std':float(raw.get('distance_noise_std',.010)),
                'frame_hold_probability':float(raw.get('frame_hold_probability',.02)),
                'signed_edges':raw.get('step_feature_mode','signed_edges')=='signed_edges',
            }
            self.v11_ring=np.zeros((self.v11_cfg['perception_delay_steps']+1,6),dtype=np.float32)
            self.v11_ring_index=0
            self.v11_last_feature=np.zeros(6,dtype=np.float32)
            self.v11_tracked_feature=np.zeros(6,dtype=np.float32)
            self.v11_confirm_count=np.zeros(2,dtype=np.int64)
            self.v11_invalid_count=np.zeros(2,dtype=np.int64)
            if self.identity_tracking:
                self.terrain_tracker=platform_module('v11_terrain_tracker').TerrainTracker(1,'cpu',self.v11_cfg)
        self.reset()

    def reset(self):
        if hasattr(self,'terrain_tracker'):self.terrain_tracker.reset(torch.tensor([True]))
        self.odometry_xy=None;self.odometry_step=None
        self.high_ring=np.zeros((3,6),dtype=np.float32)
        self.high_confirm=0
        self.high_index=0
        if self.observation_dim in (65,83) or self.c.get('one_policy_actor', False):
            self.elevation.reset(torch.tensor([0])); self.history.reset(torch.tensor([0]))
        else:
            self.v11_ring.fill(0);self.v11_ring_index=0;self.v11_last_feature.fill(0)
            self.v11_tracked_feature.fill(0);self.v11_confirm_count.fill(0);self.v11_invalid_count.fill(0)
        self.previous_action=np.zeros(16,dtype=np.float32)
        self.command=torch.zeros(1,3)
        self.target_yaw=0.;self.heading_rate=0.

    def term(self,name,values):
        spec=self.c['obs'][name];value=np.asarray(values,dtype=np.float32).copy()
        noise=spec['noise']
        if self.noise and isinstance(noise,dict):
            if noise['operation'] != 'add' or not noise['func'].endswith(':uniform_noise'):
                raise ValueError('Unsupported proprioceptive noise')
            value+=np.random.uniform(float(noise['n_min']),float(noise['n_max']),value.shape)
        return np.clip(value,*map(float,spec['clip']))*float(spec['scale'])

    def build(self,omega,gravity,q,dq,points,yaw,step,requested,heading_active=False):
        self.current_yaw=yaw
        requested = np.asarray(requested, dtype=np.float32).copy()
        if self.c.get('one_policy_actor', False) and heading_active and requested[0] > .05:
            error = np.arctan2(np.sin(self.target_yaw-yaw), np.cos(self.target_yaw-yaw))
            requested[2] = float(commands.heading_hold_rate(torch.tensor([error]))[0])
        if self.c.get('v11_platform_actor',False):
            # Native V11 training commands are already the commanded targets;
            # do not introduce OnePolicy slew/heading logic in this bridge.
            self.command=torch.as_tensor(requested,dtype=torch.float32).reshape(1,3)
        else:
            self.command=commands.slew_command(self.command,torch.as_tensor(requested,dtype=torch.float32).reshape(1,3),self.c['control_dt'])
        if self.observation_dim==63 and not self.c.get('one_policy_actor', False):
            return self._build_v11(omega,gravity,q,dq,points,step)
        f=self.elevation.update(torch.as_tensor(points,dtype=torch.float32)[None],torch.zeros(1,2),
                                torch.tensor([yaw]),self.command[:,0],step,self.stage)
        h=self.history.update(f,step) if self.observation_dim == 83 else None
        if heading_active and self.command[0,0]>.05:
            desired=float(self.command[0,2]);delta=np.clip(desired-self.heading_rate,-1.5*.02,1.5*.02)
            self.heading_rate+=delta
            if not self.c.get('one_policy_actor', False):
                self.target_yaw+=self.heading_rate*.02
            error=np.arctan2(np.sin(self.target_yaw-yaw),np.cos(self.target_yaw-yaw))
            heading_obs=np.array([np.sin(error),np.cos(error)])
        else:
            self.heading_rate=0.;heading_obs=np.zeros(2)
        relative=q-self.c['default_q'];relative[12:]=0
        values=[omega,gravity,self.command.numpy()[0],relative,dq,self.previous_action,f.numpy()[0]]
        if h is not None:
            values.append(h.numpy()[0])
        if self.observation_dim != 63:
            values.append(heading_obs)
        order = OBS_ORDER if h is not None else (V11_OBS_ORDER if self.observation_dim == 63 else ONE_POLICY_65_ORDER)
        obs=np.concatenate([self.term(n,v) for n,v in zip(order,values)]).astype(np.float32)
        if obs.shape!=(self.observation_dim,) or not np.isfinite(obs).all():
            raise RuntimeError(f'Invalid OnePolicy {self.observation_dim}D observation')
        return obs

    def _build_v11(self,omega,gravity,q,dq,points,step):
        cfg=self.v11_cfg
        points_t=torch.as_tensor(np.asarray(points),dtype=torch.float32)[None]
        options={}
        if self.c.get('v11_platform_actor',False):
            options['edge_mask']=self.platform_edges.stair_edge_mask(points_t,self.platform_edge_cfg)
        pool=self.extractor(points_t,corridor_half_width=cfg['corridor_half_width'],
                            h_min=cfg['min_step_height']-cfg['height_valid_tolerance'],
                            d_end=cfg['passed_distance'],min_separation=cfg['min_riser_separation'],
                            signed_edges=cfg['signed_edges'],**options)
        heights=pool['riser_height'][0,:2].detach().cpu().numpy()
        distances=pool['riser_distance'][0,:2].detach().cpu().numpy()
        valid=pool['valid'][0,:2].detach().cpu().numpy().astype(bool)
        valid &= np.abs(heights)<=cfg['max_step_height']+cfg['height_valid_tolerance']
        promote=(not valid[0]) or distances[0]<cfg['anticipation_distance_min']
        primary=1 if promote else 0
        command_forward=float(self.command[0,0])>cfg['forward_command_threshold']
        primary_valid=(valid[primary]
                       and cfg['anticipation_distance_min']<=distances[primary]<=cfg['anticipation_distance_max'])
        b1=bool(primary_valid and command_forward)
        b2=bool((not promote) and valid[1] and b1)
        detected=np.array([b1,heights[primary] if b1 else 0.,distances[primary] if b1 else 0.,
                           b2,heights[1] if b2 else 0.,distances[1] if b2 else 0.],dtype=np.float32)
        if cfg['stair_entry_geometry_guard']:
            guarded,ascending=self.stair_entry.ascent_feature(points_t,pool,torch.tensor([command_forward]),
                cfg['min_step_height']-cfg['height_valid_tolerance'],cfg['max_step_height']+cfg['height_valid_tolerance'],
                cfg['anticipation_distance_max'],cfg['passed_distance'],cfg['upper_support_tolerance'])
            if ascending.item():
                detected=guarded[0].numpy()
                count,invalid,changed=self.stair_entry.reset_confirmation_on_target_change(
                    guarded,torch.as_tensor(self.v11_tracked_feature)[None],
                    torch.as_tensor(self.v11_confirm_count)[None],torch.as_tensor(self.v11_invalid_count)[None],
                    cfg['upper_support_tolerance'])
                self.v11_confirm_count=count[0].numpy();self.v11_invalid_count=invalid[0].numpy()
                self.v11_tracked_feature[[0,3]]=np.where(changed[0].numpy(),0.,self.v11_tracked_feature[[0,3]])
                b1,b2=bool(detected[0]),bool(detected[3])
        bits=np.array([b1,b2],dtype=bool)
        prior=self.v11_tracked_feature[[0,3]]>.5
        self.v11_confirm_count=np.where(bits,self.v11_confirm_count+1,0)
        self.v11_invalid_count=np.where(bits,0,self.v11_invalid_count+1)
        actor_bits=(bits & (self.v11_confirm_count>=cfg['confirmation_frames'])) | (
            prior & (self.v11_invalid_count<=cfg['hysteresis_frames']))
        for slot,offset in enumerate((0,3)):
            if bits[slot]:self.v11_tracked_feature[offset+1:offset+3]=detected[offset+1:offset+3]
            self.v11_tracked_feature[offset]=float(actor_bits[slot])
            if not actor_bits[slot]:self.v11_tracked_feature[offset+1:offset+3]=0.
        raw=self.v11_tracked_feature.copy()
        noisy=self.v11_last_feature.copy() if np.random.random()<cfg['frame_hold_probability'] else raw.copy()
        noisy[[1,4]]+=np.random.normal(0.,cfg['height_noise_std'],2).astype(np.float32)
        noisy[[2,5]]+=np.random.normal(0.,cfg['distance_noise_std'],2).astype(np.float32)
        noisy[[0,2,3,5]]=np.maximum(noisy[[0,2,3,5]],0.)
        noisy[[1,4]]=np.clip(noisy[[1,4]],-cfg['max_step_height'],cfg['max_step_height'])
        self.v11_ring[self.v11_ring_index]=noisy
        read=(self.v11_ring_index-cfg['perception_delay_steps'])%len(self.v11_ring)
        actor=self.v11_ring[read].copy()
        actor[1:3]*=actor[0];actor[4:6]*=actor[3]
        self.v11_ring_index=(self.v11_ring_index+1)%len(self.v11_ring)
        self.v11_last_feature=actor.copy()
        if getattr(self,'identity_tracking',False):
            if self.odometry_xy is None or self.odometry_step!=step:
                raise RuntimeError('Tracked 6D requires odometry xy at the observation timestamp')
            floor,valid_floor=self.stair_entry.ray_support_surface(points_t,cfg['upper_support_tolerance'])
            actor=self.terrain_tracker.update(pool,torch.as_tensor(self.odometry_xy,dtype=torch.float32).reshape(1,2),
                torch.tensor([self.current_yaw],dtype=torch.float32),floor,valid_floor,
                torch.tensor([command_forward]),int(step))[0].numpy().copy()
            self.v11_last_feature=actor.copy()
        if self.c.get('v11_platform_actor',False):
            # Deployment adaptation: the 25-75 cm band matches the current
            # platform curriculum even for older checkpoints. This is a change
            # to those checkpoints' original 40-80 cm observation contract.
            high=self.platform_core.high_ledge_features(points_t,self.platform_extractor,
                self.platform_edges.abrupt_edge_mask(points_t,.03),
                min_height=.248,max_height=.752).numpy()[0]
            self.high_confirm=self.high_confirm+1 if high[0]>.5 else 0
            # Native hp.perception confirms two hits, then emits immediately.
            # Preserve legacy delay only for explicit A/B diagnostics.
            # Old bundles lack the new contract marker: retain their established
            # replay behavior. New training bundles explicitly declare zero.
            saved=self.c['env'].get('single_platform',{}).get('sim2sim_extra_delay_steps',2)
            extra_delay=int(self.c.get('platform_extra_delay_steps',saved))
            if extra_delay not in (0,2):raise ValueError('Platform extra delay must be 0 or legacy 2')
            self.high_ring[self.high_index%3]=high if self.high_confirm>=2 else 0.
            confirmed=self.high_ring[(self.high_index-extra_delay)%3].copy()
            self.high_index+=1
            if confirmed[0]>.5:actor=confirmed
        relative=np.asarray(q,dtype=np.float32).copy()-self.c['default_q'].astype(np.float32)
        relative[12:]=0.
        values=[omega,gravity,self.command.numpy()[0],relative,dq,self.previous_action,actor]
        obs=np.concatenate([self.term(n,v) for n,v in zip(V11_OBS_ORDER,values)]).astype(np.float32)
        if obs.shape!=(63,) or not np.isfinite(obs).all():raise RuntimeError('Invalid 63D V11 observation')
        return obs


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
