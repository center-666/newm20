"""One velocity-command distribution across pure and mixed terrains."""
from __future__ import annotations

import importlib
import torch

from spec import COMMAND_MIX
from command_geometry import wrap_angle,slew_velocity

old_commands = importlib.import_module("rl_training.tasks.manager_based.locomotion.velocity.mdp.commands")


class TrackingVelocityCommand(old_commands.UniformThresholdVelocityCommand):
    """Never replace lateral/yaw/reverse requests with forced stair-forward vx."""
    def __init__(self,cfg,env):
        super().__init__(cfg,env)
        self.desired_heading_w = self.robot.data.heading_w.clone()
        self.heading_initialized = torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)
        self.target_velocity = torch.zeros_like(self.vel_command_b)
        self.applied_velocity = torch.zeros_like(self.vel_command_b)
        self.command_yaw_acceleration = torch.zeros(self.num_envs,device=self.device)

    def reset(self,env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.heading_initialized[ids] = False
        self.applied_velocity[ids] = 0
        self.command_yaw_acceleration[ids] = 0
        return super().reset(env_ids)

    def _resample_command(self,env_ids):
        super()._resample_command(env_ids)
        ids = torch.arange(self.num_envs,device=self.device)[env_ids] if isinstance(env_ids,slice) else torch.as_tensor(env_ids,device=self.device,dtype=torch.long)
        random = torch.rand(ids.numel(),device=self.device)
        mode = torch.zeros_like(ids)
        lower = 0.0
        for index,(name,fraction) in enumerate(COMMAND_MIX.items()):
            mode[(random>=lower)&(random<lower+fraction)] = index
            lower += fraction
        vx = torch.empty_like(random).uniform_(0.15,0.55)
        vy = torch.empty_like(random).uniform_(0.15,0.45)
        wz = torch.empty_like(random).uniform_(0.25,0.80)
        sign_y = torch.where(torch.rand_like(random)<0.5,-1.0,1.0)
        sign_z = torch.where(torch.rand_like(random)<0.5,-1.0,1.0)
        sampled = torch.zeros((ids.numel(),3),device=self.device)
        sampled[:,0] = torch.where(mode==1,vx,torch.where(mode==2,-vx,0.0))
        sampled[:,1] = torch.where(mode==3,vy*sign_y,0.0)
        sampled[:,2] = torch.where(mode==4,wz*sign_z,0.0)
        combined = mode == 5
        sampled[combined,0] = vx[combined]*torch.where(torch.rand_like(vx[combined])<0.2,-1.0,1.0)
        sampled[combined,1] = vy[combined]*sign_y[combined]
        sampled[combined,2] = wz[combined]*sign_z[combined]
        self.target_velocity[ids] = sampled
        fresh = ~self.heading_initialized[ids]
        self.desired_heading_w[ids] = torch.where(fresh,self.robot.data.heading_w[ids],self.desired_heading_w[ids])
        self.heading_initialized[ids] = True
        self.vel_command_b[ids] = self.applied_velocity[ids]
        self.is_standing_env[ids] = mode == 0
        self.is_heading_env[ids] = False
        self.path_heading_w[ids] = self.robot.data.heading_w[ids]
        self.path_origin_w[ids] = self.robot.data.root_pos_w[ids,:2]
        self.path_heading_valid[ids] = True
        self._path_initialized[ids] = True

    def _update_command(self):
        # Slew the operator-like command. Never snap yaw at terrain boundaries
        # or reset its reference to an already-drifted head on resampling.
        dt = float(self._env.step_dt)
        previous = self.applied_velocity
        applied = slew_velocity(previous,self.target_velocity,dt)
        self.command_yaw_acceleration = (applied[:,2]-previous[:,2])/dt
        self.applied_velocity = applied
        self.vel_command_b[:] = applied
        self.desired_heading_w[:] = wrap_angle(self.desired_heading_w+applied[:,2]*dt)
        self.is_heading_env[:] = False
        self.is_standing_env[:] = False  # A stopping ramp remains an explicit command.
