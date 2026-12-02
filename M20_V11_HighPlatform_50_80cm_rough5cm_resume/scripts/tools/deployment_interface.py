"""Shared policy boundary for simulation and a future, separately validated SDK adapter.

No network transport or real-robot command sender is implemented here.
All quantities are in training joint coordinates; hardware conversion belongs
in a backend, never silently in the neural-network observation vector.
"""
from dataclasses import dataclass
from typing import Protocol
import numpy as np


@dataclass
class RobotSample:
    time_s: float
    omega_body: np.ndarray
    gravity_body: np.ndarray
    joint_pos: np.ndarray
    joint_vel: np.ndarray
    elevation_points_yaw: np.ndarray
    yaw: float

    def validate(self):
        for name,shape in [('omega_body',(3,)),('gravity_body',(3,)),('joint_pos',(16,)),('joint_vel',(16,))]:
            value=np.asarray(getattr(self,name))
            if value.shape!=shape or not np.isfinite(value).all():raise ValueError(f'Invalid {name}')
        if self.elevation_points_yaw.shape!=(21,15,3):raise ValueError('Expected 21x15 local elevation points')
        if not np.isfinite([self.time_s,self.yaw]).all():raise ValueError('Invalid time/yaw')


class ControlBackend(Protocol):
    def read_sample(self) -> RobotSample: ...
    def apply_action(self, action: np.ndarray): ...


def motor_targets(action,c):
    """Common policy-to-position/velocity conversion in trained joint coordinates."""
    value=np.asarray(action,dtype=np.float64)
    if value.shape!=(16,) or not np.isfinite(value).all():raise ValueError('Invalid action')
    value=np.clip(value,-c['action_clip'],c['action_clip'])*c['action_scale']
    q=c['default_q'].copy();q[:12]+=value[:12]
    dq=np.zeros(16);dq[12:]=value[12:]
    q[:12]=np.clip(q[:12],*c['position_clip']);dq[12:]=np.clip(dq[12:],*c['velocity_clip'])
    return q,dq


class MuJoCoBackend:
    def __init__(self,simulation):self.simulation=simulation
    def read_sample(self):return self.simulation.read_sample()
    def apply_action(self,action):return self.simulation.step(action)
