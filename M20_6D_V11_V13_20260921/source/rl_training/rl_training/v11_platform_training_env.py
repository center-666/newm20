"""Publish transition diagnostics after Isaac's reset logging clears extras."""
from isaaclab.envs import ManagerBasedRLEnv


class V11PlatformTrainingEnv(ManagerBasedRLEnv):
    def _stair_metrics(self):
        from .v11_stair_episode_metrics import TerrainEpisodeMetrics
        value=getattr(self,'_v11_stair_episode_metrics',None)
        if value is None:
            value=TerrainEpisodeMetrics(self)
            self._v11_stair_episode_metrics=value
        return value

    def _reset_idx(self,env_ids):
        ids=env_ids.to(device=self.device,dtype=__import__('torch').long)
        metrics=self._stair_metrics()
        done=(self.termination_manager.terminated[ids]|self.termination_manager.time_outs[ids])
        completed=ids[done&(self.episode_length_buf[ids]>0)]
        if completed.numel():
            from . import v11_b1_course as course
            course.update(self,completed)
            metrics.update(self,completed)
            metrics.finish(self,completed)
        reset_only=ids[~done]
        if reset_only.numel():metrics.reset(reset_only)
        super()._reset_idx(env_ids)

    def step(self, action):
        output = super().step(action)
        import torch
        terminated,truncated=output[2],output[3]
        alive=(~(terminated|truncated)).nonzero(as_tuple=False).flatten()
        metrics=self._stair_metrics()
        from . import v11_b1_course as course
        course.update(self,alive)
        if alive.numel():metrics.update(self,alive)
        output[-1].setdefault('log',{}).update(course.metrics(self))
        state = getattr(self, '_v11_platform_transition', None)
        if state is not None:
            # Metrics describe the reward transition preceding any auto-reset.
            output[-1].setdefault('log', {}).update(state.get('metrics', {}))
        platform=getattr(self,'_single_platform',None)
        if platform is not None:
            output[-1].setdefault('log',{}).update(platform.get('metrics',{}))
        if not getattr(self.cfg.single_platform,'detailed_motion_metrics',True):
            # Keep reward/loss/termination logs. Hide redundant per-control-step
            # motion ratios; completed-episode Quality metrics are authoritative.
            keep=('HighPlatform/gate/', 'HighPlatform/style/rear_ground_',
                  'HighPlatform/style/front_transfer_pitch_', 'HighPlatform/style/deck_direction_cost',
                  'Transition/ascent/linear_credit_scale',
                  'Transition/ascent/progress_credit_scale',
                  'Transition/ascent/b1_settlement_',
                  'Transition/descent/edge_armed_fraction')
            log=output[-1].setdefault('log',{})
            for key in tuple(log):
                if key.startswith(('HighPlatform/','Transition/')) and not key.startswith(keep):
                    del log[key]
        # Episode counts/rates are emitted once per PPO iteration by the runner,
        # not averaged over rollout steps by Isaac's generic extras logger.
        output[-1]['log'].pop('Episode_Reward/stair_episode_metrics_recorder',None)
        return output
