"""Episode-denominated whole-terrain diagnostics for the V11 foundation task."""
from collections import deque
import torch


class TerrainEpisodeMetrics:
    """Completed episode windows by terrain type and terrain difficulty row.

    Stage rates below mean episode incidence (event happened at least once in
    that episode), not same-riser conversion. No rate is emitted without a
    completed-episode denominator.
    """
    REWARDS=("track_lin_vel_xy_exp","track_ang_vel_z_exp","landing_event",
        "clearance_progress","platform_exit_success","world_forward_progress",
        "descent_step_complete","descent_rear_follow_delay","descent_rear_roll_consistency",
        "transition_clearance","transition_rear_drag","transition_descent_pitch",
        "transition_rear_knee","joint_pos_limits","action_rate_l2","action_smooth_l2",
        "lin_vel_z_l2","ang_vel_xy_l2","flat_orientation_l2","hipy_joint_pos_penalty",
        "knee_joint_pos_penalty","joint_torques_l2","joint_acc_l2","contact_forces",
        "transition_rear_thigh","transition_descent_body","transition_first_tread_bypass",
        "high_platform_wall_impact","high_platform_wall_squeeze","high_platform_rear_transfer_stall",
        "high_platform_stable_recovery","high_platform_front_lift","high_platform_front_reach",
        "high_platform_rear_lift_progress","high_platform_rear_reach_progress")
    STAGES=("target_active","clearance","crossing","support","front_landing",
            "top_confirmed","descent_front_complete","descent_rear_complete")
    FAILURES=("illegal_contact","bad_orientation_2","front_riser_collision","stair_cross_step",
              "high_platform_bounds","high_platform_success")

    def __init__(self,env,window=64):
        self.window=window;self.num_envs=env.num_envs;self.device=env.device
        self.terrain_names=tuple(getattr(env.cfg.single_platform,'terrain_names_by_type',()))
        self.level_count=int(env.scene.terrain.cfg.terrain_generator.num_rows)
        self.buckets={};self.total={};self.pending={}
        self.excluded_partial_episodes=0
        self.live={key:torch.zeros(self.num_envs,device=self.device) for key in (
            'steps','cmd_vx','cmd_vy','cmd_wz','abs_vx_error','abs_vy_error','abs_wz_error',
            'episodes_with_target','episodes_with_clearance','episodes_with_crossing','episodes_with_support',
            'episodes_with_front_landing','episodes_with_top_confirmed','front_landing_events',
            'completed_risers','descent_front_steps','descent_rear_steps','descent_completion_events',
            'episodes_with_platform_front','episodes_with_platform_four','episodes_with_platform_recovered',
            'episodes_with_platform_success','platform_front_loss_events','platform_stage_0','platform_stage_1',
            'platform_stage_2','platform_stage_3','platform_stage_4')}
        self.live['episode_front_collision']=torch.zeros(self.num_envs,device=self.device)
        self.live['platform_stage_paid']=torch.zeros(self.num_envs,6,device=self.device)
        for key in self.POSTURE:self.live[key]=torch.zeros(self.num_envs,device=self.device)

    POSTURE=('restore_requested','restore_lt2_support','restore_nonlevel_support','restore_level_support',
        'restore_low_clearance','restore_bad_joint_pose','restore_pass_pose',
        'rear_constraint','rear_overreach','rear_pending','pitch_valid','pitch_excess',
        'hl_knee_valid','hr_knee_valid','hl_knee_outside','hr_knee_outside',
        'hl_knee_angle_sum','hr_knee_angle_sum')

    def reset(self,ids):
        for value in self.live.values():value[ids]=0

    def update(self,env,ids):
        if ids.numel()==0:return
        from .tasks.manager_based.locomotion.velocity.mdp.v11_continuous import v11_state
        state=v11_state(env);landing=state['landing'];descent=state['descent']
        command=env.command_manager.get_command('base_velocity')
        robot=env.scene['robot'];velocity=robot.data.root_lin_vel_b;omega=robot.data.root_ang_vel_b
        dt=float(env.step_dt)
        self.live['steps'][ids]+=1
        self.live['cmd_vx'][ids]+=command[ids,0];self.live['cmd_vy'][ids]+=command[ids,1];self.live['cmd_wz'][ids]+=command[ids,2]
        self.live['abs_vx_error'][ids]+=(velocity[ids,0]-command[ids,0]).abs()
        self.live['abs_vy_error'][ids]+=(velocity[ids,1]-command[ids,1]).abs()
        self.live['abs_wz_error'][ids]+=(omega[ids,2]-command[ids,2]).abs()
        target=landing['target_active']|descent['target_active']
        flags={
            'episodes_with_target':target,
            'episodes_with_clearance':landing['clearance'].any(1)&landing['target_active'],
            'episodes_with_crossing':landing['crossing'].any(1)&landing['target_active'],
            'episodes_with_support':landing['support'].any(1)&landing['target_active'],
            'episodes_with_front_landing':landing['landing_event'],
            'episodes_with_top_confirmed':landing['platform_exit_event'],
            'front_landing_events':landing['landing_event'].float(),
            'completed_risers':landing['landing_event'].float(),
            'descent_front_steps':descent['front_complete'],
            'descent_rear_steps':descent['rear_complete'],
            'descent_completion_events':descent['completion_event'].float(),
            'episode_front_collision':landing['front_collision_event'].float(),
        }
        for key,value in flags.items():self.live[key][ids]+=(value[ids].float() if value.dtype==torch.bool else value[ids])
        tr=getattr(env,'_v11_platform_transition',None)
        if tr is not None:
            cfg=env.cfg.v11_platform_transition
            requested=tr['latched']
            level=(tr['supported_count']>=3)&(tr['support_spread']<=cfg.level_tolerance_m)
            counts={'restore_requested':requested,
                'restore_lt2_support':requested&(tr['supported_count']<2),
                'restore_nonlevel_support':requested&(tr['supported_count']>=2)&~level,
                'restore_level_support':requested&level,
                'restore_low_clearance':requested&level&(tr['clearance']<cfg.min_clearance_m),
                'restore_bad_joint_pose':requested&level&(tr['exit_pose_cost']>=.1),
                'restore_pass_pose':requested&level&(tr['clearance']>=cfg.min_clearance_m)&(tr['exit_pose_cost']<.1),
                'rear_constraint':tr['rear_active'],
                'rear_overreach':tr['rear_active']&(tr['rear_reach'].amax(1)>cfg.rear_free_reach_m),
                'rear_pending':tr['pending_rear'],
                'pitch_valid':tr['rear_active']&tr['pitch_valid'],
                'pitch_excess':tr['rear_active']&tr['pitch_valid']&(tr['pitch_cost']>0)}
            for side,index in [('hl',0),('hr',1)]:
                valid=tr['knee_active']&tr['knee_valid'][:,index]
                angle=tr['knee_angle'][:,index]
                counts[side+'_knee_valid']=valid
                counts[side+'_knee_outside']=valid&((angle<cfg.rear_knee_min_deg)|(angle>cfg.rear_knee_max_deg))
                counts[side+'_knee_angle_sum']=torch.where(valid,angle,0.)
            for key,value in counts.items():self.live[key][ids]+=value[ids].float()
        platform=getattr(env,'_single_platform',None)
        if platform is not None:
            vals={'episodes_with_platform_front':platform['front'],
                  'episodes_with_platform_four':platform['top'],
                  'episodes_with_platform_recovered':platform['recovered'],
                  'episodes_with_platform_success':platform['success'],
                  'platform_front_loss_events':platform['front_lost'].float()}
            for key,value in vals.items():self.live[key][ids]+=value[ids].float()
            for j in range(6):self.live['platform_stage_paid'][ids,j]+=platform['events'][ids,j].float()

    def _bucket(self,name,level):
        return f'TerrainEpisodes/{name}/level_{int(level):02d}'

    def finish(self,env,ids):
        if ids.numel()==0:return
        terrain=env.scene.terrain;types=terrain.terrain_types[ids];levels=terrain.terrain_levels[ids]
        names=self.terrain_names
        if not names:
            raise RuntimeError('Terrain episode metrics require exact terrain-type name mapping')
        sums=env.reward_manager._episode_sums
        platform=getattr(env,'_single_platform',None)
        lengths=env.episode_length_buf[ids].float()
        columns={
            'terrain_type':types.float(),
            'terrain_level':levels.float(),
            'episode_length':lengths,
        }
        for name in self.FAILURES:
            columns['termination:'+name]=(env.termination_manager.get_term(name)[ids].float()
                if name in env.termination_manager.active_terms else torch.zeros_like(lengths))
        reward_names=tuple(name for name in self.REWARDS if name in sums)
        for name in reward_names:columns['reward:'+name]=sums[name][ids].detach().float()
        for key,value in self.live.items():
            if key=='platform_stage_paid':
                for stage in range(6):columns[f'live:platform_stage_{stage}']=value[ids,stage].detach().float()
            else:
                columns['live:'+key]=value[ids].detach().float()
        has_route_terminal=platform is not None and 'route_reward_paid' in platform
        if has_route_terminal:
            columns['route_terminal']=platform['success'][ids].float()
            columns['quality_seen']=platform['quality_success'][ids].float()

        column_names=tuple(columns)
        packed=torch.stack(tuple(columns[key] for key in column_names),dim=1).detach().cpu().tolist()
        column_index={key:index for index,key in enumerate(column_names)}
        for values in packed:
            name=names[int(values[column_index['terrain_type']])]
            row=int(values[column_index['terrain_level']]);record={}
            steps=max(float(values[column_index['live:steps']]),1.)
            episode_length=float(values[column_index['episode_length']])
            if abs(steps-episode_length)>.5:
                # RSL initial random episode lengths are partial episodes, not
                # fully observed durations. Do not fabricate their denominator.
                self.excluded_partial_episodes+=1
                continue
            for key in ('cmd_vx','cmd_vy','cmd_wz','abs_vx_error','abs_vy_error','abs_wz_error'):
                record[key]=float(values[column_index['live:'+key]]/steps)
            for key in ('episodes_with_target','episodes_with_clearance','episodes_with_crossing','episodes_with_support',
                'episodes_with_front_landing','episodes_with_top_confirmed','front_landing_events','completed_risers',
                'descent_front_steps','descent_rear_steps','descent_completion_events','episode_front_collision',
                'episodes_with_platform_front','episodes_with_platform_four','episodes_with_platform_recovered',
                'episodes_with_platform_success','platform_front_loss_events'):
                value=values[column_index['live:'+key]]
                record[key]=float(value>0) if key.startswith('episodes_with_') or key=='episode_front_collision' else float(value)
            for key in self.POSTURE:record[key]=float(values[column_index['live:'+key]])
            if name in ('single_high_platform','double_high_platform') and has_route_terminal:
                # Route completion is an end-of-episode net-distance outcome.
                # Do not count "crossed the line once, then retreated" as pass.
                record['episodes_with_platform_success']=float(values[column_index['route_terminal']])
                record['platform_quality_success_seen']=float(values[column_index['quality_seen']])
            record['observed_control_steps']=steps
            for k in range(6):record[f'platform_stage_{k}']=float(values[column_index[f'live:platform_stage_{k}']])
            record['episode_length_steps']=episode_length;record['episode_seconds']=float(episode_length*env.step_dt)
            for key in self.FAILURES:
                record['termination_'+key]=float(values[column_index['termination:'+key]])
            for key in reward_names:
                record['reward_'+key]=float(values[column_index['reward:'+key]])
            for bucket in (self._bucket(name,row),f'TerrainEpisodes/{name}/all_levels'):
                if bucket not in self.buckets:self.buckets[bucket]=deque(maxlen=self.window);self.total[bucket]=0
                self.buckets[bucket].append(record);self.total[bucket]+=1
        self.reset(ids)

    def scalars(self):
        result={'TerrainEpisodes/excluded_partial_episodes_total':float(self.excluded_partial_episodes)}
        for name in sorted(set(self.terrain_names)):
            for level in ['all_levels']+list(range(self.level_count)):
                bucket=f'TerrainEpisodes/{name}/'+(level if isinstance(level,str) else f'level_{level:02d}')
                rows=list(self.buckets.get(bucket,()))
                if not rows:continue  # absent rate is N/A, never fictitious zero success
                n=len(rows)
                result[f'{bucket}/completed_episodes_total']=float(self.total.get(bucket,0))
                result[f'{bucket}/window_episodes']=float(n)
                if name=='pyramid_stairs_inv':
                    flag='episodes_with_top_confirmed';label='v11_top_confirmed'
                elif name=='pyramid_stairs':
                    flag='descent_completion_events';label='at_least_one_completed_descent_step'
                elif name in ('single_high_platform','double_high_platform'):
                    flag='episodes_with_platform_success';label='platform_success'
                else:
                    flag=None
                if flag:
                    count=sum(x[flag]>0 for x in rows)
                    result[f'{bucket}/{label}_episodes']=float(count)
                    result[f'{bucket}/{label}_rate']=count/n
                if level!='all_levels':continue
                for key in ('episode_seconds','abs_vx_error','abs_vy_error','abs_wz_error'):
                    result[f'{bucket}/mean_{key}']=sum(x[key] for x in rows)/n
                for key in self.FAILURES:
                    if key.startswith('high_platform') and name not in ('single_high_platform','double_high_platform'):continue
                    result[f'{bucket}/termination_{key}_rate']=sum(x['termination_'+key] for x in rows)/n
                if name=='pyramid_stairs_inv':
                    for key in ('episodes_with_target','episodes_with_clearance','episodes_with_crossing','episodes_with_support','episodes_with_front_landing'):
                        result[f'{bucket}/{key}_rate']=sum(x[key] for x in rows)/n
                    result[f'{bucket}/mean_completed_risers']=sum(x['completed_risers'] for x in rows)/n
                elif name=='pyramid_stairs':
                    result[f'{bucket}/mean_completed_steps']=sum(x['descent_completion_events'] for x in rows)/n
                elif name in ('single_high_platform','double_high_platform'):
                    for key in ('episodes_with_platform_front','episodes_with_platform_four','episodes_with_platform_recovered'):
                        result[f'{bucket}/{key}_rate']=sum(x[key] for x in rows)/n
                    quality=[x['platform_quality_success_seen'] for x in rows if 'platform_quality_success_seen' in x]
                    if quality:result[f'{bucket}/platform_quality_success_seen_rate']=sum(quality)/len(quality)
                if name in ('pyramid_stairs','pyramid_stairs_inv'):
                    # Counts are accumulated over control samples, never ratios of averages.
                    for numerator,denominator in (
                        ('restore_lt2_support','restore_requested'),
                        ('restore_nonlevel_support','restore_requested'),
                        ('restore_low_clearance','restore_level_support'),
                        ('restore_bad_joint_pose','restore_level_support'),
                        ('restore_pass_pose','restore_level_support'),
                        ('rear_overreach','rear_constraint'),('rear_pending','observed_control_steps'),
                        ('pitch_excess','pitch_valid'),
                        ('hl_knee_outside','hl_knee_valid'),('hr_knee_outside','hr_knee_valid')):
                        count=sum(x[numerator] for x in rows);denom=sum(x[denominator] for x in rows)
                        result[f'{bucket}/diagnosis/{numerator}_samples']=count
                        result[f'{bucket}/diagnosis/{denominator}_samples']=denom
                        if denom:result[f'{bucket}/diagnosis/{numerator}_fraction']=count/denom
                    for side in ('hl','hr'):
                        denom=sum(x[side+'_knee_valid'] for x in rows)
                        if denom:result[f'{bucket}/diagnosis/{side}_knee_angle_deg']=sum(x[side+'_knee_angle_sum'] for x in rows)/denom
                for key in self.REWARDS:
                    values=[x['reward_'+key] for x in rows if 'reward_'+key in x]
                    if values:result[f'{bucket}/reward_return/{key}']=sum(values)/len(values)
        return result


StairEpisodeMetrics=TerrainEpisodeMetrics


class EpisodeMetricsLogger:
    def __init__(self,native,env):self.native,self.env=native,env
    def __getattr__(self,name):return getattr(self.native,name)
    def log(self,*args,**kwargs):
        result=self.native.log(*args,**kwargs)
        metrics=getattr(self.env,'_v11_stair_episode_metrics',None)
        if metrics is not None and self.native.writer is not None:
            iteration=kwargs.get('it',args[0] if args else None)
            if iteration is None:raise RuntimeError('Missing PPO iteration for episode metrics')
            for name,value in metrics.scalars().items():self.native.writer.add_scalar(name,value,iteration)
        return result
