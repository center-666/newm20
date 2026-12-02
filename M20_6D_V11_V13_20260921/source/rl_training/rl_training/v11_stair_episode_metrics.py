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
        "transition_b1_placement","transition_b1_load","transition_first_swing_b2","first_swing_height","first_swing_landing",
        "transition_rear_swing","transition_descent_four_support",
        "high_platform_wall_impact","high_platform_wall_squeeze","high_platform_rear_transfer_stall",
        "high_platform_stable_recovery","high_platform_front_lift","high_platform_front_reach",
        "high_platform_rear_lift_progress","high_platform_rear_reach_progress")
    STAGES=("target_active","clearance","crossing","support","front_landing",
            "top_confirmed","descent_front_complete","descent_rear_complete")
    FAILURES=("illegal_contact","bad_orientation_2","front_riser_collision","stair_cross_step",
              "high_platform_bounds","high_platform_success")

    def __init__(self,env,window=64):
        self.window=window;self.num_envs=env.num_envs;self.device=env.device
        self.detailed=bool(getattr(env.cfg.single_platform,'detailed_motion_metrics',True))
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
        for key in self.QUALITY:self.live[key]=torch.zeros(self.num_envs,device=self.device)

    QUALITY=('ascent_attempt','first_tread_hit','first_tread_bypass','first_outcome_known',
        'course_chain_seen','course_premature_B2','course_speed_qualified',
        'first_swing_seen','first_swing_B1','first_swing_B2_or_higher','first_swing_B2_exact',
        'first_swing_B3plus','first_swing_return',
        'second_B1','second_B2','later_lifts','repeat_lifts','later_landings','over_two',
        'follower_lift_episode','follower_landing','follower_other','owner_repeat_episode',
        'down_samples','down_pose_valid','down_pose_pass','down_low_body','down_thigh_tucked',
        'down_unloaded_samples','down_unloaded_bad',
        'down_support_samples','down_four_support','down_four_support_confirmed','down_support_shape',
        'hp_first_seen','hp_first_clean','hp_wall_events','hp_wall_seen','hp_four_seen',
        'hp_clean_seen','hp_post_samples','hp_post_good','hp_post_vx_error','hp_stable_seen',
        'hp_stability_relapse','hp_clean_stable_seen')
    QUALITY=QUALITY+tuple(f'ledge{i}_{key}' for i in (0,1) for key in
        ('hp_first_seen','hp_first_clean','hp_four_seen','hp_clean_seen','hp_stable_seen','hp_clean_stable_seen'))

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
        def add(key,value):self.live[key][ids]+=value[ids].float()
        def seen(key,value):self.live[key][ids]=torch.maximum(self.live[key][ids],value[ids].float())
        zero=torch.zeros(self.num_envs,device=self.device,dtype=torch.bool)
        bypass=landing.get('entry_bypass_paid',zero)
        hit=landing.get('first_completion_event',zero)&~bypass
        terrain_types=env.scene.terrain.terrain_types
        ascending_ids=torch.as_tensor(env.cfg.v11_perception.ascending_stair_terrain_type_ids,
            device=env.device,dtype=terrain_types.dtype)
        ascending=(terrain_types[:,None]==ascending_ids[None,:]).any(1)
        attempt=ascending&(command[:,0]>float(env.cfg.v11_perception.forward_command_threshold))
        seen('ascent_attempt',attempt)
        seen('first_tread_hit',hit);seen('first_tread_bypass',bypass)
        seen('first_outcome_known',hit|bypass)
        course=getattr(env,'_b1_entry_course',None)
        if course is not None:
            c=env.cfg.b1_entry_course;den=course['chain_samples'].clamp_min(1)
            chain=course['reserved']&course['B1']&course['B2']&~course['premature_B2']
            moving=(course['chain_samples']*env.step_dt>=c.min_tracking_seconds)
            moving &= (course['chain_error']/den<=c.speed_error_mps)&(course['chain_ratio']/den>=c.speed_ratio_min)
            seen('course_chain_seen',chain)
            seen('course_premature_B2',course['reserved']&course['premature_B2'])
            seen('course_speed_qualified',chain&moving)
        fs=getattr(env,'_v11_first_swing',None)
        if fs is not None:
            stride=getattr(env,'_v11_stride',None)
            if stride is not None:
                outcomes=(('first_swing_seen',fs['started']),
                    ('first_swing_B1',stride['owner_B1_seen']),
                    ('first_swing_B2_exact',stride['owner_B2_seen']),
                    ('first_swing_B3plus',stride['owner_B3plus_seen']),
                    ('first_swing_return',stride['owner_ground_seen']))
            else:
                outcomes=(('first_swing_seen',fs['started']),('first_swing_B1',fs['b1_event']),
                    ('first_swing_B2_or_higher',fs['b2_event']),('first_swing_return',fs['return_event']))
            for key,value in outcomes:
                seen(key,value&ascending)
        stride = getattr(env, '_v11_stride', None)
        if stride is not None:
            seen('second_B1', stride['second_tread'] == 1)
            seen('second_B2', stride['second_tread'] == 2)
            seen('follower_lift_episode', stride['follower_lift_seen'])
            seen('follower_landing', stride['follower_landing_seen'])
            seen('follower_other', stride['follower_other_seen'])
            seen('owner_repeat_episode', stride['repeat'])
            add('later_lifts', (stride['lift'].sum(1) == 1) & (stride['number'] > 1))
            add('repeat_lifts', stride['repeat'])
            add('later_landings', stride['later_landings'])
            add('over_two', stride['over_two_count'])
        tr=getattr(env,'_v11_platform_transition',None)
        if tr is not None:
            cfg=env.cfg.v11_platform_transition
            if 'four_support_active' in tr:
                for k,v in (('down_support_samples',tr['four_support_active']),
                            ('down_four_support',tr['four_support_valid']),
                            ('down_four_support_confirmed',tr['four_support_confirmed']),
                            ('down_support_shape',tr['four_support_shape'])):
                    add(k,v)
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
            if 'descent_body_valid' in tr:
                # resume8000 has no unified descent_phase. Diagnose its own
                # rear-active envelope without modifying that reward state.
                phase=tr.get('descent_phase')
                active=tr['rear_active'] if phase is None else ((phase==1)|(phase==2))
                valid=active&tr['descent_body_valid']&tr['pitch_valid']&tr['thigh_valid'].any(1)&tr['knee_valid'].any(1)
                tucked=((tr['thigh_cost']>0)&tr['thigh_valid']).any(1)
                low=tr['descent_body_cost']>0
                passed=valid&~tucked&~low&(tr['knee_cost']==0)&(tr['pitch_cost']==0)
                if 'follow_pending' in tr:
                    unloaded=active & tr['follow_pending'].any(1) & (tr['follow_age']>0).any(1)
                    add('down_unloaded_samples',unloaded)
                    add('down_unloaded_bad',unloaded & (tr['rear_swing_cost']>0))
                    passed &= tr['rear_swing_cost']==0
                for k,v in (('down_samples',active),('down_pose_valid',valid),('down_pose_pass',passed),
                            ('down_low_body',low&valid),('down_thigh_tucked',tucked&valid)):add(k,v)
        platform=getattr(env,'_single_platform',None)
        if platform is not None:
            vals={'episodes_with_platform_front':platform['front'],
                  'episodes_with_platform_four':platform['top'],
                  'episodes_with_platform_recovered':platform['recovered'],
                  'episodes_with_platform_success':platform['success'],
                  'platform_front_loss_events':platform['front_lost'].float()}
            for key,value in vals.items():self.live[key][ids]+=value[ids].float()
            for j in range(6):self.live['platform_stage_paid'][ids,j]+=platform['events'][ids,j].float()
            if 'first_front_seen' in platform:
                for k,v in (('hp_first_seen',platform['first_front_seen']),('hp_first_clean',platform['first_front_clean']),
                            ('hp_wall_seen',platform['wall_seen']),('hp_four_seen',platform['top']),
                            ('hp_clean_seen',platform['wheel_clean_top_now']),('hp_stable_seen',platform['stable_paid']),
                            ('hp_stability_relapse',platform['stable_paid']&~platform['good_pose']),
                            ('hp_clean_stable_seen',platform['wheel_clean_top_now']&platform['stable_paid']&platform['good_pose'])):
                    seen(k,v&platform['mask'])
                add('hp_wall_events',platform['wall_impact']&platform['mask'])
                post=platform['top']&platform['mask']
                add('hp_post_samples',post);add('hp_post_good',post&platform['good_pose'])
                add('hp_post_vx_error',torch.where(post,(velocity[:,0]-command[:,0]).abs(),0.))
                for i in (0,1):
                    at=(platform['ledge_index']==i)&platform['mask']
                    for k,v in (('hp_first_seen',platform['first_front_seen']),('hp_first_clean',platform['first_front_clean']),
                            ('hp_four_seen',platform['top']),('hp_clean_seen',platform['wheel_clean_top_now']),
                            ('hp_stable_seen',platform['stable_paid']),
                            ('hp_clean_stable_seen',platform['wheel_clean_top_now']&platform['stable_paid']&platform['good_pose'])):
                        seen(f'ledge{i}_{k}',v&at)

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
            for key in self.QUALITY:record[key]=float(values[column_index['live:'+key]])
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
                # Completed-episode denominators only. Unknown entry outcomes
                # reduce coverage; they are never silently counted as hits.
                def total(key):return sum(x.get(key,0.) for x in rows)
                def ratio(label,num,den):
                    count=total(den)
                    if count:result[f'{bucket}/quality/{label}']=total(num)/count
                if name=='pyramid_stairs_inv' or name.startswith('b1_entry_'):
                    result[f'{bucket}/quality/entry_attempts']=total('ascent_attempt')
                    ratio('first_tread_hit_per_attempt','first_tread_hit','ascent_attempt')
                    ratio('first_tread_hit_given_known','first_tread_hit','first_outcome_known')
                    ratio('first_outcome_coverage','first_outcome_known','ascent_attempt')
                    ratio('first_tread_bypass_per_attempt','first_tread_bypass','ascent_attempt')
                    ratio('first_swing_detection_coverage','first_swing_seen','ascent_attempt')
                    ratio('first_swing_B1_support_rate','first_swing_B1','first_swing_seen')
                    ratio('first_swing_B2_or_higher_support_rate','first_swing_B2_or_higher','first_swing_seen')
                    ratio('first_swing_exact_B2_support_rate','first_swing_B2_exact','first_swing_seen')
                    ratio('first_swing_B3plus_support_rate','first_swing_B3plus','first_swing_seen')
                    ratio('first_swing_return_rate','first_swing_return','first_swing_seen')
                    if total('first_swing_seen'):
                        result[f'{bucket}/quality/first_B1_episodes'] = total('first_swing_B1')
                        ratio('first_swing_B1_per_attempt','first_swing_B1','ascent_attempt')
                        ratio('opposite_B1_given_first_B1','second_B1','first_swing_B1')
                        ratio('follower_takeoff_given_first_B1','follower_lift_episode','first_swing_B1')
                        ratio('follower_landing_given_takeoff','follower_landing','follower_lift_episode')
                        ratio('opposite_B1_given_first_B1','second_B1','first_swing_B1')
                        ratio('opposite_B2_given_first_B1','second_B2','first_swing_B1')
                        ratio('other_follower_landing_given_takeoff','follower_other','follower_lift_episode')
                        ratio('owner_repeat_episode_rate','owner_repeat_episode','first_swing_B1')
                        ratio('repeat_per_single_followup_lift','repeat_lifts','later_lifts')
                        ratio('over_two_per_followup_landing','over_two','later_landings')
                    if name.startswith('b1_entry_'):
                        ratio('B1_then_B2_rate','course_chain_seen','ascent_attempt')
                        ratio('premature_B2_rate','course_premature_B2','ascent_attempt')
                        ratio('B1_then_B2_with_speed_rate','course_speed_qualified','ascent_attempt')
                elif name=='pyramid_stairs':
                    result[f'{bucket}/quality/descent_samples']=total('down_samples')
                    ratio('pose_evidence_coverage','down_pose_valid','down_samples')
                    ratio('pose_envelope_pass_fraction','down_pose_pass','down_pose_valid')
                    ratio('low_body_fraction','down_low_body','down_pose_valid')
                    ratio('rear_thigh_tucked_fraction','down_thigh_tucked','down_pose_valid')
                    ratio('unloaded_follow_coverage','down_unloaded_samples','down_samples')
                    ratio('unloaded_follow_bad_fraction','down_unloaded_bad','down_unloaded_samples')
                    ratio('four_wheel_support_fraction','down_four_support','down_support_samples')
                    ratio('confirmed_four_wheel_support_fraction','down_four_support_confirmed','down_support_samples')
                    ratio('quadruped_footprint_valid_fraction','down_support_shape','down_support_samples')
                elif name=='single_high_platform':
                    # Double ledges need per-ledge denominators, not OR across
                    # two obstacles. Do not publish misleading clean rates.
                    for label,key in (('first_front_support_rate','hp_first_seen'),('four_support_rate','hp_four_seen'),
                            ('wheel_clean_ascent_proxy_rate','hp_clean_seen'),('stable_recovery_rate','hp_stable_seen'),
                            ('wheel_clean_and_stable_proxy_rate','hp_clean_stable_seen'),('wall_contact_episode_rate','hp_wall_seen')):
                        result[f'{bucket}/quality/{label}']=total(key)/n
                    ratio('first_front_clean_proxy_given_support','hp_first_clean','hp_first_seen')
                    ratio('post_top_pose_pass_fraction','hp_post_good','hp_post_samples')
                    ratio('post_top_vx_mae_mps','hp_post_vx_error','hp_post_samples')
                    ratio('pose_relapse_given_stable','hp_stability_relapse','hp_stable_seen')
                    result[f'{bucket}/quality/wall_impact_events_per_episode']=total('hp_wall_events')/n
                elif name=='double_high_platform':
                    for label,key in (('four_support','hp_four_seen'),('wheel_clean_ascent_proxy','hp_clean_seen'),
                                      ('stable_recovery','hp_stable_seen'),('wheel_clean_and_stable_proxy','hp_clean_stable_seen')):
                        both=sum(x.get('ledge0_'+key,0)>0 and x.get('ledge1_'+key,0)>0 for x in rows)
                        result[f'{bucket}/quality/both_ledges_{label}_rate']=both/n
                    for i in (0,1):
                        den=total(f'ledge{i}_hp_first_seen')
                        result[f'{bucket}/quality/ledge{i}_front_supported_episodes']=den
                        if den:result[f'{bucket}/quality/ledge{i}_first_front_clean_proxy_given_support']=total(f'ledge{i}_hp_first_clean')/den
                if name=='pyramid_stairs_inv' or name.startswith('b1_entry_'):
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
                if name=='pyramid_stairs_inv' or name.startswith('b1_entry_'):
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
                if name in ('pyramid_stairs','pyramid_stairs_inv') or name.startswith('b1_entry_'):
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
        if not self.detailed:
            result={k:v for k,v in result.items() if '/quality/' in k or k.endswith((
                '/window_episodes','/platform_success_rate','/v11_top_confirmed_rate',
                '/at_least_one_completed_descent_step_rate','/mean_episode_seconds','/mean_abs_vx_error'))
                or k=='TerrainEpisodes/excluded_partial_episodes_total'}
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
