"""Isaac runtime check and exact configuration delta audit; no long training."""
import argparse
from pathlib import Path
import json
from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--output', type=Path, required=True)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch
import gymnasium as gym
import rl_training.tasks
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.v11_continuous_env_cfg import DeeproboticsM20V11ContinuousEnvCfg
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.v11_platform_foundation_env_cfg import M20V11PlatformFoundationEnvCfg, M20V11PlatformFoundationPPORunnerCfg
from rl_training.tasks.manager_based.locomotion.velocity.config.wheeled.deeprobotics_m20.agents.rsl_rl_ppo_cfg import DeeproboticsM20V11ContinuousPPORunnerCfg
from rl_training.v11_platform_transition import transition_state


def changes(a,b,prefix=''):
    if isinstance(a,dict) and isinstance(b,dict):
        out=[]
        for key in sorted(set(a)|set(b)):
            p=f'{prefix}.{key}' if prefix else key
            if key not in a or key not in b:out.append(p)
            else:out += changes(a[key],b[key],p)
        return out
    return [] if repr(a)==repr(b) else [prefix]


env=None
try:
    baseline=DeeproboticsM20V11ContinuousEnvCfg().to_dict()
    cfg=M20V11PlatformFoundationEnvCfg()
    delta=changes(baseline,cfg.to_dict())
    assert not changes(baseline['observations']['critic'],cfg.to_dict()['observations']['critic']), 'Critic must exactly retain V11 observations'
    from rl_training.v11_b1_course_cfg import B1EntryCourseCfg
    stair_only=M20V11PlatformFoundationEnvCfg(single_platform=__import__('rl_training.v11_high_platform_cfg',fromlist=['SinglePlatformCfg']).SinglePlatformCfg(enabled=False),b1_entry_course=B1EntryCourseCfg(enabled=False))
    stair_delta=changes(baseline,stair_only.to_dict())
    allowed={'v11_platform_transition','v11_perception.enable_persistent_descent_rear_phase',
        'rewards.hipy_joint_pos_penalty.func','rewards.knee_joint_pos_penalty.func',
        'rewards.flat_orientation_l2.func','rewards.transition_clearance',
        'rewards.track_lin_vel_xy_exp.func','rewards.track_ang_vel_z_exp.func','rewards.world_forward_progress.func',
        'rewards.transition_rear_drag','rewards.transition_descent_pitch',
        'rewards.transition_rear_knee','v11_perception.min_step_height','v11_perception.max_step_height',
        'rewards.transition_rear_thigh','rewards.transition_recovery_rear_posture','rewards.transition_top_front_hold',
        'rewards.transition_descent_body','rewards.transition_descent_leg_compaction',
        'scene.terrain.terrain_generator.sub_terrains.pyramid_stairs.step_height_range',
        'scene.terrain.terrain_generator.sub_terrains.pyramid_stairs_inv.step_height_range',
        'events.reset_v11_platform_transition'}
    allowed.update({'v11_perception.soft_alternation','v11_perception.soft_alternation_curriculum_gate',
                    'v11_perception.stair_entry_geometry_guard',
                    'v11_perception.terrain_identity_tracking',
                    'v11_perception.require_first_l1_before_next_edge',
                    'v11_perception.strict_stair_step_order','rewards.transition_stair_skip',
                    'rewards.transition_front_pair_liftoff',
                    'rewards.transition_front_swing_order','rewards.stride_over_two',
        'rewards.transition_ascent_first_tread_transfer',
                    'rewards.transition_first_tread_bypass',
                    'rewards.transition_b1_placement','rewards.transition_b1_load',
                    'rewards.transition_first_swing_b2',
                    'rewards.first_swing_height','rewards.first_swing_landing',
                    'rewards.transition_rear_swing',
                    'rewards.transition_descent_four_support',
                    'v11_perception.enable_stair_credit_repair',
                    'rewards.first_lead_l1','rewards.landing_event.func','rewards.landing_event.weight'})
    allowed.add('single_platform')
    allowed.add('b1_entry_course')
    assert set(stair_delta)==allowed,stair_delta
    assert not changes(stair_only.commands.base_velocity.to_dict()['ranges'],cfg.commands.base_velocity.to_dict()['ranges'])
    names=cfg.single_platform.terrain_names_by_type
    assert len(names)==100
    assert {name:names.count(name) for name in set(names)}=={
        'flat':10,'pyramid_stairs':15,'pyramid_stairs_inv':23,
        'b1_entry_50cm':2,'b1_entry_40cm':2,'b1_entry_30cm':2,'boxes':10,
        'random_rough':10,'hf_pyramid_slope':6,'hf_pyramid_slope_inv':6,'single_high_platform':12,'double_high_platform':2}
    assert all(names[i] in ('pyramid_stairs','pyramid_stairs_inv') or names[i].startswith('b1_entry_') for i in cfg.v11_perception.stair_terrain_type_ids)
    assert all(names[i]=='pyramid_stairs_inv' or names[i].startswith('b1_entry_') for i in cfg.v11_perception.ascending_stair_terrain_type_ids)
    assert all(names[i] in ('hf_pyramid_slope','hf_pyramid_slope_inv')
               for i in cfg.v11_perception.incline_terrain_type_ids)
    for name in vars(stair_only.rewards):
        old=getattr(stair_only.rewards,name);new=getattr(cfg.rewards,name)
        if hasattr(old,'weight'):
            assert old.weight==new.weight and not changes(old.params,new.params),name
    assert not changes(baseline,DeeproboticsM20V11ContinuousEnvCfg().to_dict()),'Original task mutated'
    agent=M20V11PlatformFoundationPPORunnerCfg()
    assert agent.save_interval==200
    assert changes(DeeproboticsM20V11ContinuousPPORunnerCfg().to_dict(),agent.to_dict())==['class_name','experiment_name','pretrained_v11_checkpoint','save_interval']
    assert cfg.terminations.high_platform_success is None
    # Test-only resource settings. Original terrain distribution remains intact.
    cfg.scene.num_envs=16
    cfg.seed=42
    cfg.sim.device=args.device
    cfg.scene.terrain.visual_material=None
    cfg.scene.sky_light.spawn.texture_file=None
    cfg.commands.base_velocity.debug_vis=False
    env=gym.make('M20-HighPlatform-V11-Foundation-v0',cfg=cfg).unwrapped
    obs,_=env.reset()
    from rl_training import v11_high_platform as hp
    assert hp.mask(env).any(),'Platform must be available from the first reset'
    hp.route_state(env)['unlocked']=True  # smoke-only override for branch coverage
    obs,_=env.reset()
    assert hp.mask(env).any(),'Smoke must contain platform environments'
    for _ in range(32):
        obs,reward,terminated,truncated,info=env.step(torch.zeros(16,16,device=env.device))
        assert obs['policy'].shape==(16,63)
        assert obs['critic'].shape==(16,568)
        assert torch.isfinite(obs['policy']).all() and torch.isfinite(obs['critic']).all()
        assert torch.isfinite(reward).all()
    state=transition_state(env)
    high=hp.mask(env)
    command=env.command_manager.get_command('base_velocity')[high]
    lo,hi=cfg.single_platform.forward_command_range_mps
    assert ((command[:,0]>=lo)&(command[:,0]<=hi)).all()
    assert (command[:,1:]==0).all()
    assert any(k.startswith('HighPlatform/') for k in info['log'])
    ps=hp.state(env)
    assert (ps['height'][high]>=cfg.single_platform.height_levels[0]).all()
    assert (ps['height'][high]<=cfg.single_platform.height_levels[cfg.single_platform.max_init_platform_level]).all()
    coverage=[]
    high_ids=high.nonzero(as_tuple=False).flatten()
    for level,expected in enumerate(cfg.single_platform.height_levels):
        hp.route_state(env)['levels'][high_ids]=level
        ps['frontier']=level
        env._reset_idx(high_ids)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(env.step_dt)
        for _ in range(8):
            obs,reward,_,_,info=env.step(torch.zeros(16,16,device=env.device))
        current=hp.state(env)
        assert torch.allclose(current['height'][high],torch.full_like(current['height'][high],expected))
        features=obs['policy'][high,57:63]
        assert (features[:,0]>.5).all(),(expected,features)
        assert torch.allclose(features[:,1],torch.full_like(features[:,1],expected),atol=.003),(expected,features)
        assert features[:,3:].abs().max()==0
        assert (current['root'][high,0]<env.cfg.single_platform.approach_distance).all()
        coverage.append(dict(height=expected,actor_6d=features.detach().cpu().tolist()))
    hp.route_state(env)['levels'].zero_()
    ps['frontier']=0
    env.reset()
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from rl_training.v11_high_platform_cfg import V11MixedPlatformRunner
    wrapped=RslRlVecEnvWrapper(env,clip_actions=agent.clip_actions)
    runner=V11MixedPlatformRunner(wrapped,agent.to_dict(),log_dir=str(args.output.parent/'ppo_smoke'),device=args.device)
    runner.learn(num_learning_iterations=1,init_at_random_ep_len=False)
    runner.save(str(args.output.parent/'smoke.pt'))
    runner.load(str(args.output.parent/'smoke.pt'))
    assert 'Transition/descent/edge_armed_fraction' in info['log'],list(info['log'])
    metric_names=sorted(k for k in info['log'] if k.startswith('Transition/'))
    # knee_valid now means geometry AND loaded stance. Check geometry separately
    # rather than requiring every wheel to be in contact on every terrain.
    from rl_training.v11_platform_transition import knee_geometry_cost
    robot=env.scene['robot']
    _,_,geometry_valid=knee_geometry_cost(robot.data.body_pos_w[:,state['hips']],
        robot.data.body_pos_w[:,state['knees']],robot.data.body_pos_w[:,state['wheel_ids'][2:]],80.,140.,20.)
    assert geometry_valid.all(), 'Body pivot geometry must be finite and non-degenerate'
    assert torch.isfinite(state['knee_angle']).all()
    assert torch.isfinite(state['descent_body_cost']).all() and torch.isfinite(state['descent_compaction_cost']).all()
    if 'four_support_cost' in state:
        assert torch.isfinite(state['four_support_cost']).all()
        assert torch.isfinite(state['four_support_active'].float()).all()
    knee_angles=state['knee_angle'].mean(0).tolist()
    ids=torch.tensor([0,3],device=env.device)
    with torch.inference_mode():env._reset_idx(ids)
    assert not state['latched'][ids].any()
    assert not state['descent_seen'][ids].any()
    result=dict(status='PASS',config_delta=delta,ppo_delta=['class_name','experiment_name','pretrained_v11_checkpoint','save_interval'],actor_dim=63,
                critic_dim=obs['critic'].shape[-1],envs=16,steps=32,
                metrics=metric_names,
                rear_knee_mean_deg=knee_angles,
                high_platform_envs=int(high.sum()),ppo_updates=1,checkpoint_reload=True,
                height_coverage=coverage,
                limitation='Execution/ABI test only, not learned transition performance.')
    args.output.write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
except BaseException:
    import traceback
    traceback.print_exc()
    import sys
    sys.stderr.flush()
    raise
finally:
    if env is not None:env.close()
    app.close()
