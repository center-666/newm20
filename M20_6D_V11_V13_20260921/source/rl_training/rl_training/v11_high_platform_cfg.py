"""Add one high-platform terrain to V11 with explicit, auditable local branches."""
import inspect
import math
from isaaclab.utils import configclass
from isaaclab.terrains import SubTerrainBaseCfg
from isaaclab.managers import RewardTermCfg as RewTerm, TerminationTermCfg as DoneTerm, ObservationTermCfg as ObsTerm
from . import v11_high_platform as hp
from .v11_high_platform_core import platform_mesh,HEIGHTS


@configclass
class SinglePlatformTerrainCfg(SubTerrainBaseCfg):
    function=platform_mesh
    face_x: float=3.
    approach_distance: float=1.00
    height_levels: tuple=HEIGHTS
    curriculum_rows: int=0
    second_face_gap: float=0.
    second_height_cap: float=.35


@configclass
class SinglePlatformCfg:
    double_platform_columns: int=2  # Two of fourteen platform columns, not extra environments.
    double_platform_face_gap: float=3.5
    double_platform_second_height_cap: float=.35
    double_platform_first_column: int=98
    double_platform_goal_distance: float=5.3
    enabled: bool=True
    start_immediately: bool=True
    max_init_platform_level: int=5  # 25--50 cm on 11 levels; independent of weights initialization
    distance_up_tile_fraction: float=.5
    tracking_sigma: float=.25
    terrain_names_by_type: tuple=()
    first_column: int=20
    terrain_fraction: float=.14
    tile_length: float=8.
    face_x: float=3.
    approach_distance: float=1.00
    height_levels: tuple=HEIGHTS
    perception_min_height_m: float=.248
    perception_max_height_m: float=.752
    perception_max_distance_m: float=1.5
    forward_command_range_mps: tuple=(.50,1.00)
    route_progress_weight: float=2.
    # Platform routes run along world +X; bounded continuous yaw cost only.
    heading_weight: float=-.5
    heading_scale_rad: float=.50
    heading_free_angle_rad: float=.10
    rear_ground_reach_m: float=.15
    rear_ground_reach_scale_m: float=.10
    rear_ground_reach_weight: float=-.5
    front_transfer_pitch_target_rad: float=-.25
    front_transfer_pitch_scale_rad: float=.20
    front_transfer_pitch_weight: float=.25
    deck_direction_lateral_free_m: float=.10
    deck_direction_lateral_scale_m: float=.35
    deck_direction_yaw_free_rad_s: float=.15
    deck_direction_yaw_scale_rad_s: float=.50
    deck_direction_weight: float=-.5
    lift_clearance_m: float=.04
    front_support_confirmation_s: float=.06
    support_force_n: float=15.
    support_height_tolerance_m: float=.055
    front_lift_potential_weight: float=.5
    front_reach_potential_weight: float=.5
    front_edge_clear_weight: float=1.
    front_top_support_weight: float=2.
    rear_top_support_weight: float=1.5
    rear_lift_progress_weight: float=.5
    rear_reach_progress_weight: float=.5
    stage_reward_weights: tuple=(0.,0.,0.,0.,0.,2.)
    stage_reward_weight: float=1.
    success_reward_weight: float=12.
    failure_settlement_weight: float=1.
    failure_penalty: float=1.
    recovery_penalty_weight: float=-2.
    support_loss_penalty_weight: float=-.5
    potential_gamma: float=.99
    sim2sim_extra_delay_steps: int=0  # Exported deployment contract; native perception has confirmation only.
    wall_impact_weight: float=-.75
    wall_squeeze_weight: float=-1.5
    wall_force_threshold_n: float=40.
    wall_approach_speed_mps: float=.15
    stable_recovery_weight: float=2.5
    rear_transfer_stall_weight: float=-.5
    # B-only experiment: independently disable this term for equal-budget A0.
    transfer_height_enabled: bool=True
    transfer_height_weight: float=-.5
    transfer_single_front_min_m: float=.35
    transfer_double_front_min_m: float=.38
    transfer_height_scale_m: float=.10
    transfer_height_ramp_s: float=.15
    transfer_diagnostic_interval_steps: int=250
    detailed_motion_metrics: bool=False
    platform_gate_mean_level: float=4.0


def install(cfg):
    terrain=cfg.scene.terrain.terrain_generator
    hp_cfg=cfg.single_platform
    if hp_cfg.heading_weight > 0 or hp_cfg.heading_scale_rad <= 0 or hp_cfg.heading_free_angle_rad < 0:
        raise ValueError('Invalid platform heading configuration')
    if not (hp_cfg.rear_ground_reach_m >= 0 and hp_cfg.rear_ground_reach_scale_m > 0
            and hp_cfg.rear_ground_reach_weight <= 0 and abs(hp_cfg.front_transfer_pitch_target_rad) < 1.57
            and hp_cfg.front_transfer_pitch_scale_rad > 0 and hp_cfg.front_transfer_pitch_weight >= 0
            and hp_cfg.deck_direction_lateral_free_m >= 0 and hp_cfg.deck_direction_lateral_scale_m > 0
            and hp_cfg.deck_direction_yaw_free_rad_s >= 0 and hp_cfg.deck_direction_yaw_scale_rad_s > 0
            and hp_cfg.deck_direction_weight <= 0):
        raise ValueError('Invalid high-platform rear support, pitch, or deck direction configuration')
    if not (0 < hp_cfg.transfer_single_front_min_m <= hp_cfg.transfer_double_front_min_m
            and hp_cfg.transfer_height_scale_m > 0 and hp_cfg.transfer_height_ramp_s > 0
            and hp_cfg.transfer_height_weight <= 0 and hp_cfg.transfer_diagnostic_interval_steps > 0):
        raise ValueError('Invalid B-experiment transfer-height configuration')
    if not 0<=hp_cfg.max_init_platform_level<len(hp_cfg.height_levels):
        raise ValueError('Initial high-platform level is outside the height table')
    lo,hi=hp_cfg.forward_command_range_mps
    if not 0<lo<=hi or hp_cfg.tracking_sigma<=0:
        raise ValueError('High-platform speeds and tracking_sigma must be positive')
    gate=float(terrain.size[0])*hp_cfg.distance_up_tile_fraction
    end=float(terrain.size[0])-hp_cfg.face_x+hp_cfg.approach_distance-.3
    if not hp_cfg.approach_distance<gate<end:
        raise ValueError('Distance promotion must be beyond the ledge and inside the exit boundary')
    # All sub-terrains share one row dimension. Eleven distinct platform
    # levels therefore require at least eleven rows in the common generator.
    terrain.num_rows=max(int(terrain.num_rows),len(cfg.single_platform.height_levels))
    # One hundred discrete columns represent requested percentages exactly.
    counts={'flat':10,'pyramid_stairs':15,'pyramid_stairs_inv':29,
            'boxes':10,'random_rough':10,'hf_pyramid_slope':6,'hf_pyramid_slope_inv':6}
    assert set(terrain.sub_terrains)==set(counts)
    course_cfg=getattr(cfg,'b1_entry_course',None)
    if course_cfg is not None and course_cfg.enabled:
        from .v11_b1_course_cfg import configure
        counts=configure(cfg,counts)
    old_columns=[name for name in terrain.sub_terrains for _ in range(counts[name])]
    first=len(old_columns);added=14;terrain.num_cols=first+added
    assert terrain.num_cols==100
    for name,t in terrain.sub_terrains.items():t.proportion=counts[name]/terrain.num_cols
    double=int(hp_cfg.double_platform_columns)
    if not 0<=double<added:raise ValueError('Keep single-platform training columns')
    if not 3.<=hp_cfg.double_platform_face_gap<4.:raise ValueError('Double platform must retain a long recovery deck')
    second_face=hp_cfg.approach_distance+hp_cfg.double_platform_face_gap
    if not second_face+.7<hp_cfg.double_platform_goal_distance<end:
        raise ValueError('Double-platform goal must follow rear transfer and precede boundary')
    cfg.single_platform.double_platform_first_column=first+added-double
    cfg.single_platform.terrain_names_by_type=tuple(old_columns+['single_high_platform']*(added-double)+['double_high_platform']*double)
    cfg.single_platform.first_column=first
    stair=tuple(i for i,name in enumerate(old_columns) if name in ('pyramid_stairs','pyramid_stairs_inv') or name.startswith('b1_entry_'))
    ascent=tuple(i for i,name in enumerate(old_columns) if name=='pyramid_stairs_inv' or name.startswith('b1_entry_'))
    inclines=tuple(i for i,name in enumerate(old_columns)
                   if name in ('hf_pyramid_slope','hf_pyramid_slope_inv'))
    cfg.v11_perception.stair_terrain_type_ids=stair
    cfg.v11_perception.ascending_stair_terrain_type_ids=ascent
    cfg.v11_perception.incline_terrain_type_ids=inclines
    cfg.v10_perception.full_stair_column_start=ascent[0]
    cfg.v10_perception.full_stair_column_end=ascent[-1]+1
    cfg.v10_perception.num_terrain_columns=terrain.num_cols
    cfg.single_platform.tile_length=float(terrain.size[0])
    terrain.sub_terrains['single_high_platform']=SinglePlatformTerrainCfg(
        proportion=(added-double)/terrain.num_cols,height_levels=cfg.single_platform.height_levels,
        face_x=cfg.single_platform.face_x,approach_distance=cfg.single_platform.approach_distance,
        curriculum_rows=terrain.num_rows)
    if double:
        terrain.sub_terrains['double_high_platform']=SinglePlatformTerrainCfg(
            proportion=double/terrain.num_cols,height_levels=hp_cfg.height_levels,
            face_x=hp_cfg.face_x,approach_distance=hp_cfg.approach_distance,curriculum_rows=terrain.num_rows,
            second_face_gap=hp_cfg.double_platform_face_gap,second_height_cap=hp_cfg.double_platform_second_height_cap)
    terrain.use_cache=False
    # Existing uniform command distribution and gait override remain for old columns.
    cfg.commands.base_velocity.class_type=hp.PlatformVelocityCommand
    hp.reset.__signature__=inspect.signature(cfg.events.randomize_reset_base.func)
    cfg.events.randomize_reset_base.func=hp.reset
    hp.curriculum.__signature__=inspect.signature(cfg.curriculum.terrain_levels.func)
    cfg.curriculum.terrain_levels.func=hp.curriculum
    cfg.observations.policy.height_scan=ObsTerm(func=hp.perception,clip=(-2.,2.),scale=1.)
    # Preserve the original V11 critic observations; platform ledgers are
    # internal reward/curriculum state, not network inputs.
    # Keep existing term weights/parameters exactly on old terrain columns.
    for name in vars(cfg.rewards):
        term=getattr(cfg.rewards,name)
        if isinstance(term,RewTerm):term.func=hp.reward_dispatch(term.func,name)
    cfg.rewards.high_platform_stages=RewTerm(func=hp.stage_reward,weight=cfg.single_platform.stage_reward_weight)
    cfg.rewards.high_platform_route_progress=RewTerm(func=hp.route_progress_reward,weight=cfg.single_platform.route_progress_weight)
    cfg.rewards.high_platform_heading=RewTerm(func=hp.heading_cost,weight=cfg.single_platform.heading_weight)
    cfg.rewards.high_platform_rear_ground_reach=RewTerm(func=hp.rear_ground_reach_cost,weight=hp_cfg.rear_ground_reach_weight)
    cfg.rewards.high_platform_front_transfer_pitch=RewTerm(func=hp.front_transfer_pitch_reward,weight=hp_cfg.front_transfer_pitch_weight)
    cfg.rewards.high_platform_deck_direction=RewTerm(func=hp.deck_direction_cost,weight=hp_cfg.deck_direction_weight)
    cfg.rewards.high_platform_front_lift=RewTerm(func=hp.front_lift_potential_reward,weight=cfg.single_platform.front_lift_potential_weight)
    cfg.rewards.high_platform_front_reach=RewTerm(func=hp.front_reach_potential_reward,weight=cfg.single_platform.front_reach_potential_weight)
    cfg.rewards.high_platform_front_clear=RewTerm(func=hp.front_clear_reward,weight=cfg.single_platform.front_edge_clear_weight)
    cfg.rewards.high_platform_front_top_support=RewTerm(func=hp.front_top_support_reward,weight=cfg.single_platform.front_top_support_weight)
    cfg.rewards.high_platform_rear_top_support=RewTerm(func=hp.rear_top_support_reward,weight=cfg.single_platform.rear_top_support_weight)
    cfg.rewards.high_platform_rear_lift_progress=RewTerm(func=hp.rear_lift_progress_reward,weight=cfg.single_platform.rear_lift_progress_weight)
    cfg.rewards.high_platform_rear_reach_progress=RewTerm(func=hp.rear_reach_progress_reward,weight=cfg.single_platform.rear_reach_progress_weight)
    cfg.rewards.high_platform_success=RewTerm(func=hp.success_reward,weight=cfg.single_platform.success_reward_weight)
    cfg.rewards.high_platform_failure=RewTerm(func=hp.failure_settlement,weight=cfg.single_platform.failure_settlement_weight)
    cfg.rewards.high_platform_restore=RewTerm(func=hp.recovery_cost,weight=cfg.single_platform.recovery_penalty_weight)
    cfg.rewards.high_platform_support_loss=RewTerm(func=hp.front_loss_cost,weight=cfg.single_platform.support_loss_penalty_weight)
    cfg.rewards.high_platform_wall_impact=RewTerm(func=hp.wall_impact_cost,weight=cfg.single_platform.wall_impact_weight)
    cfg.rewards.high_platform_wall_squeeze=RewTerm(func=hp.wall_squeeze_cost,weight=cfg.single_platform.wall_squeeze_weight)
    cfg.rewards.high_platform_stable_recovery=RewTerm(func=hp.stable_recovery_reward,weight=cfg.single_platform.stable_recovery_weight)
    cfg.rewards.high_platform_rear_transfer_stall=RewTerm(func=hp.rear_transfer_stall_cost,weight=cfg.single_platform.rear_transfer_stall_weight)
    cfg.rewards.high_platform_transfer_height=RewTerm(func=hp.transfer_height_cost,weight=cfg.single_platform.transfer_height_weight)
    for name in vars(cfg.terminations):
        term=getattr(cfg.terminations,name)
        if isinstance(term,DoneTerm) and name not in ('time_out','illegal_contact'):
            term.func=hp.termination_dispatch(term.func,name)
    # Success remains an event/metric, but must not reset before the distance
    # gate. Otherwise completing the motion chain can prevent promotion.
    cfg.terminations.high_platform_success=None
    cfg.terminations.high_platform_bounds=DoneTerm(func=hp.bounds)
    if course_cfg is not None and course_cfg.enabled:
        from . import v11_b1_course as course
        # Added after platform dispatch: these functions explicitly mask only
        # the reserved B1 environments and cannot affect platform resets.
        cfg.terminations.b1_course_end=DoneTerm(func=course.end_of_deck,time_out=True)
        cfg.terminations.b1_course_out_of_lane=DoneTerm(func=course.out_of_lane)


from .v11_continuous_runner import V11ContinuousRunner


class V11MixedPlatformRunner(V11ContinuousRunner):
    def __init__(self,env,train_cfg,log_dir=None,device='cpu'):
        cfg=dict(train_cfg)
        actual_env=getattr(env,'unwrapped',env)
        if float(cfg['algorithm']['gamma'])!=float(actual_env.cfg.single_platform.potential_gamma):
            raise ValueError('Platform potential discount must match PPO gamma')
        initialization=cfg.pop('pretrained_v11_checkpoint',None)
        if initialization and cfg.get('resume',False):
            raise ValueError('Choose V11 weight transfer OR resume, not both')
        super().__init__(env,cfg,log_dir,device)
        self.platform_initialization='random'
        if initialization:
            from pathlib import Path
            import torch
            path=Path(initialization).expanduser().resolve(strict=True)
            if self.alg.actor.obs_dim!=63 or self.alg.critic.obs_dim!=568:
                raise ValueError('V11 transfer requires actor 63D / critic 568D')
            # Transfer compatible V11 weights only: do not import an old
            # optimizer, iteration number, success gate, or terrain ledger.
            super().load(str(path),load_cfg={'actor':True,'critic':True,
                'optimizer':False,'iteration':False,'rnd':False},strict=True)
            expected=torch.load(path,map_location='cpu',weights_only=True)
            for name,model in (('actor',self.alg.actor),('critic',self.alg.critic)):
                actual=model.state_dict();saved=expected[name+'_state_dict']
                if actual.keys()!=saved.keys() or any(not torch.equal(actual[k].detach().cpu(),saved[k]) for k in saved):
                    raise RuntimeError('V11 transfer verification failed: '+name)
            if self.current_learning_iteration!=0 or self.alg.optimizer.state:
                raise RuntimeError('V11 transfer must use a new optimizer at iteration zero')
            self.platform_initialization=str(path)
            print('PLATFORM_V11_WEIGHT_TRANSFER='+str(path),flush=True)
        from .v11_stair_episode_metrics import EpisodeMetricsLogger
        self.logger=EpisodeMetricsLogger(self.logger,getattr(env,'unwrapped',env))

    def save(self,path,infos=None):
        data=dict(infos or {});env=getattr(self.env,'unwrapped',self.env)
        route=hp.route_state(env)
        data['single_platform_route']=dict(unlocked=route['unlocked'],stair_window=route['stair_window'])
        data['platform_initialization']=self.platform_initialization
        data['platform_individual_curriculum']=dict(version=2,mode='forward_distance',
            height_levels=tuple(env.cfg.single_platform.height_levels),
            terrain_names_by_type=tuple(env.cfg.single_platform.terrain_names_by_type),
            levels=route['levels'].cpu())
        s=getattr(env,'_single_platform',None)
        if s:
            data['single_platform_curriculum']=dict(frontier=s['frontier'],windows=s['windows'],
                episode_count=s['episode_count'].cpu(),success_count=s['success_count'].cpu(),
                height_levels=tuple(env.cfg.single_platform.height_levels))
        return super().save(path,data)

    def load(self,path,load_cfg=None,strict=True,map_location=None):
        info=super().load(path,load_cfg,strict,map_location)
        if info and 'single_platform_route' in info:
            env=getattr(self.env,'unwrapped',self.env);hp.route_state(env).update(info['single_platform_route'])
        env=getattr(self.env,'unwrapped',self.env)
        route=hp.route_state(env)
        individual=(info or {}).get('platform_individual_curriculum',{})
        if (individual.get('version')==2 and individual.get('mode')=='forward_distance'
                and tuple(individual.get('height_levels',()))==tuple(env.cfg.single_platform.height_levels)
                and tuple(individual.get('terrain_names_by_type',()))==tuple(env.cfg.single_platform.terrain_names_by_type)
                and individual['levels'].shape==route['levels'].shape):
            route['levels'].copy_(individual['levels'].to(env.device))
        else:
            print('PLATFORM_DISTANCE_CURRICULUM: retaining configured initial levels; legacy ledger not imported',flush=True)
        self.platform_initialization=(info or {}).get('platform_initialization','resumed')
        if info and 'single_platform_curriculum' in info:
            env=getattr(self.env,'unwrapped',self.env);s=hp.state(env);data=info['single_platform_curriculum']
            current=tuple(env.cfg.single_platform.height_levels)
            saved=tuple(data.get('height_levels',()))
            if saved==current:
                s['frontier']=int(data['frontier']);s['windows']=data['windows']
                s['episode_count'].copy_(data['episode_count'].to(env.device))
                s['success_count'].copy_(data['success_count'].to(env.device))
            else:
                s['frontier']=0;s['windows']=[[] for _ in current]
                s['episode_count'].zero_();s['success_count'].zero_()
                print(f"HIGH_PLATFORM_CURRICULUM_RESET_FOR_HEIGHT_CHANGE saved={saved} current={current}",flush=True)
        if route['reserved'].any():
            state=hp.state(env)
            state['frontier']=int(route['levels'][route['reserved']].max())
        return info
