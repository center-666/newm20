"""Independent CPU checks for high-ledge mesh, perception and reward contracts."""
from pathlib import Path
from types import SimpleNamespace
import importlib.util
import ast
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]/'source/rl_training/rl_training'
def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'));m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
core=load('v11_high_platform_core');edge=load('v11_edge_geometry')
path=ROOT/'tasks/manager_based/locomotion/velocity/mdp/perceptive_spatial.py'
nodes=[n for n in ast.parse(path.read_text(encoding='utf-8')).body if isinstance(n,ast.FunctionDef) and n.name in ('extract_two_risers_points','extract_three_risers_points')]
scope={'torch':torch};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)


class HighPlatformTests(unittest.TestCase):
    def test_grouped_metrics_keep_height_bins_and_wheel_counts_separate(self):
        levels=torch.tensor([0,0,1,1])
        samples=torch.tensor([[1.,0.],[1.,1.],[1.,1.],[0.,0.]])
        grouped=core.grouped_sums(levels,samples,2)
        torch.testing.assert_close(grouped,torch.tensor([[2.,1.],[1.,1.]]))

    def test_first_landing_does_not_credit_visible_second_step(self):
        x=torch.tensor([[.5,.95],[.5,.95],[.5,.95]])
        target=torch.tensor([.4,.4,.4]);nxt=torch.tensor([.8,.8,.8])
        result=core.first_l1_landing_mask(x,target,nxt,torch.tensor([True,True,False]),
            torch.tensor([False,True,False]),.09,.02)
        self.assertEqual(result.tolist(),[[True,False],[True,True],[True,True]])

    def test_rear_credit_requires_front_support_and_is_not_repeatable(self):
        h=torch.tensor([.3]);p=torch.tensor([[[.3,0.,.12],[.3,0.,.12]]])
        best=torch.zeros(1,2,2);off=torch.zeros(1,2,dtype=torch.bool);on=~off
        best,r=core.bounded_rear_progress(p,h,1.,best,torch.tensor([False]),off)
        self.assertEqual(r.sum(),0)
        best,r=core.bounded_rear_progress(p,h,1.,best,torch.tensor([False]),on)
        self.assertEqual(r.sum(),0)
        p[:,0,2]=.3
        best,r=core.bounded_rear_progress(p,h,1.,best,torch.tensor([True]),on)
        self.assertGreater(r[0,0],0)
        best,r=core.bounded_rear_progress(p,h,1.,best,torch.tensor([True]),on)
        self.assertEqual(r.sum(),0)
    def test_route_credit_requires_real_forward_motion(self):
        vx=torch.tensor([0.,-.3,.3,.6]);vy=torch.zeros(4);command=torch.full((4,),.3)
        r=core.platform_route_progress(vx,vy,command,torch.zeros(4,dtype=torch.bool),vy)
        torch.testing.assert_close(r,torch.tensor([0.,-1.,1.,1.]))
        climb=core.platform_route_progress(vx,vy,command,torch.ones(4,dtype=torch.bool),vy)
        torch.testing.assert_close(climb,r*.5)

    def test_dispatch_restores_high_platform_speed_without_touching_stairs(self):
        import inspect
        runtime=ROOT/'v11_high_platform.py'
        node=next(n for n in ast.parse(runtime.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='reward_dispatch')
        high=torch.tensor([False,True,True])
        st={'mask':high,'phase':torch.tensor([-1,1,1]),'pose_cost':torch.zeros(3),'restore_scale':torch.zeros(3)}
        data=SimpleNamespace(root_lin_vel_b=torch.tensor([[.3,0.,0.],[.3,0.,0.],[0.,0.,0.]]),root_ang_vel_b=torch.zeros(3,3))
        env=SimpleNamespace(scene={'robot':SimpleNamespace(data=data)},command_manager=SimpleNamespace(get_command=lambda _:torch.tensor([[.3,0.,0.]]*3)),
            cfg=SimpleNamespace(single_platform=SimpleNamespace(tracking_sigma=.25)))
        ns={'torch':torch,'core':core,'inspect':inspect,'state':lambda _:st}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(runtime),'exec'),ns)
        # Inherited stair wrapper can return zero on platform terrain: replacement
        # must compute the task signal instead of simply multiplying that zero.
        def old(env):return torch.tensor([.7,0.,0.])
        r=ns['reward_dispatch'](old,'track_lin_vel_xy_exp')(env)
        torch.testing.assert_close(r,torch.tensor([.7,1.,np.exp(-.09/.25)],dtype=torch.float32))

    def test_climb_scales_release_then_restore_and_never_relax_joint_limits(self):
        phase=torch.arange(5);pose=torch.zeros(5);blend=torch.ones(5)
        self.assertEqual(core.reward_scale('track_lin_vel_xy_exp',phase,pose,blend).tolist(),[1.]*5)
        torch.testing.assert_close(core.reward_scale('action_rate_l2',phase,pose,blend),torch.tensor([1.,.1,.1,1.,1.]))
        torch.testing.assert_close(core.reward_scale('joint_torques_l2',phase,pose,blend),torch.tensor([1.,.25,.25,1.,1.]))
        self.assertEqual(core.reward_scale('knee_joint_pos_penalty',phase,pose,blend).tolist(),[0.,0.,0.,1.,1.])
        self.assertEqual(core.reward_scale('joint_pos_limits',phase,pose,blend).tolist(),[1.]*5)
        for name in ('landing_event','transition_rear_knee','front_riser_contact','world_forward_progress'):
            self.assertEqual(core.reward_scale(name,phase,pose,blend).sum(),0)
        pose[3:]=2
        self.assertEqual(core.reward_scale('track_lin_vel_xy_exp',phase,pose,blend)[4],1.)

    def test_top_recovery_clock_keeps_advancing_after_confirmation(self):
        frames=torch.zeros(1,dtype=torch.long)
        top=torch.tensor([True])
        frames=core.advance_top_recovery_frames(top,torch.tensor([True]),frames)
        self.assertEqual(frames.item(),0)
        frames=core.advance_top_recovery_frames(top,torch.tensor([False]),frames)
        self.assertEqual(frames.item(),1)
        # A brief wheel unload does not clear the latched top phase or its clock.
        frames=core.advance_top_recovery_frames(top,torch.tensor([False]),frames)
        self.assertEqual(frames.item(),2)
        self.assertAlmostEqual(core.top_recovery_scale(frames,.02).item(),.08,places=5)

    def test_reference_tracking_smooth_and_independent_of_stage(self):
        vx=torch.tensor([0.,-.3,.15,.6,1.2]);vy=torch.tensor([0.,0.,0.,0.,.2]);z=torch.zeros(5)
        command=torch.full((5,),.6)
        r,_=core.platform_velocity_reward(vx,vy,z,command,torch.ones(5,dtype=torch.bool),z)
        expected=torch.exp(-((vx-command).square()+vy.square())/.25)
        torch.testing.assert_close(r,expected)
        self.assertLess(r[1],r[0]);self.assertLess(r[0],r[2]);self.assertEqual(r[3],1)
        flat,_=core.platform_velocity_reward(vx,vy,z,command,torch.zeros(5,dtype=torch.bool),z+4)
        torch.testing.assert_close(r,flat)

    def test_progress_no_idle_repeat_reset_or_landing_credit(self):
        h=torch.tensor([.25]);p=torch.tensor([[[.6,0.,.12],[.6,0.,.12]]])
        best=torch.zeros(1,2,2);no=torch.tensor([False]);yes=~no;on=torch.ones(1,2,dtype=torch.bool)
        best,r=core.bounded_front_progress(p,h,1.,best,no,on)
        self.assertEqual(r.sum(),0)
        best,r=core.bounded_front_progress(p,h,1.,best,yes,on)
        self.assertEqual(r.sum(),0)
        q=p.clone();q[:,0,2]=.3
        best,r=core.bounded_front_progress(q,h,1.,best,yes,on)
        self.assertGreater(r[0,0],0)  # a single leading wheel earns credit
        best,r=core.bounded_front_progress(p,h,1.,best,yes,on)
        self.assertEqual(r.sum(),0)
        best,r=core.bounded_front_progress(q,h,1.,best,yes,on)
        self.assertEqual(r.sum(),0)
        q[:,:,2]=.5
        _,r=core.bounded_front_progress(q,h,1.,best,yes,~on)
        self.assertEqual(r.sum(),0)

    def test_distance_course_promotes_without_success_or_support_ledger(self):
        level=torch.tensor([0,2,3,10,4,0]);distance=torch.tensor([4.1,.3,-4.5,4.2,7.,0.])
        eligible=torch.tensor([True,True,True,True,False,True])
        updated,up,down,recycle,limit=core.distance_curriculum(level,distance,
            torch.full((6,),.6),20.,eligible,11,4.,torch.tensor([0,0,0,7,0,0]))
        self.assertEqual(updated.tolist(),[1,1,2,7,4,0])
        self.assertEqual(up.tolist(),[True,False,False,True,False,False])
        self.assertEqual(recycle.tolist(),[False,False,False,True,False,False])
        self.assertFalse((up&down).any())
        torch.testing.assert_close(limit,torch.full((6,),6.))

    def test_distance_threshold_boundaries_and_invalid_values(self):
        distance=torch.tensor([4.,4.01,3.,1.99,2.,float('nan')])
        speed=torch.tensor([.6,.6,.2,.2,.2,.6]);level=torch.full((6,),3,dtype=torch.long)
        updated,up,down,_,_=core.distance_curriculum(level,distance,speed,20.,
            torch.ones(6,dtype=torch.bool),11,4.,torch.zeros(6,dtype=torch.long))
        self.assertEqual(updated.tolist(),[2,4,3,2,3,3])
        self.assertTrue(up[1]);self.assertFalse(down[1])

    def test_initial_levels_cover_lower_half_once(self):
        draws=torch.tensor([0.,.17,.34,.51,.68,.85,.9999])
        self.assertEqual(core.initial_platform_levels(draws,11,5).tolist(),[0,1,2,3,4,5,5])
        self.assertEqual(core.initial_platform_levels(draws,11,0).tolist(),[0]*7)
        with self.assertRaises(ValueError):core.initial_platform_levels(draws,11,11)

    def test_commands_sample_on_resample_not_every_control_step(self):
        runtime=ROOT/'v11_high_platform.py'
        nodes=[n for n in ast.parse(runtime.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='PlatformVelocityCommand']
        class Parent:
            def _resample_command(self,ids):self.vel_command_b[ids]=-.2
            def _update_command(self):self.vel_command_b[:]=-.2
        ns={'torch':torch,'UniformThresholdVelocityCommand':Parent,'mask':lambda e:torch.tensor([False,False,True,True])}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(runtime),'exec'),ns)
        cmd=ns['PlatformVelocityCommand']();cmd.device='cpu';cmd.num_envs=4
        cmd.vel_command_b=torch.zeros(4,3);cmd.is_standing_env=torch.ones(4,dtype=torch.bool);cmd.is_heading_env=cmd.is_standing_env.clone()
        cmd._v6_env=SimpleNamespace(cfg=SimpleNamespace(single_platform=SimpleNamespace(forward_command_range_mps=(.5,1.))))
        cmd._resample_command(torch.arange(4));saved=cmd.vel_command_b.clone()
        for _ in range(10):
            cmd._update_command();torch.testing.assert_close(cmd.vel_command_b[2:],saved[2:])
        self.assertTrue(((saved[2:,0]>=.5)&(saved[2:,0]<=1.)).all())
        self.assertFalse(cmd.is_standing_env[2:].any());self.assertFalse(cmd.is_heading_env[2:].any())
        torch.testing.assert_close(cmd.vel_command_b[:2],torch.full((2,3),-.2))

    def test_runtime_distance_curriculum_uses_position_before_reset(self):
        import sys
        from unittest.mock import patch
        runtime=ROOT/'v11_high_platform.py'
        node=next(n for n in ast.parse(runtime.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='curriculum')
        called=[]
        class Scene(SimpleNamespace):
            def __getitem__(self,k):return getattr(self,k)
        cfg=SimpleNamespace(height_levels=core.HEIGHTS,tile_length=8.,distance_up_tile_fraction=.5,platform_gate_mean_level=4.)
        terrain=SimpleNamespace(terrain_levels=torch.tensor([1,1,2,3]),terrain_types=torch.tensor([0,0,86,86]))
        scene=Scene(terrain=terrain,robot=SimpleNamespace(data=SimpleNamespace(root_pos_w=torch.tensor([[0.,0.,0.],[0.,0.,0.],[104.1,20.,.8],[102.,30.,.8]]))))
        route={'unlocked':True,'levels':torch.tensor([0,0,2,3]),'reserved':torch.tensor([False,False,True,True]),
               'start_xy':torch.tensor([[0.,0.],[0.,0.],[100.,20.],[100.,30.]]),'episode_steps':torch.full((4,),10)}
        # All ledgers indicate failure; distance still promotes env 2.
        state={'level':torch.tensor([0,0,2,3]),'success':torch.zeros(4,dtype=torch.bool),
               'episode_count':torch.zeros(11),'success_count':torch.zeros(11),'windows':[[] for _ in range(11)]}
        env=SimpleNamespace(device='cpu',scene=scene,cfg=SimpleNamespace(single_platform=cfg),common_step_counter=10,max_episode_length_s=20.,
            episode_length_buf=torch.full((4,),10),_single_platform=state,
            termination_manager=SimpleNamespace(terminated=torch.zeros(4,dtype=torch.bool),time_outs=torch.ones(4,dtype=torch.bool)),
            command_manager=SimpleNamespace(get_command=lambda _:torch.tensor([[.6,0.,0.]]*4)))
        ns={'torch':torch,'core':core,'__package__':'hp_test','mask':lambda e:route['reserved'],'route_state':lambda e:route}
        modules={'hp_test.tasks.manager_based.locomotion.velocity.mdp.curriculums':SimpleNamespace(
            v11_teacher_gated_terrain_levels=lambda e,ids,**kw:called.append(ids.tolist())),
            'hp_test.tasks.manager_based.locomotion.velocity.mdp.rewards':SimpleNamespace(update_gait_level_from_terrain_mean=lambda m:None)}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(runtime),'exec'),ns)
        with patch.dict(sys.modules,modules):ns['curriculum'](env,torch.arange(4))
        self.assertEqual(called,[[0,1]])
        self.assertEqual(route['levels'].tolist(),[0,0,3,2])
        self.assertEqual(route['distance_metrics']['eligible_samples'],2.)

    def test_promotion_is_beyond_edge_inside_boundary_and_not_success_terminated(self):
        import inspect
        from collections import OrderedDict
        path=ROOT/'v11_high_platform_cfg.py'
        tree=ast.parse(path.read_text())
        nodes=[n for n in tree.body if (isinstance(n,ast.ClassDef) and n.name=='SinglePlatformCfg')
               or (isinstance(n,ast.FunctionDef) and n.name=='install')]
        class Term(SimpleNamespace):pass
        class Done(Term):pass
        def dummy(env,**kw):return None
        hp=SimpleNamespace(**{n:dummy for n in ('reset','curriculum','perception','stage_reward',
            'route_progress_reward','front_lift_potential_reward','front_reach_potential_reward',
            'front_clear_reward','front_top_support_reward','rear_lift_progress_reward',
            'rear_top_support_reward',
            'rear_reach_progress_reward','success_reward','failure_settlement','recovery_cost',
            'front_loss_cost','bounds','PlatformVelocityCommand','wall_impact_cost','wall_squeeze_cost','stable_recovery_reward','rear_transfer_stall_cost','transfer_height_cost','heading_cost','first_swing_b2_cost')})
        hp.rear_ground_reach_cost=dummy
        hp.front_transfer_pitch_reward=dummy
        hp.deck_direction_cost=dummy
        hp.reward_dispatch=lambda f,n:f;hp.termination_dispatch=lambda f,n:f
        scope={'configclass':lambda c:c,'HEIGHTS':core.HEIGHTS,'inspect':inspect,
            'RewTerm':Term,'DoneTerm':Done,'ObsTerm':Term,'hp':hp,'SinglePlatformTerrainCfg':SimpleNamespace}
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)
        high=scope['SinglePlatformCfg']()
        names=('flat','pyramid_stairs','pyramid_stairs_inv','boxes','random_rough','hf_pyramid_slope','hf_pyramid_slope_inv')
        terrain=SimpleNamespace(size=(8.,8.),num_rows=10,num_cols=20,
            sub_terrains=OrderedDict((n,SimpleNamespace(proportion=.1)) for n in names))
        cfg=SimpleNamespace(single_platform=high,scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=terrain)),
            v10_perception=SimpleNamespace(),v11_perception=SimpleNamespace(),
            commands=SimpleNamespace(base_velocity=SimpleNamespace()),
            events=SimpleNamespace(randomize_reset_base=SimpleNamespace(func=dummy)),
            curriculum=SimpleNamespace(terrain_levels=SimpleNamespace(func=dummy)),
            observations=SimpleNamespace(policy=SimpleNamespace()),rewards=SimpleNamespace(),
            terminations=SimpleNamespace(high_platform_success=Done(func=dummy)))
        scope['install'](cfg)
        self.assertIsNone(cfg.terminations.high_platform_success)
        gate=high.tile_length*high.distance_up_tile_fraction
        self.assertEqual(gate,4.)
        self.assertGreater(gate,high.approach_distance)
        self.assertLess(gate,high.tile_length-high.face_x+high.approach_distance-.3)
        self.assertEqual(cfg.v10_perception.num_terrain_columns,100)
        self.assertEqual(high.terrain_names_by_type.count('single_high_platform'),12)
        self.assertEqual(terrain.num_rows,11)

    def test_every_row_random_difficulty_matches_reward_height(self):
        cfg=SimpleNamespace(size=(8.,8.),face_x=3.,approach_distance=1.,curriculum_rows=10)
        for row in range(10):
            expected=core.HEIGHTS[core.terrain_height_index(torch.tensor(row),10,len(core.HEIGHTS))]
            for fraction in (.001,.5,.999):
                meshes,_=core.platform_mesh((row+fraction)/10,cfg)
                self.assertAlmostEqual(meshes[1].bounds[1,2],expected)

    def test_double_platform_has_long_flat_deck_and_bounded_second_rise(self):
        cfg=SimpleNamespace(size=(8.,8.),face_x=3.,approach_distance=1.,curriculum_rows=11,
                            second_face_gap=3.5,second_height_cap=.35)
        for i,h in enumerate(core.HEIGHTS):
            meshes,origin=core.platform_mesh((i+.5)/11,cfg)
            self.assertEqual(len(meshes),3)
            self.assertAlmostEqual(meshes[2].bounds[0,0]-meshes[1].bounds[0,0],3.5)
            self.assertAlmostEqual(meshes[2].bounds[0,2],h)
            self.assertAlmostEqual(meshes[2].bounds[1,2],h+min(h,.35))
            np.testing.assert_allclose(origin,[2.,4.,0.])

    def test_lift_is_escrowed_and_settled_at_the_correct_pair_support(self):
        yes=torch.tensor([True]);no=torch.tensor([False])
        self.assertFalse(core.escrow_qualifications(yes,yes,no,no).any())
        self.assertEqual(core.escrow_qualifications(yes,yes,yes,no).tolist(),[[True,True,True,False,False,False]])
        self.assertTrue(core.escrow_qualifications(yes,yes,yes,yes).all())
    def test_eleven_heights_one_vertical_face_and_lower_spawn(self):
        cfg=SimpleNamespace(size=(8.,8.),face_x=3.,approach_distance=1.2,curriculum_rows=len(core.HEIGHTS))
        for row,h in enumerate(core.HEIGHTS):
            meshes,origin=core.platform_mesh((row+.5)/len(core.HEIGHTS),cfg)
            self.assertEqual(len(meshes),2)
            np.testing.assert_allclose(meshes[1].bounds,[[3.,0.,0.],[8.,8.,h]])
            np.testing.assert_allclose(origin,[1.8,4.,0.])

    def test_eleven_height_bins_map_to_distinct_rows_and_heights(self):
        rows=11
        cfg=SimpleNamespace(size=(8.,8.),face_x=3.,approach_distance=1.,height_levels=core.HEIGHTS,curriculum_rows=rows)
        for index,height in enumerate(core.HEIGHTS):
            row=core.terrain_row_for_height_index(index,rows,len(core.HEIGHTS))
            self.assertEqual(core.terrain_height_index(torch.tensor([row]),rows,len(core.HEIGHTS)).item(),index)
            meshes,_=core.platform_mesh((row+.5)/rows,cfg)
            self.assertAlmostEqual(meshes[1].bounds[1,2],height,places=5)

    def test_6d_requires_two_consecutive_hits_without_extra_frame_delay(self):
        count=torch.zeros(1)
        feature=torch.tensor([[1.,.35,.8,0.,0.,0.]])
        count,out=core.confirm_ledge_feature(count,feature)
        self.assertEqual(count.item(),1.)
        self.assertEqual(out.abs().sum().item(),0.)
        count,out=core.confirm_ledge_feature(count,feature)
        self.assertEqual(count.item(),2.)
        torch.testing.assert_close(out,feature)
        count,out=core.confirm_ledge_feature(count,torch.zeros_like(feature))
        self.assertEqual(count.item(),0.)
        self.assertEqual(out.abs().sum().item(),0.)

    def test_failed_episode_keeps_partial_progress_credit(self):
        cost=core.failure_cost(torch.tensor([True,False]),penalty=1.)
        self.assertEqual(cost.tolist(),[-1.,0.])
        paid=torch.zeros(1,2,dtype=torch.bool);qualified=torch.tensor([[True,False]])
        paid,event=core.one_shot_events(paid,qualified)
        self.assertEqual(event.tolist(),[[True,False]])
        paid,event=core.one_shot_events(paid,qualified)
        self.assertFalse(event.any())

    def test_single_high_slot_from_geometry_and_no_slope_or_stair_false_positive(self):
        x,y=torch.meshgrid(torch.linspace(1.35,-.65,21),torch.linspace(.7,-.7,15),indexing='ij')
        for h in (*core.HEIGHTS,.08,.22,.80):
            p=torch.stack((x,y,(x>.5).float()*h),-1)[None]
            f=core.high_ledge_features(p,scope['extract_three_risers_points'],edge.abrupt_edge_mask(p,.03))
            self.assertEqual(f[0,0].item(),float(h in core.HEIGHTS))
            self.assertEqual(f[0,3:].abs().sum(),0)
            if h in core.HEIGHTS:self.assertAlmostEqual(f[0,1].item(),h,places=5)
        p=torch.stack((x,y,x*.57735),-1)[None]
        self.assertEqual(core.high_ledge_features(p,scope['extract_three_risers_points'],edge.abrupt_edge_mask(p,.03)).abs().sum(),0)

    def test_high_face_at_outermost_scan_cell_survives_missing_neighbor_guard(self):
        x,y=torch.meshgrid(torch.linspace(1.25,-.75,21),torch.linspace(.7,-.7,15),indexing='ij')
        for h in core.HEIGHTS:
            p=torch.stack((x,y,(x>=1.15).float()*h),-1)[None]
            feature=core.high_ledge_features(p,scope['extract_three_risers_points'],edge.abrupt_edge_mask(p,.03))
            self.assertEqual(feature[0,0].item(),1.)
            self.assertAlmostEqual(feature[0,1].item(),h,places=5)
            self.assertEqual(feature[0,3:].abs().sum(),0.)

    def test_low_swept_crossing_cannot_claim_clearance(self):
        previous=torch.tensor([[[.8,0.,.35]]]);current=torch.tensor([[[1.5,0.,.8]]])
        args=(torch.tensor([.6]),1.2,.09,torch.tensor([True]),torch.tensor([[False]]),torch.zeros(1,1),torch.tensor([[False]]))
        _,_,cross=core.swept_cross(previous,current,*args)
        self.assertFalse(cross.any())
        previous[...,2]=.65
        _,_,cross=core.swept_cross(previous,current,*args)
        self.assertTrue(cross.all())

    def test_wall_force_and_airborne_do_not_count_as_support(self):
        bottom=torch.tensor([[[1.5,0.,.4]]]).repeat(3,4,1)
        forces=torch.zeros(3,4,3);forces[0,:,2]=20;forces[1,:,0]=100;forces[2,:,2]=20
        bottom[2,:,2]=.6
        supported=core.support_on_top(bottom,forces,torch.full((3,),.4),1.2,6.2)
        self.assertEqual(supported.all(1).tolist(),[True,False,False])

    def test_event_credit_cannot_repeat_and_failure_cost_is_bounded(self):
        paid=torch.zeros(2,6,dtype=torch.bool);qualify=torch.ones_like(paid)
        paid,events=core.pair_stage_events(paid,qualify)
        self.assertEqual(events.sum(),12)
        _,events=core.pair_stage_events(paid,qualify);self.assertEqual(events.sum(),0)
        self.assertEqual(core.STAGE_WEIGHTS,(0.,0.,0.,0.,0.,2.))

    def test_roll_on_top_is_credited_without_airborne_crossing(self):
        height=torch.tensor([.3]);face=1.
        active=torch.zeros(1,2,dtype=torch.bool);crossed=active.clone();minimum=torch.zeros(1,2)
        previous=torch.tensor([[[.8,0.,0.],[.8,0.,0.]]]);frames=torch.zeros(1,2);paid=active.clone()
        event_total=0;last_confirmed=None
        # Contact-assisted ascent: wheel bottom stays below the top while it
        # rounds the edge, then both wheels genuinely load the upper plane.
        for x,z in ((.93,.12),(1.02,.25),(1.15,.3),(1.18,.3),(1.2,.3),(1.25,.3)):
            curr=torch.tensor([[[x,0.,z],[x,0.,z]]])
            active,minimum,crossed=core.swept_cross(previous,curr,height,face,.09,
                torch.tensor([True]),active,minimum,crossed)
            force=torch.tensor([[[0.,0.,40.],[0.,0.,40.]]])
            supported=core.support_on_top(curr,force,height,face,6.)
            frames,paid,event,last_confirmed=core.confirmed_support_credit(
                supported,frames,paid,torch.tensor([True]),.02,.06)
            event_total+=event.sum().item();previous=curr
        self.assertFalse(crossed.any())
        self.assertTrue(last_confirmed.all());self.assertTrue(paid.all())
        self.assertEqual(event_total,2)

    def test_support_rejects_wall_hover_height_and_outside_terrain(self):
        bottom=torch.tensor([[[1.2,0.,.3]]]*6);force=torch.tensor([[[0.,0.,40.]]]*6)
        bottom[0,0,0]=1.0           # face contact
        force[1,0]=torch.tensor([100.,0.,20.])  # force predominantly horizontal
        force[2]=0                # hovering
        bottom[3,0,2]=.5          # elevated above deck
        bottom[4,0,1]=1.5         # outside task corridor
        supported=core.support_on_top(bottom,force,torch.full((6,),.3),1.,6.)
        self.assertEqual(supported.flatten().tolist(),[False]*5+[True])
        frames=torch.zeros(6,1);paid=torch.zeros(6,1,dtype=torch.bool)
        for _ in range(4):frames,paid,event,confirmed=core.confirmed_support_credit(
            supported,frames,paid,torch.tensor([True,True,True,True,True,False]),.02,.06)
        self.assertFalse(confirmed.any());self.assertFalse(paid.any())

    def test_rear_progress_can_start_with_one_confirmed_front_support(self):
        supported=torch.tensor([[True,False],[False,True],[False,False],[True,True]])
        paid=torch.tensor([[True,False],[True,False],[True,True],[True,True]])
        enabled=core.rear_follow_enabled(supported,paid,torch.tensor([False,False,False,True]),torch.ones(4,dtype=torch.bool))
        self.assertEqual(enabled.tolist(),[True,False,False,False])

    def test_real_state_accepts_deck_support_and_preserves_once_only_credit(self):
        runtime=ROOT/'v11_high_platform.py';cfgpath=ROOT/'v11_high_platform_cfg.py'
        cfg_node=next(n for n in ast.parse(cfgpath.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='SinglePlatformCfg')
        cfg_ns={'configclass':lambda c:c,'HEIGHTS':core.HEIGHTS}
        exec(compile(ast.Module(body=[cfg_node],type_ignores=[]),str(cfgpath),'exec'),cfg_ns)
        cfg=cfg_ns['SinglePlatformCfg']();cfg.first_column=1
        class Scene(SimpleNamespace):
            def __getitem__(self,k):return getattr(self,k)
        names=['fl_wheel','fr_wheel','hl_wheel','hr_wheel','hl_hipy','hr_hipy']
        def find_body(name,preserve_order=False):
            requested=[name] if isinstance(name,str) else name
            return [names.index(x) for x in requested],requested
        robot=SimpleNamespace(find_bodies=find_body,find_joints=lambda names,preserve_order:(list(range(8)),names))
        robot.data=SimpleNamespace(body_pos_w=torch.tensor([[[1.3,0.,.34]]*6]*2),
            root_pos_w=torch.tensor([[1.8,0.,.8]]*2),root_quat_w=torch.tensor([[1.,0.,0.,0.]]*2),projected_gravity_b=torch.tensor([[0.,0.,-1.]]*2),
            joint_pos=torch.zeros(2,8),default_joint_pos=torch.zeros(2,8),root_lin_vel_b=torch.tensor([[.6,0.,0.]]*2),
            root_lin_vel_w=torch.tensor([[.6,0.,0.]]*2),root_ang_vel_b=torch.zeros(2,3))
        sensor=SimpleNamespace(find_bodies=find_body,data=SimpleNamespace(net_forces_w=torch.tensor([[[0.,0.,40.]]*4]*2)))
        env=SimpleNamespace(num_envs=2,device='cpu',common_step_counter=0,step_dt=.02,episode_length_buf=torch.zeros(2,dtype=torch.long),
            cfg=SimpleNamespace(single_platform=cfg),command_manager=SimpleNamespace(get_command=lambda _:torch.tensor([[.6,0.,0.]]*2)),
            scene=Scene(robot=robot,sensors={'contact_forces':sensor},env_origins=torch.zeros(2,3),
                terrain=SimpleNamespace(terrain_types=torch.tensor([1,0]),terrain_levels=torch.zeros(2,dtype=torch.long),
                    cfg=SimpleNamespace(terrain_generator=SimpleNamespace(num_rows=11)))))
        route={'levels':torch.zeros(2,dtype=torch.long),'unlocked':True,'episode_steps':torch.zeros(2,dtype=torch.long),
               'counted_step':torch.full((2,),-1),'start_xy':torch.zeros(2,2)}
        ns={'torch':torch,'core':core,'route_state':lambda _:route,'mask':lambda _:torch.tensor([True,False])}
        nodes=[n for n in ast.parse(runtime.read_text()).body if isinstance(n,ast.FunctionDef) and n.name in ('state','failure_settlement','success_reward','clear_ledge_state')]
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(runtime),'exec'),ns)
        front=rear=four=0
        for i in range(1,16):
            env.common_step_counter=i;env.episode_length_buf[:]=i
            s=ns['state'](env)
            front+=int(s['front_support_event'].sum());rear+=int(s['rear_support_event'].sum());four+=int(s['events'][:,5].sum())
            self.assertIs(ns['state'](env),s)
        self.assertFalse(s['crossed'].any())  # never had an airborne crossing
        self.assertEqual((front,rear,four),(2,2,1))
        self.assertEqual(s['front'].tolist(),[True,False]);self.assertEqual(s['top'].tolist(),[True,False])
        self.assertTrue(s['support_rejected_by_legacy_sweep'][0].all())
        self.assertEqual(s['rear_support_event'].shape,(2,2))
        # Route completion must not depend on posture or the old quality chain.
        env.termination_manager=SimpleNamespace(terminated=torch.tensor([True,True]),time_outs=torch.zeros(2,dtype=torch.bool))
        robot.data.root_pos_w[0,0]=4.2;robot.data.root_pos_w[0,2]=.3
        robot.data.projected_gravity_b[0]=torch.tensor([.4,0.,-.9])
        env.common_step_counter=16;env.episode_length_buf[:]=16
        s=ns['state'](env)
        self.assertTrue(s['success'][0]);self.assertFalse(s['quality_success'][0])
        self.assertTrue(s['success_event'][0])
        self.assertEqual(ns['failure_settlement'](env).sum(),0)
        self.assertGreater(ns['success_reward'](env)[0],0)
        env.common_step_counter=17;env.episode_length_buf[:]=17
        s=ns['state'](env);self.assertFalse(s['success_event'].any())
        robot.data.root_pos_w[0,0]=2.
        env.common_step_counter=18;env.episode_length_buf[:]=18
        s=ns['state'](env)
        self.assertFalse(s['success'][0]);self.assertTrue(s['route_reward_paid'][0])
        self.assertAlmostEqual(ns['failure_settlement'](env)[0].item()*env.step_dt,-1.)
        # Run the real recovery ledger through sustained stable deck travel.
        # The non-platform sample is identical physically but receives no bonus.
        robot.data.root_pos_w[:,2]=.8
        robot.data.projected_gravity_b[:]=torch.tensor([0.,0.,-1.])
        env.termination_manager.terminated[:]=False
        recovery_events=0
        for i in range(19,160):
            env.common_step_counter=i;env.episode_length_buf[:]=i
            robot.data.root_pos_w[:,0]=2.+(i-19)*.012
            s=ns['state'](env)
            recovery_events+=int(s['stable_event'][0])
            self.assertFalse(s['stable_event'][1])
            if i<38:self.assertFalse(s['stable_event'][0])
        self.assertEqual(recovery_events,1)
        self.assertTrue(s['stable_paid'][0])
        # Exercise actual partial reset; new ledgers must not leak to next episode.
        import sys
        from unittest.mock import patch
        node=next(n for n in ast.parse(runtime.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='reset')
        ns['__package__']='hp_style_test'
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(runtime),'exec'),ns)
        route['reserved']=torch.tensor([True,False]);route['original_types']=torch.tensor([1,0])
        env.scene.terrain.env_origins=torch.zeros(2,3)
        env.scene.terrain.terrain_origins=torch.zeros(11,2,3)
        robot.data.default_root_state=torch.zeros(2,13)
        robot.write_root_pose_to_sim=lambda pose,ids:None
        robot.write_root_velocity_to_sim=lambda vel,ids:None
        s['stable_paid'][1]=True;s['wall_latched'][:]=True;s['front_phi'][:]=1
        with patch.dict(sys.modules,{'hp_style_test.tasks.manager_based.locomotion.velocity.mdp.events':
                SimpleNamespace(v10_reset_root_state_stair_conditioned=lambda *a,**kw:None)}):
            ns['reset'](env,torch.tensor([0]))
        self.assertFalse(s['stable_paid'][0]);self.assertTrue(s['stable_paid'][1])
        self.assertFalse(s['wall_latched'][0].any());self.assertTrue(s['wall_latched'][1].all())
        self.assertEqual(s['front_phi'][0].sum(),0);self.assertEqual(s['front_phi'][1].sum(),4)
        # Double-ledge transition retains the first recovery outcome, never pays
        # route completion at the single-ledge 4m mark, and resets stage credits.
        env.scene.terrain.terrain_types[0]=98
        s['top'][0]=True;s['stable_paid'][0]=True
        s['front_phi'][0]=.5;s['style_valid'][0]=True
        robot.data.root_pos_w[0]=torch.tensor([3.49,0.,.80])
        env.common_step_counter=160;env.episode_length_buf[:]=160
        s=ns['state'](env);self.assertEqual(s['ledge_index'][0],0)
        s['top'][0]=True;s['stable_paid'][0]=True
        robot.data.root_pos_w[0,0]=3.51
        env.common_step_counter=161;env.episode_length_buf[:]=161
        s=ns['state'](env)
        self.assertEqual(s['ledge_index'][0],1)
        self.assertTrue(s['first_ledge_top'][0]);self.assertTrue(s['first_ledge_recovered'][0])
        self.assertFalse(s['stable_paid'][0]);self.assertFalse(s['success'][0])
        self.assertFalse(s['wall_impact'][0])  # no teleport-derived impact
        robot.data.root_pos_w[0]=torch.tensor([4.2,0.,1.05])
        env.common_step_counter=162;env.episode_length_buf[:]=162
        self.assertFalse(ns['state'](env)['success'][0])
        robot.data.body_pos_w[0,:,0]=5.;robot.data.body_pos_w[0,:,2]=.59
        robot.data.root_pos_w[0]=torch.tensor([5.4,0.,1.05])
        for i in range(163,176):
            env.common_step_counter=i;env.episode_length_buf[:]=i;s=ns['state'](env)
        self.assertTrue(s['top'][0]);self.assertTrue(s['success'][0])
        s['first_ledge_recovered'][0]=False
        env.common_step_counter=176;env.episode_length_buf[:]=176
        self.assertFalse(ns['state'](env)['success'][0])

    def test_platform_phases_do_not_leak_to_other_terrain(self):
        phase=core.platform_phase(torch.tensor([0,0,1,1,1,1],dtype=torch.bool),torch.tensor([0,0,0,1,1,1],dtype=torch.bool),
            torch.tensor([0,0,0,0,1,1],dtype=torch.bool),torch.tensor([0,1,1,1,1,1],dtype=torch.bool),torch.tensor([1,1,1,1,1,0],dtype=torch.bool))
        self.assertEqual(phase.tolist(),[0,1,2,3,4,-1])

if __name__=='__main__':unittest.main(verbosity=2)
