"""Native stair credit and physical handoff regressions, without Isaac imports."""
import importlib.util
import sys
import ast
from pathlib import Path
from types import SimpleNamespace as NS, ModuleType
from unittest.mock import patch
import unittest
import torch
import test_v11_stair_target_integration as original

ROOT=Path(__file__).resolve().parents[2]
PKG=ROOT/'source/rl_training/rl_training'


def transition():
    spec=importlib.util.spec_from_file_location('rl_training.credit_transfer',PKG/'v11_platform_transition.py')
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    value.__package__='rl_training'
    return value


class CreditTests(unittest.TestCase):
    def test_descent_feedback_prefers_landing_over_high_B2_flight(self):
        tr=transition()
        xy=torch.tensor([[[1.15,0.],[.5,0.]]]);armed=torch.zeros(1,2,dtype=torch.bool)
        def step(z,previous=0.,ready=False,x=1.15,done=False):
            points=xy.clone();points[0,0,0]=x
            return tr.b1_descent_potential(points,torch.tensor([[z,0.]]),torch.tensor([1.1]),torch.tensor([1.2]),
                torch.tensor([-.4]),torch.tensor([.4]),torch.tensor([.18]),torch.tensor([True]),torch.tensor([True]),
                armed,torch.tensor([previous]),torch.tensor([ready]),torch.tensor([done]),torch.tensor([False]))
        armed,phi,ready,delta=step(.40)
        self.assertEqual(float(delta),0.) # acquire without paying for crossing
        self.assertGreater(float(step(.30,float(phi),True)[3]),0.)
        self.assertLess(float(step(.45,float(phi),True)[3]),0.)
        self.assertLessEqual(float(step(.40,float(phi),True)[3]),0.)
        self.assertEqual(float(step(.36,float(phi),True,x=1.45)[1]),0.) # B2 receives none
        # Closed lowering/lifting cycle has no positive discounted payoff.
        low=step(.30,float(phi),True);high=step(.40,float(low[1]),True)
        self.assertLessEqual(float(low[3]+.99*high[3]),0.)

    def test_native_descent_feedback_resync_zeroes_potential_and_episode_resets(self):
        f=self.fixture();f.env.cfg.v11_platform_transition=NS(b1_descent_feedback=True)
        f.step();f.asset.data.body_pos_w[0,0,0]=1.15;f.asset.data.body_pos_w[0,0,2]=.49
        s=f.step();self.assertTrue(s['b1_descent_ready']);self.assertGreater(float(s['b1_descent_phi']),0.)
        f.asset.data.body_pos_w[0,0,2]=.39;s=f.step();self.assertGreater(float(s['b1_descent_delta']),0.)
        f.asset.data.body_pos_w[0,:2,0]=1.45;f.asset.data.body_pos_w[0,:2,2]=.45
        for _ in range(4):s=f.step()
        self.assertEqual(float(s['b1_descent_phi']),0.);self.assertTrue(s['first_tread_window'])
        f.env.episode_length_buf[:]=0;f.risers['valid'][:]=False;s=f.step()
        self.assertFalse(s['b1_descent_ready']);self.assertFalse(s['b1_descent_armed'].any())

    def test_first_progress_gate_survives_bypass_resync_scan_loss_and_resets(self):
        f=self.fixture();tr=transition();s=f.step()
        self.assertTrue(s['first_tread_window'],'must arm on initial target acquisition')
        f.asset.data.body_pos_w[0,:2,0]=1.45;f.asset.data.body_pos_w[0,:2,2]=.45
        for _ in range(6):
            s=f.step()
            self.assertFalse(s['first_tread_completed'])
            self.assertEqual(float(tr.b1_route_progress_credit(s['first_tread_window'],s['entry_bypass_event'])),0.)
        self.assertTrue(s['sequence_started'])
        f.risers['valid'][:]=False
        for _ in range(6):
            s=f.step();self.assertTrue(s['first_tread_window'])
        f.env.episode_length_buf[:]=0;s=f.step()
        self.assertFalse(s['first_tread_window'])

    def test_route_progress_credit_window_suppresses_only_added_progress(self):
        tr=transition();window=torch.tensor([True,True,False,False])
        bypass=torch.tensor([False,True,False,False])
        torch.testing.assert_close(tr.b1_route_progress_credit(window,bypass),torch.tensor([0.,0.,1.,1.]))

    def test_first_swing_toward_B2_is_penalized_once_but_B1_swing_is_not(self):
        tr=transition();previous=torch.tensor([[.4,.4],[.4,.4],[.4,.4],[.4,.4],[.4,.4]])
        gap=torch.tensor([[.08,.3],[.05,.3],[.05,.3],[.05,.3],[.05,.3]])
        valid=torch.ones(5,2,dtype=torch.bool);bottom=torch.full((5,2),.23)
        upper=torch.full((5,),.18);vz=torch.full((5,2),.2);normal=torch.zeros(5,2)
        active=torch.tensor([True,True,True,False,True]);bottom[2]=.18;vz[4]=0.
        force=torch.cat((torch.zeros(5,2,2),normal[...,None]),dim=-1)
        event=tr.first_swing_b2_commit_event(valid,gap,bottom,upper,force,active)
        self.assertEqual(event.tolist(),[True,True,False,False,True])
        # Detect apex-before-edge: low wheel at first crossing, lifted wheel on
        # the following sample while already beyond the B1 landing boundary.
        gap=torch.tensor([[.08,.3]]);bottom=torch.tensor([[.18,.18]])
        none=tr.first_swing_b2_commit_event(valid[:1],gap,bottom,upper[:1],force[:1],active[:1])
        self.assertFalse(none.item())
        gap=torch.tensor([[.07,.3]]);bottom=torch.tensor([[.23,.18]])
        later=tr.first_swing_b2_commit_event(valid[:1],gap,bottom,upper[:1],force[:1],active[:1])
        self.assertTrue(later.item())
        # Verified higher-tread support also confirms commitment after apex.
        force[2,0,2]=20.
        loaded=tr.first_swing_b2_commit_event(valid[2:3],gap[:1],torch.tensor([[.36,.18]]),
            torch.tensor([.18]),force[2:3],torch.tensor([True]))
        self.assertTrue(loaded.item())

    def test_B1_support_credit_allows_continuous_forward_rolling(self):
        tr=transition();previous=torch.full((1,2),.18);valid=torch.ones(1,2,dtype=torch.bool)
        frames=torch.zeros(1,2,dtype=torch.long);best=torch.zeros(1);load=best.clone();total=0.
        forces=torch.zeros(1,2,3);forces[:,:,2]=20.
        # 0.8 m/s at 50 Hz; no stationary-wheel requirement or velocity cap.
        for x in (1.12,1.136,1.152):
            result=tr.b1_placement_support_update(torch.tensor([[[x,0.],[x,0.]]]),torch.full((1,2),.18),forces,
                torch.tensor([1.1]),torch.tensor([1.2]),torch.tensor([-.4]),torch.tensor([.4]),torch.tensor([.18]),
                torch.tensor([True]),torch.tensor([True]),previous,valid,frames,best,load,3)
            previous,valid,frames,best,load,_,credit=result;total+=float(credit)
        self.assertAlmostEqual(total,1.)

    def test_b1_placement_rejects_B2_high_flight_missing_boundary_and_wall_force(self):
        tr=transition();n=5
        xy=torch.tensor([[[1.15,0.],[1.15,0.]]]).repeat(n,1,1)
        xy[1,:,0]=1.45
        z=torch.full((n,2),.20);z[2]=.36
        force=torch.zeros(n,2,3);force[:,:,2]=20.;force[4,:,0]=100.
        valid=torch.tensor([True,True,True,False,True]);active=torch.ones(n,dtype=torch.bool)
        args=(xy,z,force,torch.full((n,),1.10),torch.full((n,),1.20),torch.full((n,),-.4),torch.full((n,),.4),
              torch.full((n,),.18),valid,active)
        r=tr.b1_placement_support_update(*args,z+.02,torch.ones(n,2,dtype=torch.bool),
            torch.zeros(n,2,dtype=torch.long),torch.zeros(n),torch.zeros(n),3)
        self.assertGreater(float(r[5][0]),0.)
        self.assertEqual(float(r[5][1:4].sum()),0.)
        self.assertEqual(float(r[6].sum()),0.,'single touch cannot earn load reward')
        r2=tr.b1_placement_support_update(*args,r[0],r[1],r[2],r[3],r[4],3)
        self.assertGreater(float(r2[6][0]),0.)
        self.assertEqual(float(r2[6][1:].sum()),0.)
        self.assertEqual(float(r2[5].sum()),0.,'standing still cannot repeat placement credit')
        for _ in range(8):r2=tr.b1_placement_support_update(*args,r2[0],r2[1],r2[2],r2[3],r2[4],3)
        self.assertEqual(float(r2[6].sum()),0.)
        self.assertEqual(float(r2[4][0]),1.)

    def test_native_B1_load_not_B2_and_reset_clears_ledger(self):
        f=self.fixture();f.step()
        f.asset.data.body_pos_w[0,:2,0]=1.15;f.asset.data.body_pos_w[0,:2,2]=.27
        s=f.step();self.assertEqual(float(s['b1_load_delta']),0.)
        s=f.step();self.assertGreater(float(s['b1_load_delta']),0.)
        f.asset.data.body_pos_w[0,:2,0]=1.45;f.asset.data.body_pos_w[0,:2,2]=.45
        for _ in range(4):s=f.step();self.assertEqual(float(s['b1_load_delta']),0.)
        f.env.episode_length_buf[:]=0;f.risers['valid'][:]=False;s=f.step()
        self.assertEqual(float(s['b1_load_best']),0.);self.assertEqual(float(s['b1_placement_best']),0.)



    def test_speed_tracking_wrappers_match_reference_and_progress_has_local_gate(self):
        """Use the configured linear scale at ascent edges and preserve reference yaw."""
        baseline=ROOT/'artifacts/stair_rollback_platform_heading_20261120/baseline_flat/v11_platform_transition.py'
        names={'posture_track_linear','posture_track_yaw','posture_forward_progress'}
        def functions(path):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(path.read_text(encoding='utf8')).body
                    if isinstance(n,ast.FunctionDef) and n.name in names}
        old=functions(baseline);new=functions(PKG/'v11_platform_transition.py')
        self.assertEqual(old['posture_track_yaw'],new['posture_track_yaw'])
        tr=transition()
        state=dict(ascent=torch.tensor([True,True,False]),edge_visible=torch.tensor([True,False,True]))
        env=NS(cfg=NS(v11_platform_transition=NS(ascent_speed_track_scale=.90)))
        rewards=NS(track_lin_vel_xy_exp=lambda env,**kwargs:torch.ones(3))
        with patch.dict(sys.modules,{'rl_training.tasks.manager_based.locomotion.velocity.mdp.rewards':rewards}), patch.object(
                tr,'transition_state',return_value=state), patch.object(
                tr,'descent_stance_quality',return_value=torch.tensor([1.,1.,.6])):
            torch.testing.assert_close(tr.posture_track_linear(env),torch.tensor([.9,1.,.6]))
        self.assertIn('b1_route_progress_credit',new['posture_forward_progress'])
        self.assertIn("attr='ones_like'",new['posture_forward_progress'])
        config=PKG/'tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_platform_foundation_env_cfg.py'
        self.assertNotIn('transition_first_approach',config.read_text(encoding='utf8'))
        self.assertIn('func=transition.first_lead_l1_reward, weight=2.0',config.read_text(encoding='utf8'))
        self.assertIn('transition.first_tread_bypass_cost, weight=-.75',config.read_text(encoding='utf8'))
        self.assertIn('transition.b1_placement_reward, weight=.25',config.read_text(encoding='utf8'))
        self.assertIn('transition.b1_load_reward, weight=.5',config.read_text(encoding='utf8'))

    def fixture(self):
        f=original.TargetIntegrationTests();f.setUp();self.addCleanup(f.doCleanups)
        f.env.cfg.v11_perception.enable_stair_credit_repair=True;f.env.step_dt=.02
        return f

    def test_bilateral_B1_support_gets_credit_but_joint_liftoff_still_costs(self):
        f=self.fixture();tr=transition();f.step();s=f.env._v11_landing
        s['clearance'][:]=True;s['crossing_clearance_ok'][:]=True
        f.asset.data.body_pos_w[0,:2,0]=1.15;f.asset.data.body_pos_w[0,:2,2]=.27
        module=NS(v11_state=lambda *a,**kw:{'landing':s})
        total=0.
        with patch.dict('sys.modules',{'rl_training.tasks.manager_based.locomotion.velocity.mdp.v11_continuous':module}):
            for _ in range(4):
                s=f.step()
                total+=float(tr.first_lead_l1_reward(f.env,object())*2.0*f.env.step_dt)
                total+=float(tr.post_l1_physical_completion_reward(f.env,object())*f.env.step_dt)
        self.assertAlmostEqual(total,2.0)
        self.assertTrue(s['first_tread_completed'])
        self.assertFalse(s['first_tread_window'],'true B1 support releases route progress')
        self.assertTrue(tr.simultaneous_front_liftoff(torch.zeros(1,2,3),torch.full((1,2),.2)).item())


    def test_resync_never_finishes_B1_or_grants_exit_success(self):
        f=self.fixture();tr=transition();f.step()
        f.asset.data.body_pos_w[0,:2,0]=1.1;f.asset.data.body_pos_w[0,:2,2]=.45
        for _ in range(3):s=f.step()
        self.assertTrue(s['sequence_started']);self.assertFalse(s['first_tread_completed'])
        f.risers['valid'][:]=False
        f.asset.data.body_pos_w[0,:4,0]=1.5;f.asset.data.body_pos_w[0,:4,2]=.45
        for _ in range(30):s=f.step()
        self.assertFalse(s['platform_confirmed'],'resync cannot earn a successful staircase exit')




class TransferTests(unittest.TestCase):
    def test_four_contacts_do_not_validate_compact_or_low_body_support(self):
        tr=transition()
        xy=torch.tensor([[[.4,.2],[.4,-.2],[-.4,.2],[-.4,-.2]]]).repeat(6,1,1)
        xy[1,2:,0]=.2  # front/rear wheels only 20 cm apart
        xy[2,:,1]*=.1  # collapsed lateral footprint
        xy[3,:,0]+=1.  # root outside the support footprint
        xy[5,:2,0]=.2;xy[5,2:,0]=-.2  # 40 cm span, below quadruped stance minimum
        forces=torch.zeros(6,4,3);forces[:,:,2]=15.
        valid,_,_,_,cost=tr.four_wheel_support_quality(xy,forces,torch.ones(6,dtype=torch.bool),
            torch.zeros(6),.02,clearance=torch.tensor([.5,.5,.5,.5,.30,.5]),clearance_valid=torch.ones(6,dtype=torch.bool))
        self.assertEqual(valid.tolist(),[True,False,False,False,False,False])
        self.assertEqual(float(cost[0]),0.);self.assertTrue((cost[1:]>0).all())

    def test_four_support_allows_brief_swing_but_not_prolonged_or_wall_contact(self):
        tr=transition();xy=torch.tensor([[[.4,.2],[.4,-.2],[-.4,.2],[-.4,-.2]]]).repeat(3,1,1)
        forces=torch.zeros(3,4,3);forces[:,:,2]=15.
        forces[0,0]=0.;forces[1,0,0]=100.;age=torch.zeros(3)
        active=torch.tensor([True,True,False])
        valid,_,_,age,cost=tr.four_wheel_support_quality(xy,forces,active,age,.02)
        self.assertFalse(valid.any());self.assertEqual(float(cost.sum()),0.)
        for _ in range(35):valid,_,_,age,cost=tr.four_wheel_support_quality(xy,forces,active,age,.02)
        torch.testing.assert_close(cost,torch.tensor([1.,1.,0.]))
        forces[0,0,2]=15.;forces[1,0,0]=0.
        valid,_,_,age,cost=tr.four_wheel_support_quality(xy,forces,active,age,.02)
        self.assertEqual(valid.tolist(),[True,True,False]);self.assertEqual(float(age.sum()),0.)

    def test_native_transition_covers_first_front_scan_loss_relanding_and_reset(self):
        tr=transition()
        path=PKG/'tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20/v11_platform_foundation_env_cfg.py'
        node=next(n for n in ast.parse(path.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='V11PlatformTransitionCfg')
        scope={'configclass':lambda c:c}
        exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
        cfg=scope['V11PlatformTransitionCfg']()
        names=['fl_wheel','fr_wheel','hl_wheel','hr_wheel','hl_hipy','hr_hipy','hl_knee','hr_knee']
        def find(query,**kw):
            selected=[query] if isinstance(query,str) else query
            return [names.index(n) for n in selected],selected
        pos=torch.tensor([[[.4,.16,.09],[.4,-.16,.27],[-.5,.16,.27],[-.5,-.16,.27],
                           [0.,.1,.6],[0.,-.1,.6],[-.3,.1,.58],[-.3,-.1,.58]]])
        robot=NS(find_bodies=find,find_joints=lambda q,**kw:(list(range(len(q))),q),data=NS(
            root_pos_w=torch.tensor([[0.,0.,.65]]),root_quat_w=torch.tensor([[1.,0.,0.,0.]]),
            projected_gravity_b=torch.tensor([[0.,0.,-1.]]),body_pos_w=pos,
            joint_pos=torch.zeros(1,8),default_joint_pos=torch.zeros(1,8)))
        forces=torch.zeros(1,8,3);forces[0,:4,2]=15.
        sensor=NS(find_bodies=find,data=NS(net_forces_w=forces))
        class Scene(dict):pass
        scene=Scene(robot=robot);scene.terrain=NS(terrain_types=torch.tensor([1]));scene.sensors={'contact_forces':sensor}
        perception=NS(stair_terrain_type_ids=(0,1),ascending_stair_terrain_type_ids=(0,),incline_terrain_type_ids=(),
            wheel_radius=.09,front_margin=.01,upper_support_tolerance=.04,descent_rear_support_confirmation_frames=3,
            descent_front_support_confirmation_frames=3)
        env=NS(num_envs=1,device='cpu',common_step_counter=0,step_dt=.02,scene=scene,
            cfg=NS(v11_platform_transition=cfg,v11_perception=perception))
        flag=lambda x:torch.tensor([x])
        down=dict(target_active=flag(True),front_complete=flag(False),rear_complete=flag(False),
            front_support_steps=torch.tensor([[3,0]]),reference_world_xy=torch.zeros(1,2),
            target_lower_z=torch.zeros(1),completion_event=flag(False))
        edges=dict(up=flag(False),down=flag(True),blocked=flag(False))
        landing=dict(target_active=flag(False),target_lost_steps=torch.zeros(1,dtype=torch.long))
        base=dict(descent=down,landing=landing,transition_edges=edges)
        pkg=ModuleType('rl_training');pkg.__path__=[]
        with patch.dict('sys.modules',{'rl_training':pkg,
                'rl_training.tasks.manager_based.locomotion.velocity.mdp.v11_continuous':NS(v11_state=lambda _:base)}):
            def step():
                env.common_step_counter+=1
                return tr.transition_state(env)
            s=step();self.assertTrue(s['follow_pending'].all(),'one confirmed front must arm rear transfer')
            edges['down'][:]=False;edges['blocked'][:]=True;down['target_active'][:]=False
            forces[0,2:4,2]=0.
            for _ in range(35):s=step()
            self.assertTrue(s['rear_active']);self.assertGreater(float(s['rear_swing_cost']),0.)
            self.assertEqual(float(s['level_recovery']),0.)
            # Repeated reward reads must not advance time/debounce counters.
            age=s['follow_age'].clone();self.assertIs(tr.transition_state(env),s)
            torch.testing.assert_close(s['follow_age'],age)
            edges['blocked'][:]=False
            pos[0,:4,2]=.09;pos[0,2:4,0]=.2;pos[0,:2,0]=.7
            robot.data.root_pos_w[0,0]=.4;forces[0,:4,2]=15.
            for _ in range(3):s=step()
            self.assertFalse(s['follow_pending'].any());self.assertEqual(float(s['level_recovery']),0.)
            for _ in range(8):s=step()
            self.assertGreater(float(s['level_recovery']),0.);self.assertFalse(s['rear_active'])
            tr.reset_transition(env,torch.tensor([0]))
            self.assertFalse(s['follow_known']);self.assertFalse(s['descent_completed_seen'])
            self.assertEqual(float(s['follow_age'].sum()),0.)

    def test_unloaded_follow_has_grace_relaxed_pose_and_no_stance_penalty(self):
        tr=transition();pending=torch.ones(4,2,dtype=torch.bool);loaded=torch.zeros_like(pending);loaded[3]=True
        age=torch.tensor([[.2,.2],[.8,.8],[.8,.8],[.8,.8]])
        knee=torch.tensor([[20.,20.],[20.,20.],[90.,90.],[20.,20.]])
        thigh=torch.full((4,2),40.);reach=torch.zeros(4,2);valid=torch.ones_like(pending)
        cost=tr.unloaded_rear_pose_cost(pending,loaded,age,knee,valid,thigh,valid,reach)
        torch.testing.assert_close(cost,torch.tensor([0.,1.,0.,0.]))
        cost=tr.unloaded_rear_pose_cost(torch.zeros_like(pending),loaded,age,knee,valid,thigh,valid,reach)
        self.assertEqual(float(cost.sum()),0.)

    def test_each_rear_must_confirm_lower_support_and_scan_loss_keeps_target(self):
        tr=transition();pending=torch.zeros(1,2,dtype=torch.bool);ref=torch.zeros(1,2);lower=torch.zeros(1)
        known=torch.tensor([False]);frames=torch.zeros(1,2,dtype=torch.long);age=torch.zeros(1,2)
        def step(candidate,xy,z,loaded):
            nonlocal pending,ref,lower,known,frames,age
            pending,ref,lower,known,frames,age=tr.advance_rear_handoff(pending,ref,lower,known,frames,age,
                torch.tensor([True]),torch.tensor([candidate]),torch.tensor([[1.,0.]]),torch.zeros(1),
                torch.tensor([xy]),torch.tensor([z]),torch.tensor([loaded]),torch.tensor([[1.,0.]]),.02)
        step(True,[[.5,0.],[.5,0.]],[.18,.18],[True,True])
        self.assertTrue(pending.all())
        for _ in range(5):step(False,[[1.2,0.],[.5,0.]],[0.,.18],[True,False])
        self.assertEqual(pending.tolist(),[[False,True]])
        self.assertGreater(float(age[0,1]),0.)
        for _ in range(3):step(False,[[1.2,0.],[1.2,0.]],[0.,0.],[True,True])
        self.assertFalse(pending.any())
        step(True,[[1.2,0.],[1.2,0.]],[0.,0.],[True,True])
        self.assertFalse(pending.any(),'same face cannot restart a completed transfer')

    def test_knee_only_or_unloaded_risk_also_reduces_linear_quality(self):
        tr=transition()
        s=dict(descent=torch.tensor([True,True,False]),knee_active=torch.tensor([True,True,False]),
            thigh_valid=torch.ones(3,2,dtype=torch.bool),thigh_cost=torch.zeros(3,2),
            descent_body_cost=torch.zeros(3),knee_cost=torch.tensor([4.,0.,0.]),
            rear_active=torch.tensor([True,True,False]),rear_reach=torch.zeros(3,2),pitch_cost=torch.zeros(3),
            descent_compaction_cost=torch.zeros(3),rear_swing_cost=torch.tensor([0.,1.,0.]))
        tr.transition_state=lambda _:s
        env=NS(cfg=NS(v11_platform_transition=NS(stair_credit_transfer_repair=True,tracking_floor=.25,
            rear_free_reach_m=.25,rear_reach_scale_m=.15)))
        value=tr.descent_stance_quality(env)
        self.assertLess(float(value[0]),.3);self.assertLess(float(value[1]),.6);self.assertEqual(float(value[2]),1.)


if __name__=='__main__':unittest.main(verbosity=2)
