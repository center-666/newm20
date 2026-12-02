"""Native stair credit and physical handoff regressions, without Isaac imports."""
import importlib.util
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
                total+=float(tr.first_lead_l1_reward(f.env,object())*.5*f.env.step_dt)
                total+=float(tr.post_l1_physical_completion_reward(f.env,object())*f.env.step_dt)
        self.assertAlmostEqual(total,.5)
        self.assertTrue(s['first_tread_completed'])
        self.assertTrue(tr.simultaneous_front_liftoff(torch.zeros(1,2,3),torch.full((1,2),.2)).item())

    def test_approach_credit_has_finite_budget_and_cannot_be_replayed(self):
        f=self.fixture();f.step();amount=0.
        for x in (.8,.5,.9,.6,.9,.9):
            f.asset.data.body_pos_w[0,:2,0]=x;s=f.step()
            amount+=float(s['first_approach_delta'])
        self.assertAlmostEqual(amount,1.,places=5)
        self.assertFalse(s['first_tread_completed']);self.assertTrue(s['first_tread_engaged'])
        f.env.episode_length_buf[:]=0;f.risers['valid'][:]=False;s=f.step()
        self.assertEqual(float(s['first_approach_best']),0.)
        self.assertFalse(s['first_tread_engaged'])

    def test_resync_never_finishes_B1_or_reopens_progress(self):
        f=self.fixture();tr=transition();f.step()
        f.asset.data.body_pos_w[0,:2,0]=1.1;f.asset.data.body_pos_w[0,:2,2]=.45
        for _ in range(3):s=f.step()
        self.assertTrue(s['sequence_started']);self.assertFalse(s['first_tread_completed'])
        factor=tr.first_tread_motion_scale(s['first_tread_engaged'],s['first_tread_completed'],
            s['entry_bypass_paid'],torch.tensor([True]),progress=True)
        self.assertEqual(float(factor),0.)
        f.risers['valid'][:]=False
        f.asset.data.body_pos_w[0,:4,0]=1.5;f.asset.data.body_pos_w[0,:4,2]=.45
        for _ in range(30):s=f.step()
        self.assertFalse(s['platform_confirmed'],'resync cannot earn a successful staircase exit')

    def test_spawning_at_takeoff_does_not_pay_unearned_approach(self):
        f=self.fixture();f.asset.data.body_pos_w[0,:2,0]=.95
        for _ in range(5):
            s=f.step();self.assertEqual(float(s['first_approach_delta']),0.)

    def test_motion_scales_isolate_other_terrains_and_release_only_after_B1(self):
        tr=transition();engaged=torch.tensor([False,True,True,True,True])
        complete=torch.tensor([False,False,False,True,False]);failed=torch.tensor([False,False,True,False,True])
        active=torch.tensor([True,True,True,True,False])
        torch.testing.assert_close(tr.first_tread_motion_scale(engaged,complete,failed,active),torch.tensor([1.,.25,.1,1.,1.]))
        torch.testing.assert_close(tr.first_tread_motion_scale(engaged,complete,failed,active,progress=True),torch.tensor([1.,0.,0.,1.,1.]))


class TransferTests(unittest.TestCase):
    def test_four_contacts_do_not_validate_compact_or_low_body_support(self):
        tr=transition()
        xy=torch.tensor([[[.4,.2],[.4,-.2],[-.4,.2],[-.4,-.2]]]).repeat(5,1,1)
        xy[1,2:,0]=.2  # front/rear wheels only 20 cm apart
        xy[2,:,1]*=.1  # collapsed lateral footprint
        xy[3,:,0]+=1.  # root outside the support footprint
        forces=torch.zeros(5,4,3);forces[:,:,2]=15.
        valid,_,_,_,cost=tr.four_wheel_support_quality(xy,forces,torch.ones(5,dtype=torch.bool),
            torch.zeros(5),.02,clearance=torch.tensor([.5,.5,.5,.5,.30]),clearance_valid=torch.ones(5,dtype=torch.bool))
        self.assertEqual(valid.tolist(),[True,False,False,False,False])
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
        pos=torch.tensor([[[.4,.1,.09],[.4,-.1,.27],[-.5,.1,.27],[-.5,-.1,.27],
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
