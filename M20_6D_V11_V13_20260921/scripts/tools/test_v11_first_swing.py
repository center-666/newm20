"""First-swing lifecycle, event accounting and height-envelope CPU tests."""
import importlib.util
from pathlib import Path
import unittest
import torch
from types import SimpleNamespace as NS
from unittest.mock import patch
import test_v11_stair_target_integration as native

ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('swing',ROOT/'source/rl_training/rl_training/v11_first_swing.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


class Tests(unittest.TestCase):
    def test_tread_rays_reject_holes_missing_and_wrong_height(self):
        xx,yy=torch.meshgrid(torch.tensor([1.1,1.15,1.2]),torch.tensor([-.25,-.15,.15,.25]),indexing='ij')
        points=torch.stack((xx,yy,torch.full_like(xx,.18)),-1)[None].repeat(4,1,1,1)
        points[1,:,:2,2]=0.;points[2,:,2:,2]=float('nan');points[3,:,:,2]=.36
        xy=torch.tensor([[[1.15,.2],[1.15,-.2]]]).repeat(4,1,1)
        result=m.tread_evidence(points,xy,torch.full((4,),1.),torch.full((4,),1.3),torch.full((4,),.18),torch.ones(4,dtype=torch.bool))
        self.assertEqual(result.tolist(),[[True,True],[True,False],[False,True],[False,False]])

    def test_native_B1_both_sides_pay_and_unlock_without_clearance_history(self):
        for side in [0,1]:
            f=native.TargetIntegrationTests();f.setUp()
            try:
                f.env.step_dt=.02;f.env.cfg.v11_perception.enable_stair_credit_repair=True
                f.env.cfg.v11_platform_transition=NS(b1_surface_credit=True,first_swing_envelope=True,
                    first_swing_pre_clearance_m=.12,first_swing_post_clearance_m=.06,
                    first_swing_height_scale_m=.10,first_swing_B1_reward=2.,first_swing_B2_cost=1.5)
                xx,yy=torch.meshgrid(torch.tensor([1.1,1.15,1.2]),torch.tensor([-.25,-.15,.15,.25]),indexing='ij')
                f.env._v11_b1_evidence_points=torch.stack((xx,yy,torch.full_like(xx,.18)),-1)[None]
                f.risers['riser_y'][:]=.2
                f.asset.data.body_pos_w[0,:2,1]=torch.tensor([.2,-.2])
                with patch.dict('sys.modules',{'rl_training.v11_first_swing':m}):
                    f.step()
                    f.asset.data.body_pos_w[0,side,2]=.15
                    f.env.scene.sensors['contact_forces'].data.net_forces_w[0,side,2]=0.
                    f.step()
                    f.asset.data.body_pos_w[0,side,0]=1.15;f.asset.data.body_pos_w[0,side,2]=.27
                    f.env.scene.sensors['contact_forces'].data.net_forces_w[0,side,2]=20.
                    hits=paid=0
                    for _ in range(3):
                        s=f.step();hits+=int(s['first_completion_event']);paid+=float(f.env._v11_first_swing['landing_reward'])
                    self.assertEqual(hits,1);self.assertEqual(paid,2.)
                    self.assertTrue(s['first_tread_completed']);self.assertFalse(s['first_tread_window'])
                    self.assertFalse(s['clearance'].any(),'successful support did not fabricate clearance history')
                    f.env.episode_length_buf[:]=0;f.risers['valid'][:]=False;f.step()
                    self.assertFalse(f.env._v11_first_swing['started'])
            finally:f.doCleanups()

    def setUp(self):self.s=m.initialize(1,'cpu')
    def step(self,x=.5,z=0.,load=True,active=True,side=0,face=1.):
        xy=torch.tensor([[[.5,.1],[.5,-.1]]]);xy[0,side,0]=x
        bottom=torch.zeros(1,2);bottom[0,side]=z
        force=torch.zeros(1,2,3);force[:,:,2]=20.;force[0,side,2]=20. if load else 0.
        return m.update(self.s,xy,bottom,force,torch.tensor([[face,0.]]),torch.tensor([[face+.3,0.]]),
            torch.tensor([0.]),torch.tensor([.18]),torch.tensor([[1.,0.]]),torch.tensor([active]),.02)
    def start(self,side=0):
        self.step(side=side);self.step(x=.7,z=.04,load=False,side=side)
    def test_stationary_airborne_and_other_terrain_do_not_start(self):
        self.step(x=.8,z=.3,load=False);self.assertFalse(self.s['started'])
        self.step();self.step(x=.8,z=.3,load=False,active=False);self.assertFalse(self.s['started'])
    def test_approach_bounce_does_not_consume_first_swing(self):
        self.step(x=.2);self.step(x=.25,z=.003,load=False)
        self.assertFalse(self.s['started'])
        self.step();self.step(x=.7,z=.005,load=False)
        self.assertFalse(self.s['started'])
        self.step(x=.72,z=.03,load=False);self.assertTrue(self.s['started'])
    def test_B1_confirmation_allows_forward_rolling(self):
        self.start()
        for x in (1.12,1.136,1.152):self.step(x=x,z=.18)
        self.assertTrue(self.s['b1_event']);self.assertEqual(float(self.s['landing_reward']),2.)
    def test_height_grows_with_excess_but_free_clearance_and_later_swings_are_free(self):
        self.start();self.assertTrue(self.s['started'])
        self.step(x=.95,z=.29,load=False);self.assertEqual(float(self.s['height_cost']),0.)
        self.step(x=1.12,z=.29,load=False);small=float(self.s['height_cost']);self.assertGreater(small,0.)
        self.step(x=1.12,z=.5,load=False);self.assertGreater(float(self.s['height_cost']),small)
        self.assertLessEqual(float(self.s['height_cost']),1.)
        for _ in range(3):self.step(x=1.15,z=.18)
        self.assertEqual(float(self.s['landing_reward']),2.)
        self.step(x=1.5,z=.8,load=False);self.assertEqual(float(self.s['height_cost']),0.)
        self.assertEqual(float(self.s['landing_reward']),0.)
    def test_b2_charge_once_after_confirmation_even_when_target_resyncs(self):
        self.start(side=1)
        for i in range(3):
            self.step(x=1.45,z=.36,side=1,face=1.3,active=False)
            self.assertEqual(float(self.s['landing_reward']),-1.5 if i==2 else 0.)
        self.assertTrue(self.s['b2_event'])
        self.step(x=1.45,z=.36,side=1);self.assertEqual(float(self.s['landing_reward']),0.)
    def test_touch_bounce_and_return_cannot_rearm(self):
        self.start();self.step(x=1.15,z=.18);self.step(x=1.15,z=.25,load=False)
        self.assertFalse(self.s['done'])
        for _ in range(3):self.step(x=.8,z=0.)
        self.assertTrue(self.s['return_event']);self.assertEqual(float(self.s['landing_reward']),0.)
        self.step(x=.9,z=.6,load=False);self.assertEqual(float(self.s['height_cost']),0.)
    def test_native_integration_and_episode_reset(self):
        f=native.TargetIntegrationTests();f.setUp();self.addCleanup(f.doCleanups)
        f.env.step_dt=.02;f.env.cfg.v11_perception.enable_stair_credit_repair=True
        f.env.cfg.v11_platform_transition=NS(first_swing_envelope=True,first_swing_pre_clearance_m=.12,
            first_swing_post_clearance_m=.06,first_swing_height_scale_m=.10,first_swing_B1_reward=2.,first_swing_B2_cost=1.5)
        with patch.dict('sys.modules',{'rl_training.v11_first_swing':m}):
            f.step();f.asset.data.body_pos_w[0,0,2]=.15
            f.env.scene.sensors['contact_forces'].data.net_forces_w[0,0,2]=0.
            f.step();self.assertTrue(f.env._v11_first_swing['started'])
            f.env.episode_length_buf[:]=0;f.risers['valid'][:]=False;f.step()
            self.assertFalse(f.env._v11_first_swing['started']);self.assertFalse(f.env._v11_first_swing['done'])

if __name__=='__main__':unittest.main()
