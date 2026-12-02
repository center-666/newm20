"""Stair entry geometry and Isaac/MuJoCo observation pipeline parity on CPU."""
import ast
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace,ModuleType
from unittest.mock import patch
import unittest
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]
PKG=ROOT/'source/rl_training/rl_training'
spec=importlib.util.spec_from_file_location('entry',PKG/'v11_stair_entry.py')
entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
SIM=ROOT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume'
sys.path.insert(0,str(SIM/'scripts/tools'))
import sim2sim_bridge as bridge

class EntryTests(unittest.TestCase):
    def test_bypass_requires_loaded_confirmation_and_only_before_first_completion(self):
        count=torch.zeros(1,2,dtype=torch.long);paid=torch.tensor([False])
        for i in range(3):
            count,paid,event=entry.first_tread_bypass(torch.tensor([[.36,0.]]),torch.tensor([[True,True]]),
                torch.tensor([.18]),torch.tensor([True]),torch.tensor([False]),count,paid)
            self.assertEqual(event.item(),i==2)
        count,paid,event=entry.first_tread_bypass(torch.tensor([[.36,0.]]),torch.tensor([[True,True]]),
            torch.tensor([.18]),torch.tensor([True]),torch.tensor([False]),count,paid)
        self.assertFalse(event.item())
        for loaded,started in [(False,False),(True,True)]:
            _,_,event=entry.first_tread_bypass(torch.tensor([[.36,.36]]),torch.full((1,2),loaded),torch.tensor([.18]),
                torch.tensor([True]),torch.tensor([started]),torch.full((1,2),9),torch.tensor([False]))
            self.assertFalse(event.item())
    def points(self,z=0.):
        x,y=torch.meshgrid(torch.linspace(1.35,-.65,21),torch.linspace(.7,-.7,15),indexing='ij')
        return torch.stack((x,y,torch.full_like(x,z)),dim=-1)[None]

    def pool(self,d=(.01,.31),lo=(0.,.18),valid=(True,True)):
        return dict(valid=torch.tensor([valid]),riser_distance=torch.tensor([d]),
                    riser_lower_world=torch.tensor([lo]),riser_height=torch.tensor([[.18,.18]]))

    def test_face_distance_does_not_promote_before_tread_change(self):
        f,a=entry.ascent_feature(self.points(),self.pool(),torch.tensor([True]),.078,.222,1.2)
        self.assertTrue(a.item());self.assertAlmostEqual(f[0,2].item(),.01,places=5)
        f,_=entry.ascent_feature(self.points(.18),self.pool(),torch.tensor([True]),.078,.222,1.2)
        self.assertAlmostEqual(f[0,2].item(),.31,places=5)

    def test_l2_promotion_retains_visible_l3_as_second_feature(self):
        pool=dict(valid=torch.tensor([[True,True,True]]),riser_distance=torch.tensor([[-.1,.2,.5]]),
                  riser_height=torch.tensor([[.18,.18,.18]]),riser_lower_world=torch.tensor([[0.,.18,.36]]))
        feature,_=entry.ascent_feature(self.points(.18),pool,torch.tensor([True]),.078,.222,1.2)
        torch.testing.assert_close(feature,torch.tensor([[1.,.18,.2,1.,.18,.5]]))
        pool['valid'][0,2]=False
        feature,_=entry.ascent_feature(self.points(.18),pool,torch.tensor([True]),.078,.222,1.2)
        self.assertEqual(feature[0,3:].abs().sum(),0.)

    def test_first_face_missing_or_compacted_l2_cannot_seed(self):
        for pool in [self.pool(valid=(False,True)),self.pool(lo=(.18,.36))]:
            f,_=entry.ascent_feature(self.points(),pool,torch.tensor([True]),.078,.222,1.2)
            self.assertEqual(f.abs().sum(),0.)

    def test_ambiguous_missing_patch_and_vertical_translation(self):
        p=self.points();p[...,2]=float('nan')
        self.assertFalse(entry.ray_support_surface(p)[1].item())
        p=self.points();p[...,2]=p[...,0]*.8
        self.assertFalse(entry.ray_support_surface(p)[1].item())
        f,_=entry.ascent_feature(self.points(10.),self.pool(lo=(10.,10.18)),torch.tensor([True]),.078,.222,1.2)
        self.assertEqual(f[0,0],1.)

    def test_new_face_must_reconfirm(self):
        prev=torch.tensor([[1.,.18,.01,0.,0.,0.]])
        new=torch.tensor([[1.,.18,.31,0.,0.,0.]])
        count,_,changed=entry.reset_confirmation_on_target_change(new,prev,torch.tensor([[9,0]]),torch.zeros(1,2,dtype=torch.long))
        self.assertEqual(count[0,0],0);self.assertTrue(changed[0,0])

    def test_descent_and_high_face_do_not_use_ascent_override(self):
        for h in (-.18,.35):
            pool=self.pool();pool['riser_height'].fill_(h)
            _,ascending=entry.ascent_feature(self.points(),pool,torch.tensor([True]),.078,.222,1.2)
            self.assertFalse(ascending.item())

    def test_narrow_tread_keeps_two_longitudinal_samples(self):
        p=self.points()
        p[...,2]=torch.where(p[...,0]<-.18,0.,torch.where(p[...,0]>.07,.36,.18))
        z,valid=entry.ray_support_surface(p)
        self.assertTrue(valid.item());self.assertAlmostEqual(z.item(),.18,places=5)
        # A single remaining longitudinal row cannot distinguish slope from flat.
        p[...,2]=torch.where(p[...,0]<-.10,torch.full_like(p[...,2],float('nan')),p[...,2])
        self.assertFalse(entry.ray_support_surface(p)[1].item())

    def test_legacy_checkpoint_does_not_enable_new_observation_contract(self):
        bundle=SIM/'sim2sim_artifacts/model_reapply_10400_20261119'
        c=bridge.contract(bundle/'env.yaml',bundle/'agent.yaml')
        b=bridge.ObservationBridge(c)
        self.assertFalse(b.v11_cfg['stair_entry_geometry_guard'])

    def test_platform_confirmation_contract_new_vs_legacy_and_drop(self):
        bundle=SIM/'sim2sim_artifacts/model_reapply_10400_20261119'
        for legacy in (True,False):
            c=bridge.contract(bundle/'env.yaml',bundle/'agent.yaml')
            if not legacy:c['env']['single_platform']['sim2sim_extra_delay_steps']='0'
            b=bridge.ObservationBridge(c)
            # Inject only geometric extraction, exercise the real bridge ring.
            b.extractor=lambda *args,**kw:self.pool(valid=(False,False))
            b.platform_core=SimpleNamespace(high_ledge_features=lambda *a,**kw:torch.tensor([[1.,.5,1.,0.,0.,0.]]))
            values=[]
            for tick in range(4):
                obs=b._build_v11(np.zeros(3),np.array([0.,0.,-1.]),c['default_q'].copy(),np.zeros(16),self.points()[0].numpy(),tick)
                values.append(float(obs[-6]))
            self.assertEqual(values,[0.,0.,0.,1.] if legacy else [0.,1.,1.,1.])
            b.platform_core.high_ledge_features=lambda *a,**kw:torch.zeros(1,6)
            obs=b._build_v11(np.zeros(3),np.array([0.,0.,-1.]),c['default_q'].copy(),np.zeros(16),self.points()[0].numpy(),4)
            self.assertEqual(float(obs[-6]),1. if legacy else 0.)

    def test_actual_training_observation_block_matches_bridge_with_delay(self):
        bundle=SIM/'sim2sim_artifacts/model_reapply_10400_20261119'
        c=bridge.contract(bundle/'env.yaml',bundle/'agent.yaml')
        c['env']['v11_perception']['stair_entry_geometry_guard']='true'
        for name in ('height_noise_std','distance_noise_std','frame_hold_probability'):
            c['env']['v11_perception'][name]='0'
        b=bridge.ObservationBridge(c)
        cfg=SimpleNamespace(**b.v11_cfg);cfg.min_step_height=.08;cfg.max_step_height=.22
        env=SimpleNamespace(num_envs=1,device='cpu',episode_length_buf=torch.tensor([1]))
        src=PKG/'tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py'
        tree=ast.parse(src.read_text(encoding='utf8'));fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='v11_state')
        # Execute the actual training feature guard, confirmation, noise and ring
        # code, without replacing it by a second test-side implementation.
        start=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='entry_guard' for t in n.targets))
        end=next(i for i,n in enumerate(fn.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='geometry_active' for t in n.targets))
        code=compile(ast.Module(body=fn.body[start:end],type_ignores=[]),str(src),'exec')
        package=ModuleType('rl_training');package.__path__=[]
        trace=[]
        with patch.dict(sys.modules,{'rl_training':package,'rl_training.v11_stair_entry':entry}):
            for tick in range(10):
                points=self.points(0. if tick<5 else .18);pool=self.pool()
                b.extractor=lambda *args,**kw:pool
                b.platform_extractor=lambda *args,**kw:pool
                # Stair test: disable high-platform override only. It has a separate unchanged path.
                b.c['v11_platform_actor']=False
                b.command[:]=torch.tensor([[.6,0.,0.]])
                scope=dict(torch=torch,env=env,cfg=cfg,points=points,risers=pool,riser_pool=pool,
                           command_forward=torch.tensor([True]),detected_feature=torch.zeros(1,6))
                exec(code,scope)
                obs=b._build_v11(np.zeros(3),np.array([0.,0.,-1.]),c['default_q'].copy(),np.zeros(16),points[0].numpy(),tick)
                np.testing.assert_allclose(obs[-6:],scope['actor'][0].numpy(),atol=1e-6)
                trace.append(obs[-6:].copy())
            self.assertEqual(trace[0][0],0.);self.assertEqual(trace[2][0],0.)
            self.assertEqual(trace[3][0],1.)

if __name__=='__main__':unittest.main(verbosity=2)
