"""Dynamic world-ID, delayed reprojection, missing geometry and runtime parity."""
import importlib.util
from pathlib import Path
import unittest
import torch
import ast,sys,numpy as np
from types import SimpleNamespace as NS,ModuleType
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2]
spec=importlib.util.spec_from_file_location('tracker',ROOT/'source/rl_training/rl_training/v11_terrain_tracker.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class Tests(unittest.TestCase):
    def test_real_training_tracker_adapter_matches_mujoco_bridge(self):
        sim=ROOT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume'
        sys.path.insert(0,str(sim/'scripts/tools'))
        import sim2sim_bridge as bmod
        bundle=sim/'sim2sim_artifacts/model_reapply_12200_20261119_144554'
        c=bmod.contract(bundle/'env.yaml',bundle/'agent.yaml')
        c['env']['v11_perception']['terrain_identity_tracking']='true'
        for key in ['height_noise_std','distance_noise_std','frame_hold_probability']:c['env']['v11_perception'][key]='0'
        b=bmod.ObservationBridge(c);cfg=NS(**b.v11_cfg,terrain_identity_tracking=True)
        cfg.upper_support_tolerance=.04
        src=ROOT/'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py'
        fn=next(n for n in ast.parse(src.read_text(encoding='utf8')).body if isinstance(n,ast.FunctionDef) and n.name=='v11_state')
        node=next(n for n in fn.body if isinstance(n,ast.If) and 'terrain_identity_tracking' in ast.unparse(n.test))
        code=compile(ast.Module(body=[node],type_ignores=[]),str(src),'exec')
        entry=bmod.platform_module('v11_stair_entry');pkg=ModuleType('rl_training');pkg.__path__=[]
        env=NS(num_envs=1,device='cpu');asset=NS(data=NS(root_pos_w=torch.zeros(1,3)))
        xx,yy=torch.meshgrid(torch.linspace(1.25,-.75,21),torch.linspace(.7,-.7,15),indexing='ij')
        with patch.dict(sys.modules,{'rl_training':pkg,'rl_training.v11_terrain_tracker':module,'rl_training.v11_stair_entry':entry}):
            for k in range(8):
                x=.02*k;pool=self.pool(x);pool['riser_distance']=pool['riser_x']
                points=torch.stack((xx,yy,torch.zeros_like(xx)),-1)[None]
                b.extractor=lambda *a,**kw:pool
                b.platform_core=NS(high_ledge_features=lambda *a,**kw:torch.zeros(1,6))
                asset.data.root_pos_w[0,0]=x
                scope=dict(cfg=cfg,env=env,asset=asset,riser_pool=pool,points=points,pool_yaw=torch.zeros(1),command_forward=torch.tensor([True]),step=k,reset=torch.tensor([False]))
                exec(code,scope)
                b.odometry_xy=np.array([x,0.]);b.odometry_step=k
                obs=b.build(np.zeros(3),np.array([0.,0.,-1.]),c['default_q'].copy(),np.zeros(16),points[0].numpy(),0.,k,[.6,0.,0.])
                np.testing.assert_allclose(obs[-6:],scope['actor'][0].numpy(),atol=1e-6)
            b.odometry_step=-1
            with self.assertRaises(RuntimeError):b.build(np.zeros(3),np.array([0.,0.,-1.]),c['default_q'].copy(),np.zeros(16),points[0].numpy(),0.,9,[.6,0.,0.])
    def tracker(self,n=1,delay=2):
        return module.TerrainTracker(n,'cpu',dict(perception_delay_steps=delay,confirmation_frames=2,hysteresis_frames=2,
            height_noise_std=0.,distance_noise_std=0.,frame_hold_probability=0.,anticipation_distance_max=2.))
    def pool(self,x=0.,yaw=0.,descending=False):
        delta=torch.tensor([[1.-x,1.3-x,1.6-x]])
        return dict(valid=torch.ones(1,3,dtype=torch.bool),riser_x=delta*torch.cos(torch.tensor(yaw)),
            riser_y=-delta*torch.sin(torch.tensor(yaw)),riser_height=torch.full((1,3),-.18 if descending else .18),
            riser_lower_world=torch.tensor([[.36,.18,0.]]) if descending else torch.tensor([[0.,.18,.36]]))
    def update(self,t,k,x=0.,floor=0.,yaw=0.,pool=None,hold=False):
        return t.update(self.pool(x,yaw) if pool is None else pool,torch.tensor([[x,0.]]),torch.tensor([yaw]),
            torch.tensor([floor]),torch.tensor([True]),torch.tensor([True]),k,
            noise=torch.zeros(1,2,2),hold=torch.tensor([hold]))
    def test_delay_compensates_motion_without_early_confirmation(self):
        t=self.tracker()
        for k in range(6):
            x=.02*k;out=self.update(t,k,x)
            if k<3:self.assertEqual(out.abs().sum(),0)
            else:self.assertAlmostEqual(out[0,2].item(),1-x,places=5)
        self.assertEqual(t.selected_ids.tolist(),[[1,2]])
    def test_l2_promotion_and_l3_keep_their_ids(self):
        t=self.tracker()
        for k in range(6):self.update(t,k,.1*k)
        for k in range(6,12):out=self.update(t,k,.1*k,floor=.18 if k>=10 else 0.)
        out=self.update(t,12,1.15,floor=.18)
        self.assertEqual(t.selected_ids.tolist(),[[2,3]])
        torch.testing.assert_close(out,torch.tensor([[1.,.18,.15,1.,.18,.45]]),atol=1e-6,rtol=0)
    def test_unseen_third_requires_its_own_confirmation(self):
        t=self.tracker(delay=0)
        for k in range(3):
            p=self.pool();p['valid'][:,2]=False;self.update(t,k,pool=p)
        out=self.update(t,3,floor=.18)
        self.assertEqual(out[0,0],1);self.assertEqual(out[0,3],0)
        out=self.update(t,4,floor=.18);self.assertEqual(out[0,3],1)
    def test_yaw_reprojects_without_changing_identity(self):
        t=self.tracker(delay=0)
        self.update(t,0);self.update(t,1)
        for k in range(2,6):
            yaw=.02*k;out=self.update(t,k,yaw=yaw)
            self.assertAlmostEqual(out[0,2].item(),float(torch.cos(torch.tensor(yaw))),places=5)
            self.assertEqual(t.selected_ids.tolist(),[[1,2]])
    def test_hold_uses_acquisition_not_recursive_delayed_output(self):
        t=self.tracker()
        for k in range(3):self.update(t,k)
        for k in range(3,15):out=self.update(t,k,.01*k,hold=True)
        self.assertLessEqual(t.output_age.item(),4)
        self.assertAlmostEqual(out[0,2].item(),.86,places=5)
    def test_missing_or_nan_candidate_does_not_teleport_to_l2(self):
        t=self.tracker(delay=0)
        for k in range(3):self.update(t,k)
        p=self.pool();p['valid'][:,0]=False
        self.update(t,3,pool=p);self.update(t,4,pool=p)
        out=self.update(t,5,pool=p);self.assertEqual(out.abs().sum(),0)
        p['riser_x'][:]=float('nan');out=self.update(t,6,pool=p);self.assertTrue(torch.isfinite(out).all())
    def test_descent_matches_upper_incoming_plane(self):
        t=self.tracker(delay=0)
        p=self.pool(descending=True)
        self.update(t,0,floor=.54,pool=p);out=self.update(t,1,floor=.54,pool=p)
        torch.testing.assert_close(out,torch.tensor([[1.,-.18,1.,1.,-.18,1.3]]))
    def test_duplicate_step_is_cached_and_partial_reset_independent(self):
        t=self.tracker(n=2,delay=0);p={k:v.repeat(2,1) for k,v in self.pool().items()}
        args=(p,torch.zeros(2,2),torch.zeros(2),torch.zeros(2),torch.ones(2,dtype=torch.bool),torch.ones(2,dtype=torch.bool))
        t.update(*args,0);t.update(*args,1)
        counts=t.count.clone();t.update(*args,1);torch.testing.assert_close(counts,t.count)
        t.reset(torch.tensor([True,False]));out=t.update(*args,2)
        self.assertEqual(out[0].sum(),0);self.assertGreater(out[1].sum(),0)
    def test_teleport_clears_tracks_and_latency_queue(self):
        t=self.tracker();
        for k in range(5):self.update(t,k)
        out=self.update(t,5,1.)
        self.assertEqual(out.abs().sum(),0)

if __name__=='__main__':unittest.main(verbosity=2)
