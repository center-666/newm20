"""Original V11 extraction parity and actor-map-only perturbation contracts."""
import ast
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest

import torch

PACKAGE = Path(__file__).resolve().parents[1] / 'source/m20_v11/m20_v11'
MDP = PACKAGE / 'tasks/manager_based/locomotion/velocity/mdp'
spec = importlib.util.spec_from_file_location('elevation_cpu', PACKAGE/'one_policy_perception.py')
mod = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = mod
spec.loader.exec_module(mod)

tree = ast.parse((MDP/'perceptive_spatial.py').read_text(encoding='utf8'))
nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in
         {'extract_two_risers_points', 'extract_three_risers_points'}]
scope = {'torch': torch}
exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), 'original_detector', 'exec'), scope)
extractor = scope['extract_three_risers_points']


def points_for(height=.16, depth=.30, slope=0., n=1, faces=3):
    x, y = torch.meshgrid(torch.linspace(-.65, 1.35, 21), torch.linspace(-.7, .7, 15), indexing='ij')
    z = slope*x
    for i in range(faces):
        z = z + (x >= .30 + i*depth)*height
    return torch.stack((x,y,z), -1).flip((0,1)).unsqueeze(0).repeat(n,1,1,1)


def original_projection(points, command, cfg):
    """Execute the original v11_state prefix through detected_feature itself."""
    tree = ast.parse((MDP/'v11_continuous.py').read_text(encoding='utf8'))
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'v11_state')
    body = []
    for node in fn.body:
        body.append(node)
        if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == 'detected_feature' for x in node.targets):
            break
    fn.body = body + [ast.Return(value=ast.Name(id='detected_feature', ctx=ast.Load()))]
    ns = dict(torch=torch, SceneEntityCfg=lambda name:NS(name=name), Articulation=object,
              _elevation_points_yaw=lambda *args:points, extract_three_risers_points=extractor)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), 'original_projection', 'exec'), ns)
    settings = NS(corridor_half_width=cfg.corridor_half_width, min_step_height=cfg.min_height,
                  height_valid_tolerance=cfg.height_valid_tolerance, passed_distance=cfg.passed_distance,
                  min_riser_separation=cfg.min_separation, step_feature_mode='signed_edges',
                  max_step_height=cfg.max_height, forward_command_threshold=cfg.forward_command_threshold,
                  anticipation_distance_min=cfg.min_distance, anticipation_distance_max=cfg.max_distance)
    robot = NS(data=NS(root_quat_w=torch.tensor([[1.,0.,0.,0.]]).repeat(len(points),1),
                      root_pos_w=torch.zeros(len(points),3)))
    commands = torch.stack((command, torch.zeros_like(command), torch.zeros_like(command)), 1)
    env = NS(num_envs=len(points), device='cpu', common_step_counter=0, scene={'robot':robot},
             cfg=NS(v11_perception=settings),command_manager=NS(get_command=lambda name:commands))
    return ns['v11_state'](env)


class PerceptionTests(unittest.TestCase):
    def test_single_high_ledge_visible_when_stopped_without_second_target(self):
        cfg = mod.Elevation6DCfg(randomization=False, latency_steps=0)
        for height in (.3,.4,.5,.6,.7):
            points = points_for(height, faces=1, n=3)
            value = mod.extract_features(points, cfg, torch.tensor([.3,0.,-.1]), extractor)
            self.assertTrue((value[:,0] == 1).all())
            torch.testing.assert_close(value[:,1], torch.full((3,), height))
            self.assertFalse(value[:,3:].any())
            state = mod.Elevation6D(3,'cpu',cfg,extractor)
            for step in range(5):
                result = state.update(points,torch.zeros(3,2),torch.zeros(3),torch.zeros(3),step)
            self.assertTrue((result[:,0] == 1).all())
            self.assertFalse(result[:,3:].any())

    def test_clean_projection_matches_actual_v11_source(self):
        cfg = mod.Elevation6DCfg(randomization=False)
        for height in (.08,.16,.22,-.08,-.22):
            for depth in (.25,.30,.35,.40):
                points = points_for(height,depth,faces=1 if abs(height)>=.5 else 3,n=3)
                command = torch.tensor([.3,0.,-.2])
                actual = mod.extract_features(points,cfg,command,extractor)
                expected = original_projection(points,command,cfg)
                torch.testing.assert_close(actual,expected,atol=0,rtol=0)

    def test_noise_never_mutates_clean_map_or_fills_missing_with_zero(self):
        cfg = mod.Elevation6DCfg()
        points = points_for(.8,n=4,faces=1)
        points[0,0,0,:] = torch.nan
        before = points.clone()
        torch.manual_seed(5)
        noisy = mod.corrupt_points(points,cfg,torch.zeros(4,4),1.)
        torch.testing.assert_close(points,before,equal_nan=True,atol=0,rtol=0)
        self.assertTrue(torch.isnan(noisy[0,0,0,2]))
        self.assertGreater(torch.isnan(noisy[...,2]).sum(),1)
        self.assertFalse(torch.equal(torch.nan_to_num(noisy),torch.nan_to_num(points)))

    def test_centimetre_noise_bounds_and_detection_characterization(self):
        cfg = mod.Elevation6DCfg()
        torch.manual_seed(42)
        for height in (.08,.16,.22,-.16,.50,.80):
            points = points_for(height,.25,n=128,faces=1 if abs(height)>=.5 else 3)
            calibration = (2*torch.rand(128,4)-1)*torch.tensor([cfg.xy_bias_max,cfg.xy_bias_max,cfg.height_bias_max,cfg.yaw_bias_max])
            noise = mod.corrupt_points(points,cfg,calibration,1.)
            six = mod.extract_features(noise,cfg,torch.full((128,),.3),extractor)
            hit = six[:,0].bool()
            self.assertGreaterEqual(hit.float().mean().item(),.90)
            # Characterize a bounded majority; centimetre map noise can cause
            # spurious edges. Do not claim the millimetre-noise precision bound.
            self.assertLess(torch.quantile((six[hit,1]-height).abs(),.95).item(),.06)
            self.assertLess(torch.quantile((six[hit,2]-.30).abs(),.95).item(),.16)
        for slope in (0.,.1,.2,.4,-.4):
            points = points_for(0.,slope=slope,n=128,faces=0)
            noise = mod.corrupt_points(points,cfg,torch.zeros(128,4),1.)
            six = mod.extract_features(noise,cfg,torch.full((128,),.3),extractor)
            self.assertTrue(torch.isfinite(six).all())
            clean = mod.extract_features(points,cfg,torch.full((128,),.3),extractor)
            self.assertFalse(clean[:,(0,3)].any())
            if abs(slope) == .4:
                # Regression explicitly exposes the observed sensitivity.
                self.assertGreater(six[:,0].mean().item(),.5)

    def test_feature_noise_can_be_disabled_independently(self):
        cfg = mod.Elevation6DCfg(point_noise_std=0,height_bias_max=0,xy_bias_max=0,yaw_bias_max=0,
                                 dropout_probability=0,patch_probability=0,outlier_probability=0,
                                 height_quantization=0,latency_steps=0,feature_noise_enabled=False,
                                 xy_grid_shift=0,frame_hold_probability=0)
        points = points_for(.16,n=2)
        results = []
        for seed in (7,42):
            torch.manual_seed(seed)
            state = mod.Elevation6D(2,'cpu',cfg,extractor)
            for step in range(5):
                value = state.update(points,torch.zeros(2,2),torch.zeros(2),torch.full((2,),.3),step,7)
            results.append(value.clone())
        torch.testing.assert_close(results[0],results[1],rtol=0,atol=0)
        self.assertEqual(results[0][0,0],1.)

    def test_hd_noise_keeps_bits_and_invalid_slots_zero(self):
        cfg = mod.Elevation6DCfg()
        raw = torch.tensor([[1.,.16,.30,0.,0.,0.],[1.,-.16,.30,1.,-.16,.60]]).repeat(128,1)
        torch.manual_seed(42)
        value = mod.small_feature_noise(raw,cfg)
        torch.testing.assert_close(value[:,(0,3)], raw[:,(0,3)],rtol=0,atol=0)
        self.assertTrue((value[:,(1,4)].sign() == raw[:,(1,4)].sign()).all())
        self.assertLessEqual(value[:,(1,4)].abs().max().item(),cfg.max_height)
        self.assertTrue((value[:,(2,5)] >= 0).all())
        self.assertFalse(value[::2,3:].any())
        torch.testing.assert_close(raw,torch.tensor([[1.,.16,.30,0.,0.,0.],[1.,-.16,.30,1.,-.16,.60]]).repeat(128,1))

    def test_cached_actor_and_history_do_not_draw_hd_noise_twice(self):
        cfg = mod.Elevation6DCfg(latency_steps=0)
        state = mod.Elevation6D(1,'cpu',cfg,extractor)
        p=points_for(.16); xy=torch.zeros(1,2); yaw=torch.zeros(1); command=torch.ones(1)
        for step in range(5):
            value=state.update(p,xy,yaw,command,step,7).clone()
        torch.testing.assert_close(value,state.update(p,xy,yaw,command,4,7),rtol=0,atol=0)

    def test_partial_reset_cache_and_missing_data_hysteresis(self):
        cfg = mod.Elevation6DCfg(randomization=False,latency_steps=0)
        state = mod.Elevation6D(2,'cpu',cfg,extractor)
        points = points_for(.16,n=2)
        def update(p,step):
            return state.update(p,torch.zeros(2,2),torch.zeros(2),torch.full((2,),.3),step,0).clone()
        update(points,0); supported = update(points,1)
        state.reset(torch.tensor([0]))
        after = update(points,1)  # same step; environment 1 must not advance
        self.assertEqual(after[0,0],0)
        torch.testing.assert_close(after[1],supported[1])
        update(points,2)
        missing = torch.full_like(points,torch.nan)
        self.assertEqual(update(missing,3)[1,0],1)
        self.assertEqual(update(missing,4)[1,0],1)
        cleared = update(missing,5)
        self.assertFalse(cleared.any())
        self.assertTrue(torch.isfinite(cleared).all())

    def test_feature_latency_is_fixed_and_not_duplicated_on_map(self):
        cfg = mod.Elevation6DCfg(randomization=False,latency_steps=2,confirmation_frames=1)
        state = mod.Elevation6D(1,'cpu',cfg,extractor)
        points = points_for(.8,faces=1)
        for step in range(3):
            value = state.update(points,torch.zeros(1,2),torch.zeros(1),torch.ones(1),step)
            self.assertEqual(value[0,0].item(),1. if step == 2 else 0.)

    def test_local_min_normalization_matches_original_map_utility(self):
        z = points_for(.8,n=2,faces=1)[...,2] + 15.
        valid = torch.ones_like(z,dtype=torch.bool)
        normalized = mod.normalize_elevation(z,valid)
        torch.testing.assert_close(normalized,z-z.flatten(1).amin(1)[:,None,None],rtol=0,atol=0)
        z[0,0,0] = torch.nan
        normalized = mod.normalize_elevation(z,torch.isfinite(z))
        self.assertTrue(torch.isnan(normalized[0,0,0]))
        self.assertAlmostEqual(torch.nan_to_num(normalized).min().item(),0.)

    def test_bilinear_grid_shift_uses_original_xy_convention(self):
        import torch.nn.functional as F
        z = points_for(.16,n=2)[...,2]
        sx,sy = torch.tensor([.02,-.015]),torch.tensor([-.01,.02])
        shifted, valid = mod.shift_elevation(z,torch.ones_like(z,dtype=torch.bool),sx,sy)
        theta = torch.zeros(2,2,3)
        theta[:,0,0] = theta[:,1,1] = 1
        theta[:,0,2] = -2*sy/1.4
        theta[:,1,2] = -2*sx/2.0
        grid = F.affine_grid(theta,(2,1,21,15),align_corners=True)
        expected = F.grid_sample(z[:,None],grid,mode='bilinear',padding_mode='border',align_corners=True)[:,0]
        torch.testing.assert_close(shifted,expected,atol=1e-7,rtol=0)
        self.assertTrue(valid.all())

    def test_hd_noise_is_signed_additive_in_original_draw_order(self):
        cfg = mod.Elevation6DCfg()
        raw = torch.tensor([[1.,-.16,.30,1.,-.16,.60],[1.,.16,.30,0.,0.,0.]])
        torch.manual_seed(7)
        expected = raw.clone()
        expected[:,(1,4)] += torch.randn(2,2)*cfg.feature_height_noise_std
        expected[:,(2,5)] += torch.randn(2,2)*cfg.feature_distance_noise_std
        expected[:,(1,4)] = expected[:,(1,4)].clamp(-cfg.max_height,cfg.max_height)
        expected[:,(2,5)] = expected[:,(2,5)].clamp_min(0)
        expected[:,1:3] *= expected[:,0:1]
        expected[:,4:6] *= expected[:,3:4]
        torch.manual_seed(7)
        torch.testing.assert_close(mod.small_feature_noise(raw,cfg),expected,rtol=0,atol=0)

    def test_map_sample_and_hold_does_not_resample_until_period(self):
        cfg = mod.Elevation6DCfg(randomization=False,update_period_steps=2,latency_steps=0,confirmation_frames=1)
        state = mod.Elevation6D(1,'cpu',cfg,extractor)
        p = points_for(.16)
        args=(torch.zeros(1,2),torch.zeros(1),torch.ones(1))
        first = state.update(p,*args,0).clone()
        second = state.update(points_for(.22),*args,1).clone()
        torch.testing.assert_close(first,second,rtol=0,atol=0)
        third = state.update(points_for(.22),*args,2)
        self.assertAlmostEqual(third[0,1].item(),.22,places=5)

    def test_probabilistic_hold_reuses_last_published_feature_before_delay(self):
        cfg=mod.Elevation6DCfg(point_noise_std=0,height_bias_max=0,xy_bias_max=0,yaw_bias_max=0,
                               xy_grid_shift=0,dropout_probability=0,patch_probability=0,
                               height_quantization=0,feature_noise_enabled=False,frame_hold_probability=0,
                               confirmation_frames=1,latency_steps=2)
        state=mod.Elevation6D(1,'cpu',cfg,extractor)
        args=(torch.zeros(1,2),torch.zeros(1),torch.ones(1))
        for step in range(4):
            value=state.update(points_for(.16),*args,step)
        self.assertAlmostEqual(value[0,1].item(),.16,places=5)
        cfg.frame_hold_probability=1.
        for step in range(4,8):
            value=state.update(points_for(.22),*args,step)
        self.assertAlmostEqual(state.raw_features[0,1].item(),.22,places=5)
        self.assertAlmostEqual(value[0,1].item(),.16,places=5)

    def test_hd_clamps_really_write_back(self):
        cfg=mod.Elevation6DCfg(feature_height_noise_std=0,feature_distance_noise_std=0)
        raw=torch.tensor([[1.,1.2,-.2,1.,-1.2,-.5]])
        value=mod.small_feature_noise(raw,cfg)
        torch.testing.assert_close(value,torch.tensor([[1.,.85,-.2,1.,-.85,0.]]),rtol=0,atol=0)

    def test_confirmation_and_delayed_actor_match_actual_v11_sequence(self):
        tree = ast.parse((MDP/'v11_continuous.py').read_text(encoding='utf8'))
        fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='v11_state')
        body=[]
        for node in fn.body:
            body.append(node)
            if isinstance(node,ast.Assign) and any(isinstance(x,ast.Attribute) and x.attr=='_v11_last_feature' for x in node.targets):
                break
        fn.body=body+[ast.Return(value=ast.Name(id='actor',ctx=ast.Load()))]
        ns=dict(torch=torch,SceneEntityCfg=lambda name:NS(name=name),Articulation=object,
                _elevation_points_yaw=lambda env,*args:env.points,extract_three_risers_points=extractor)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'original_actor','exec'),ns)
        cfg=mod.Elevation6DCfg(randomization=False,normalize_map=False)
        pc=NS(corridor_half_width=.2,min_step_height=.05,height_valid_tolerance=.002,passed_distance=-.3,
              min_riser_separation=.15,step_feature_mode='signed_edges',max_step_height=.85,
              forward_command_threshold=.05,anticipation_distance_min=.02,anticipation_distance_max=1.5,
              confirmation_frames=2,hysteresis_frames=2,perception_delay_steps=2,
              frame_hold_probability=0.,height_noise_std=0.,distance_noise_std=0.)
        robot=NS(data=NS(root_quat_w=torch.tensor([[1.,0.,0.,0.]]),root_pos_w=torch.zeros(1,3)))
        env=NS(num_envs=1,device='cpu',scene={'robot':robot},cfg=NS(v11_perception=pc),
               episode_length_buf=torch.ones(1,dtype=torch.long),common_step_counter=0,
               command_manager=NS(get_command=lambda key:torch.tensor([[.3,0.,0.]])))
        state=mod.Elevation6D(1,'cpu',cfg,extractor)
        for step in range(12):
            env.points=points_for(.16 if step<5 else .22)
            if step in (6,7,8): env.points[:]=torch.nan
            env.common_step_counter=step
            env.episode_length_buf[:]=step+1
            expected=ns['v11_state'](env)
            actual=state.update(env.points,torch.zeros(1,2),torch.zeros(1),torch.tensor([.3]),step)
            torch.testing.assert_close(actual,expected,rtol=0,atol=0)

    def test_all_invalid_inputs_are_finite_zero_features(self):
        cfg = mod.Elevation6DCfg()
        for v in (float('nan'),float('inf')):
            six = mod.extract_features(torch.full((2,21,15,3),v),cfg,torch.ones(2),extractor)
            self.assertFalse(six.any())
            self.assertTrue(torch.isfinite(six).all())


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
