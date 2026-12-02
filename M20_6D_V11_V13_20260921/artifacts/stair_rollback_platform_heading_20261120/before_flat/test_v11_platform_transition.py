"""CPU regression tests for the new task's transition logic, without Isaac imports."""
from pathlib import Path
import importlib.util
import sys
import unittest
import torch
import ast
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('transition_core', ROOT/'source/rl_training/rl_training/v11_platform_transition.py')
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
spec = importlib.util.spec_from_file_location('edge_core', ROOT/'source/rl_training/rl_training/v11_edge_geometry.py')
edge_core = importlib.util.module_from_spec(spec); spec.loader.exec_module(edge_core)
extract_path=ROOT/'source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/mdp/perceptive_spatial.py'
tree=ast.parse(extract_path.read_text(encoding='utf-8'))
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('extract_two_risers_points','extract_three_risers_points')]
scope={'torch':torch};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(extract_path),'exec'),scope)


def extract(points, filtered=True):
    kwargs=dict(corridor_half_width=.2,h_min=.048,d_end=-.3,min_separation=.15,signed_edges=True)
    if filtered:kwargs['edge_mask']=edge_core.stair_edge_mask(points,edge_cfg())
    return scope['extract_three_risers_points'](points,**kwargs)


def edge_cfg():
    return SimpleNamespace(edge_residual_min_m=.03,stair_min_height_m=.08,
                           stair_max_height_m=.22,stair_height_tolerance_m=.002,
                           edge_corridor_half_width_m=.2)


def point_map(z):
    x,y=torch.meshgrid(torch.linspace(1.35,-.65,21),torch.linspace(.7,-.7,15),indexing='ij')
    return torch.stack((x,y,z(x)),dim=-1)[None]


class TransitionTests(unittest.TestCase):
    def test_segment_distance_crossing_parallel_and_points(self):
        a=torch.tensor([[0.,0.,0.]]).repeat(4,1)
        b=torch.tensor([[1.,0.,0.],[1.,0.,0.],[0.,0.,0.],[1.,0.,0.]])
        c=torch.tensor([[.5,-1.,0.],[.2,2.,0.],[0.,3.,0.],[2.,1.,0.]])
        d=torch.tensor([[.5,1.,0.],[.8,2.,0.],[0.,3.,0.],[2.,2.,0.]])
        torch.testing.assert_close(core.segment_distance(a,b,c,d),torch.tensor([0.,2.,3.,2**.5]))

    def test_leg_capsules_detect_crossing_not_just_wheel_gap(self):
        hips=torch.tensor([[[0.,0.,1.],[0.,1.,1.],[1.,0.,1.],[1.,1.,1.]]])
        knees=torch.tensor([[[1.,0.,0.],[0.,1.,0.],[0.,0.,0.],[1.,1.,0.]]])
        wheels=knees+torch.tensor([0.,0.,-.3])
        clear,valid=core.same_side_leg_clearance(hips,knees,wheels)
        self.assertAlmostEqual(clear[0,0].item(),-.05,places=5)
        self.assertGreater(clear[0,1].item(),.9)
        self.assertEqual(core.leg_distance_cost(clear,valid,torch.tensor([True])).item(),1.)
        self.assertEqual(core.leg_distance_cost(clear,valid,torch.tensor([False])).item(),0.)
        # A lateral stagger removes the apparent collision in a side view.
        hips[:,2,1]+=.3;knees[:,2,1]+=.3;wheels[:,2,1]+=.3
        clear,_=core.same_side_leg_clearance(hips,knees,wheels)
        self.assertGreater(clear[0,0].item(),.2)

    def test_leg_clearance_invalid_sample_and_cost_bound(self):
        points=torch.zeros(2,4,3);points[0,0,0]=float('nan')
        clear,valid=core.same_side_leg_clearance(points,points,points)
        self.assertEqual(valid.tolist(),[[False,True],[True,True]])
        costs=core.leg_distance_cost(clear,valid,torch.tensor([True,True]))
        self.assertTrue(torch.isfinite(costs).all());self.assertTrue((costs<=1).all())
        clear=torch.tensor([[.05,.08],[.02,.08]])
        cost=core.leg_distance_cost(clear,torch.ones_like(clear,dtype=torch.bool),torch.ones(2,dtype=torch.bool))
        torch.testing.assert_close(cost,torch.tensor([0.,.25]))

    def test_entry_credit_approach_resync_and_flat_recovery(self):
        value=core.ascent_credit_scale(torch.tensor([True,True,True,True,False]),
            torch.tensor([False,True,True,True,True]),
            torch.tensor([False,False,True,False,False]),torch.tensor([0.,0.,0.,1.,0.]),.25)
        torch.testing.assert_close(value,torch.tensor([1.,.25,1.,1.,1.]))
        # Entry violation remains even if sequence_started changed by resync;
        # only first physical credit or flat recovery can restore this gate.
        half=core.ascent_credit_scale(torch.tensor([True]),torch.tensor([True]),
            torch.tensor([False]),torch.tensor([.5]),.25)
        torch.testing.assert_close(half,torch.tensor([.625]))

    def test_descent_pending_survives_occlusion_and_future_high_face(self):
        phase,frames=core.descent_phase(torch.tensor([2]),torch.tensor([10]),
            torch.tensor([True]),torch.tensor([False]),torch.tensor([True]),
            torch.tensor([True]),torch.tensor([True]),torch.tensor([True]),
            torch.tensor([True]),.02)
        self.assertEqual(phase.item(),2);self.assertEqual(frames.item(),0)

    def test_descent_flat_exit_requires_continuous_level_support(self):
        phase=torch.tensor([2]);frames=torch.tensor([0]);yes=torch.tensor([True]);no=~yes
        for _ in range(4):
            phase,frames=core.descent_phase(phase,frames,yes,no,no,no,yes,yes,no,.02)
            self.assertEqual(phase.item(),1)
        # Interruption cannot accumulate disjoint support evidence.
        phase,frames=core.descent_phase(phase,frames,yes,no,no,no,no,yes,no,.02)
        self.assertEqual(frames.item(),0)
        for _ in range(6):
            phase,frames=core.descent_phase(phase,frames,yes,no,no,no,yes,yes,no,.02)
        self.assertEqual(phase.item(),3)
        phase,frames=core.descent_phase(phase,frames,yes,yes,yes,no,no,no,no,.02)
        self.assertEqual(phase.item(),1)
        phase,_=core.descent_phase(phase,frames,no,no,no,no,yes,yes,no,.02)
        self.assertEqual(phase.item(),0)

    def test_adjacent_tread_and_style_contract(self):
        valid=torch.ones(3,2,dtype=torch.bool)
        lower=torch.tensor([[.18,.36],[.18,.36],[0.,.18]])
        accepted=core.adjacent_riser_mask(valid,lower,torch.tensor([.18,.18,0.]),torch.tensor([True,True,False]))
        self.assertEqual(accepted.tolist(),[[True,False],[True,False],[True,True]])
        ready=torch.tensor([[True,False],[False,True],[True,True],[True,False],[True,False]])
        result=core.ordered_front_candidates(ready,torch.tensor([0,0,0,-1,0]),torch.tensor([True,True,True,True,False]))
        self.assertEqual(result.tolist(),[[False,False],[False,True],[True,True],[True,False],[True,False]])
        # The tread upper bound applies after L1 as well; a final platform is open.
        result=core.tread_support_mask(torch.tensor([[1.12,1.43],[1.12,1.43]]),
            torch.tensor([1.30,1.30]),torch.tensor([True,False]),.09,.02)
        self.assertEqual(result.tolist(),[[True,False],[True,True]])

    def test_missed_tread_requires_both_fronts_on_the_same_higher_tread(self):
        bottom=torch.tensor([[.36,.18],[.36,.36],[.36,.36]])
        loaded=torch.ones(3,2,dtype=torch.bool)
        target=torch.full((3,),.18)
        missed,support_z=core.joint_missed_tread(bottom,loaded,target,.04)
        self.assertEqual(missed.tolist(),[False,True,True])
        torch.testing.assert_close(support_z,torch.tensor([.27,.36,.36]))

    def test_strict_credit_does_not_reward_both_fronts_completing_together(self):
        first=torch.tensor([True,False,False])
        physical=torch.tensor([True,True,True])
        together=torch.tensor([True,False,False])
        seed,later=core.l1_credit_contract(first,physical,together,allow_simultaneous_front=False)
        self.assertEqual(seed.tolist(),[False,False,False])
        self.assertEqual(later.tolist(),[False,True,True])

    def test_only_joint_unsupported_front_rise_is_discouraged(self):
        forces=torch.zeros(3,2,3)
        speed=torch.tensor([[.2,.2],[.2,0.],[.2,.2]])
        forces[1,1,2]=8.
        forces[2,0,2]=8.
        result=core.simultaneous_front_liftoff(forces,speed,1.,.15)
        self.assertEqual(result.tolist(),[True,False,False])

    def test_loaded_plane_does_not_hide_collapse_with_a_lower_tread(self):
        x=torch.tensor([[.4,.4,-.4,-.4]]).repeat(3,1)
        z=torch.tensor([[0.,0.,.36,.36],[0.,0.,.36,20.],[0.,0.,.36,.36]])
        loaded=torch.tensor([[True,True,True,True],[True,True,True,False],[True,True,False,False]])
        plane,valid=core.loaded_support_plane(x,z,loaded)
        torch.testing.assert_close(plane,torch.tensor([.18,.18,0.]))
        self.assertEqual(valid.tolist(),[True,True,False])
        # Root 0.53 m above the lowest step actually has only 0.35 m at the root.
        cost,clearance,_=core.descent_body_clearance_cost(torch.tensor([.53]),plane[:1],
            torch.tensor([4]),torch.tensor([True]),.43,.12)
        self.assertGreater(cost.item(),0);self.assertAlmostEqual(clearance.item(),.35,places=5)

    def test_missing_support_never_produces_nan_cost(self):
        cost,_,valid=core.descent_body_clearance_cost(torch.tensor([.4]),torch.tensor([float('nan')]),
            torch.tensor([0]),torch.tensor([True]),.43,.12)
        self.assertFalse(valid.item());self.assertEqual(cost.item(),0.)

    def test_only_stair_range_is_encoded_and_high_ledge_blocks_flat_recovery(self):
        for h in (.05,.075,.23,.30,.70):
            for sign in (-1,1):
                points=point_map(lambda x:sign*h*(x>.4).float())
                self.assertFalse(extract(points)['valid'].any(),(h,sign))
                up,down,blocked=edge_core.edge_visibility(points,edge_cfg(),1.2)
                self.assertFalse(up.any() or down.any());self.assertTrue(blocked.all())
        for h in (.08,.22):
            for sign in (-1,1):
                up,down,blocked=edge_core.edge_visibility(point_map(lambda x:sign*h*(x>.4).float()),edge_cfg(),1.2)
                self.assertEqual(up.item(),sign==1);self.assertEqual(down.item(),sign==-1)
                self.assertFalse(blocked.item())

    def test_slope_surface_detector_arms_recovery_without_treating_steps_as_ramps(self):
        self.assertTrue(edge_core.continuous_slope_present(point_map(lambda x:.3*x)).item())
        self.assertTrue(edge_core.continuous_slope_present(point_map(lambda x:-.3*x)).item())
        self.assertFalse(edge_core.continuous_slope_present(point_map(lambda x:torch.zeros_like(x))).item())
        step=point_map(lambda x:.18*(x>.4).float())
        self.assertFalse(edge_core.continuous_slope_present(step).item())

    def test_passed_final_edge_does_not_delay_top_recovery(self):
        points=point_map(lambda x:.1*(x>-.2).float())
        # Original riser selection retains a behind-base edge; exit trigger must not.
        self.assertTrue(extract(points)['valid'].any())
        up,down,blocked=edge_core.edge_visibility(points,edge_cfg(),1.2)
        self.assertFalse(up.any() or down.any() or blocked.any())

    def test_true_knee_angle_soft_envelope_and_invalid_geometry(self):
        degrees=torch.tensor([[60.,80.,110.,140.,179.]])
        knee=torch.zeros(1,5,3);hip=knee.clone();hip[...,0]=.3
        wheel=torch.stack((.3*torch.cos(torch.deg2rad(degrees)),.3*torch.sin(torch.deg2rad(degrees)),torch.zeros_like(degrees)),-1)
        cost,angle,valid=core.knee_geometry_cost(hip,knee,wheel,80.,140.,20.)
        torch.testing.assert_close(angle,degrees,atol=.001,rtol=0)
        self.assertTrue(valid.all());self.assertGreater(cost[0,0],0);self.assertGreater(cost[0,-1],0)
        self.assertLess(cost[0,1:4].max(),1e-8)
        cost,_,valid=core.knee_geometry_cost(knee,knee,wheel,80.,140.,20.)
        self.assertFalse(valid.any());self.assertEqual(cost.sum(),0)

    def test_tucked_thigh_is_penalized_and_open_thigh_is_allowed(self):
        hip=torch.zeros(1,2,3);knee=torch.zeros(1,2,3)
        # Body forward is +x. First thigh is parallel/tucked, second is 45deg.
        knee[0,0]=torch.tensor([-.3,0.,-.05]);knee[0,1]=torch.tensor([-.2,0.,-.2])
        quat=torch.tensor([[1.,0.,0.,0.]])
        cost,angle,valid=core.upper_leg_body_angle_cost(hip,knee,quat,20.,12.)
        self.assertTrue(valid.all());self.assertGreater(cost[0,0],0);self.assertLess(cost[0,1],1e-8)

    def test_continuous_slopes_and_ramp_kinks_are_not_steps(self):
        for angle in (10,15,20,25,30):
            for direction in (-1,1):
                slope=direction*torch.tan(torch.deg2rad(torch.tensor(float(angle))))
                for height in (lambda x:slope*x,lambda x:slope*x.clamp_min(.2),lambda x:slope*x.clamp_max(.2)):
                    result=extract(point_map(height))
                    self.assertFalse(result['valid'].any(),(angle,direction))
        # The opt-in fix changes a real failure: the baseline sees 30deg as steps.
        points=point_map(lambda x:-x*torch.tan(torch.deg2rad(torch.tensor(30.))))
        self.assertTrue(extract(points,False)['valid'].any())

    def test_real_stairs_survive_for_all_32_height_depth_pairs(self):
        for height in (.08,.10,.12,.14,.16,.18,.20,.22):
            for depth in (.25,.30,.35,.40):
                for direction in (-1,1):
                    points=point_map(lambda x:direction*height*torch.floor((x-.25)/depth).clamp_min(0))
                    result=extract(points)
                    self.assertTrue(result['valid'][0,0],(height,depth,direction))
                    self.assertAlmostEqual(result['riser_height'][0,0].item(),direction*height,places=5)

    def test_step_on_slope_is_preserved_and_nan_rays_do_not_make_edges(self):
        points=point_map(lambda x:.3*x+(x>.4).float()*.1)
        result=extract(points)
        self.assertTrue(result['valid'][0,0])
        missing=point_map(lambda x:x*.3)
        missing[:,10,:,2]=torch.nan
        self.assertFalse(extract(missing)['valid'].any())

    def test_exit_persists_until_another_physical_step(self):
        seen = torch.tensor([False, False])
        frames = torch.zeros(2, dtype=torch.long)
        latched = seen.clone(); blend = torch.zeros(2)
        stair = torch.tensor([True, False])
        yes = torch.ones(2, dtype=torch.bool); no = ~yes
        seen, frames, latched, blend = core.advance_exit(seen, frames, latched, blend, stair, yes, no, yes, .02)
        self.assertEqual(seen.tolist(), [True, False])
        for _ in range(100):
            seen, frames, latched, blend = core.advance_exit(seen, frames, latched, blend, stair, no, yes, no, .02)
        self.assertEqual(latched.tolist(), [True, False]); self.assertEqual(blend.tolist(), [1., 0.])
        # One missing contact does not erase the exit memory.
        seen, frames, latched, blend = core.advance_exit(seen, frames, latched, blend, stair, no, no, no, .02)
        self.assertTrue(latched[0])
        # A new obstacle releases posture restoration for the next climb.
        seen, frames, latched, blend = core.advance_exit(seen, frames, latched, blend, stair, yes, no, yes, .02)
        self.assertFalse(latched.any()); self.assertEqual(blend.sum(), 0)

    def test_flat_spawn_or_visible_edge_alone_does_not_start_recovery(self):
        seen = torch.tensor([False]); frames = torch.tensor([0]); latched = seen.clone(); blend = torch.tensor([0.])
        for _ in range(100):
            seen, frames, latched, blend = core.advance_exit(seen, frames, latched, blend,
                torch.tensor([True]), torch.tensor([False]), torch.tensor([True]), torch.tensor([False]), .02)
        self.assertFalse(latched.item())

    def test_support_height_excludes_swing_wheels_and_handles_missing(self):
        bottom = torch.tensor([[.5,.5,.5,10.], [float('nan'),0.,0.,0.]])
        forces = torch.tensor([[20.,20.,20.,0.],[0.,0.,0.,0.]])
        _, count, mean, spread, lowest = core.support_geometry(bottom, forces, 5.)
        self.assertEqual(count.tolist(), [3,0])
        self.assertEqual(mean.tolist(), [.5,0.])
        self.assertEqual(lowest.tolist(),[.5,float('inf')])
        self.assertEqual(spread[0], 0); self.assertTrue(torch.isinf(spread[1]))

    def test_descent_body_and_all_leg_compaction_use_loaded_support(self):
        cost,clearance,valid=core.descent_body_clearance_cost(torch.tensor([.45,.35,.8]),
            torch.tensor([0.,0.,0.]),torch.tensor([4,3,1]),torch.ones(3,dtype=torch.bool),.43,.12)
        self.assertEqual(valid.tolist(),[True,True,False]);torch.testing.assert_close(clearance,torch.tensor([.45,.35,0.]))
        self.assertEqual(cost[0],0);self.assertGreater(cost[1],0);self.assertEqual(cost[2],0)
        deviation=torch.tensor([[.1]*8,[1.2]*8])
        compact=core.leg_compaction_cost(deviation,.65,.35)
        self.assertEqual(compact[0],0);self.assertGreater(compact[1],0)

    def test_pitch_allows_slope_but_penalizes_excess_nose_down(self):
        angle = torch.tensor([.3,.8,.8])
        gravity = torch.stack((angle.sin(), torch.zeros(3), -angle.cos()), 1)
        x = torch.tensor([[.4,.4,-.4,-.4]]).repeat(3,1)
        z = torch.tensor([[0.,0.,.8*torch.tan(torch.tensor(.3)),.8*torch.tan(torch.tensor(.3))]]).repeat(3,1)
        support = torch.ones(3,4,dtype=torch.bool); support[2,2:]=False
        cost, _, reference, valid = core.descent_pitch_cost(gravity,x,z,support,.25)
        self.assertAlmostEqual(reference[0].item(),.3,places=5)
        self.assertEqual(cost[0],0); self.assertGreater(cost[1],0)
        self.assertFalse(valid[2]); self.assertEqual(cost[2],0)

    def test_partial_reset_clears_only_selected_environments(self):
        from types import SimpleNamespace
        state = {k:torch.ones(3) for k in ('seen','descent_seen','frames','latched','blend','last_step')}
        core.reset_transition(SimpleNamespace(_v11_platform_transition=state),torch.tensor([1]))
        self.assertEqual(state['blend'].tolist(),[1.,0.,1.])
        self.assertEqual(state['last_step'].tolist(),[1.,-1.,1.])

    def test_bad_posture_cannot_earn_full_tracking_reward(self):
        z=torch.zeros(3)
        quality=core.posture_quality(torch.tensor([0.,1.,1.]),torch.tensor([0.,0.,2.]),z)
        self.assertEqual(quality[0],1.)
        self.assertGreater(quality[1],quality[2]);self.assertGreater(quality[2],.25)

    def test_soft_alt_gives_first_l1_seed_then_rewards_either_side_or_parallel(self):
        from pathlib import Path
        import ast
        path=Path(__file__).resolve().parents[2]/'source/rl_training/rl_training/v11_platform_transition.py'
        tree=ast.parse(path.read_text(encoding='utf-8'))
        node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='l1_credit_contract')
        scope={'torch':torch};exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'),scope)
        contract=scope['l1_credit_contract']
        first=torch.tensor([True,True,True]);physical=first.clone()
        lead,any_later=contract(first,physical)
        self.assertEqual(lead.tolist(),[True,True,True]);self.assertFalse(any_later.any())
        lead,any_later=contract(torch.zeros(3,dtype=torch.bool),torch.ones(3,dtype=torch.bool))
        self.assertFalse(lead.any());self.assertEqual(any_later.tolist(),[True,True,True])

    def test_down_edge_arms_before_front_descent_and_survives_occlusion(self):
        descending=torch.tensor([True,True,False,True])
        valid=torch.ones(4,2,dtype=torch.bool)
        heights=torch.tensor([[-.1,0.],[.1,0.],[-.1,0.],[-.1,0.]])
        distances=torch.tensor([[.8,2.],[.8,2.],[.8,2.],[2.,2.]])
        armed=core.descent_entry(torch.zeros(4,dtype=torch.bool),descending,valid,heights,distances,1.2)
        self.assertEqual(armed.tolist(),[True,False,False,False])
        held=core.descent_entry(armed,descending,torch.zeros_like(valid),heights,distances,1.2)
        self.assertTrue(held[0])

    def test_edge_disappearance_starts_recovery_without_waiting_for_support(self):
        seen=torch.tensor([True]); frames=torch.tensor([0]); latch=torch.tensor([False]); blend=torch.tensor([0.])
        # No contact tensor is required to begin the restoration request.
        result=core.advance_exit(seen,frames,latch,blend,torch.tensor([True]),
                                 torch.tensor([False]),torch.tensor([True]),torch.tensor([False]),.02)
        self.assertTrue(result[2].item());self.assertAlmostEqual(result[3].item(),.04,places=6)


if __name__ == '__main__':
    unittest.main(verbosity=2)
