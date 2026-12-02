"""Reward budgets, retry loops, wall-contact discrimination and recovery continuity."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS
import importlib.util
import unittest
import torch

ROOT=Path(__file__).resolve().parents[2]/'source/rl_training/rl_training'
spec=importlib.util.spec_from_file_location('core',ROOT/'v11_high_platform_core.py')
core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)

class StyleTests(unittest.TestCase):
    def test_clean_ascent_requires_swept_clearance_and_no_wall_history(self):
        event=torch.tensor([[True,False],[True,True],[False,False],[False,False]])
        crossed=torch.tensor([[True,True,False,False],[True,True,True,True],[True,True,True,True],[True,True,True,True]])
        violation=torch.tensor([[False,False,False,False],[False,True,False,False],[False]*4,[False]*4])
        wall=torch.tensor([False,False,True,False]);top=torch.tensor([False,False,True,True]);mask=torch.ones(4,dtype=torch.bool)
        first,clean=core.clean_ascent_quality(event,crossed,violation,wall,top,mask)
        self.assertEqual(first.tolist(),[True,False,False,False])
        self.assertEqual(clean.tolist(),[False,False,False,True])

    def test_first_front_memory_is_not_current_support(self):
        paid=torch.tensor([[True,False],[True,False],[False,False],[True,True]])
        rear=torch.zeros(4,2,dtype=torch.bool);loaded=torch.tensor([[True,True],[False,True],[True,True],[True,True]])
        active,phase=core.transfer_phase(paid,rear,loaded,torch.tensor([False,False,False,True]),torch.ones(4,dtype=torch.bool))
        self.assertEqual(active.tolist(),[True,True,False,False]);self.assertEqual(phase.tolist(),[1,2,0,4])
        root=torch.tensor([[0.,0.,.6]])
        bottom=torch.tensor([[[.4,.2,.5],[.4,-.2,0.],[-.4,.2,0.],[-.4,-.2,0.]]])
        cost,clear,valid,_=core.transfer_support_height(root,bottom,torch.ones(1,4,dtype=torch.bool),torch.zeros(1,2,dtype=torch.bool),torch.tensor([True]))
        self.assertFalse(valid.item());self.assertEqual(cost.item(),0.)

    def test_triangle_height_allows_slope_and_ignores_swinging_wheel(self):
        bottom=torch.tensor([[[.4,.2,.5],[.4,-.2,.5],[-.4,.2,0.],[-.4,-.2,0.]]]).repeat(3,1,1)
        root=torch.tensor([[0.,0.,.65],[0.,0.,.55],[0.,0.,.55]])
        loaded=torch.ones(3,4,dtype=torch.bool);loaded[2,1]=False;bottom[2,1,2]=20.
        fronts=torch.tensor([[True,True],[True,True],[True,False]])
        cost,clear,valid,lower=core.transfer_support_height(root,bottom,loaded,fronts,torch.ones(3,dtype=torch.bool))
        torch.testing.assert_close(clear,torch.tensor([.4,.3,.3]));self.assertTrue(valid.all())
        torch.testing.assert_close(lower,torch.tensor([.38,.38,.35]))
        torch.testing.assert_close(cost,torch.tensor([0.,.64,.25]),atol=1e-5,rtol=1e-5)

    def test_height_rejects_extrapolation_missing_and_degenerate_support(self):
        bottom=torch.tensor([[[.4,.2,.5],[.4,-.2,.5],[-.4,.2,0.],[-.4,-.2,0.]]]).repeat(4,1,1)
        root=torch.tensor([[1.,0.,.5],[0.,0.,.5],[0.,0.,.5],[0.,0.,.5]])
        loaded=torch.ones(4,4,dtype=torch.bool);loaded[1,2:]=False
        bottom[2,:,1]=0.;bottom[3,:,:]=float('nan')
        cost,clear,valid,_=core.transfer_support_height(root,bottom,loaded,torch.ones(4,2,dtype=torch.bool),torch.ones(4,dtype=torch.bool))
        self.assertFalse(valid.any());self.assertEqual(cost.sum().item(),0.)
        self.assertTrue(torch.isfinite(clear).all())

    def test_rear_transfer_grace_progress_support_and_mask(self):
        age=torch.zeros(2,2);x=torch.zeros(2,2);m=torch.tensor([True,False])
        for _ in range(50):
            age,cost,_=core.rear_transfer_stall(torch.ones(2,dtype=torch.bool),torch.zeros(2,2,dtype=torch.bool),x,x,age,m,.02)
        self.assertLess(cost[0].item(),1e-5);self.assertEqual(cost[1],0)
        for _ in range(60):
            age,cost,_=core.rear_transfer_stall(torch.ones(2,dtype=torch.bool),torch.zeros(2,2,dtype=torch.bool),x,x,age,m,.02)
        self.assertEqual(cost[0],1)
        new,_,_=core.rear_transfer_stall(torch.ones(2,dtype=torch.bool),torch.zeros(2,2,dtype=torch.bool),x+.01,x,age,m,.02)
        self.assertTrue((new[0]<age[0]).all())
        _,cost,_=core.rear_transfer_stall(torch.ones(2,dtype=torch.bool),torch.ones(2,2,dtype=torch.bool),x,x,age,m,.02)
        self.assertEqual(cost.sum(),0)

    def test_descent_tracking_gate_uses_thigh_validity_not_knee_and_is_phase_scoped(self):
        file=ROOT/'v11_platform_transition.py';tree=ast.parse(file.read_text())
        names={'rear_thigh_cost','descent_stance_quality'}
        s=dict(thigh_valid=torch.tensor([[True,False]]*3),knee_valid=torch.zeros(3,2,dtype=torch.bool),
               thigh_cost=torch.tensor([[1.,4.]]*3),knee_active=torch.tensor([True,False,True]),
               descent=torch.tensor([True,True,False]),descent_body_cost=torch.ones(3))
        ns={'torch':torch,'transition_state':lambda _:s}
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),str(file),'exec'),ns)
        env=NS(cfg=NS(v11_platform_transition=NS(tracking_floor=.25)))
        torch.testing.assert_close(ns['rear_thigh_cost'](env),torch.tensor([1.,0.,1.]))
        quality=ns['descent_stance_quality'](env)
        self.assertGreater(quality[0],.25);self.assertLess(quality[0],1)
        torch.testing.assert_close(quality[1:],torch.ones(2))
    def test_retry_lift_descent_lift_has_feedback_without_profitable_discounted_loop(self):
        phi=torch.zeros(1,2,2);paid=torch.zeros(1,2,dtype=torch.bool);enabled=~paid
        credits=[]
        for z in (.09,.24,.09,.24,.09):
            p=torch.tensor([[[.65,0.,z],[.65,0.,z]]])
            phi,delta=core.retry_potential(p,torch.tensor([.25]),1.,phi,torch.tensor([True]),paid,enabled)
            credits.append(delta[0,0].item())
        self.assertGreater(credits[1],0);self.assertLess(credits[2],0)
        self.assertGreater(credits[3],0)
        self.assertAlmostEqual(sum(.99**i*r for i,r in enumerate(credits)),0.,places=6)

    def test_support_freezes_bounded_potential_and_side_order_does_not_change_credit(self):
        p=torch.tensor([[[.65,0.,.24],[.4,0.,.09]]]);h=torch.tensor([.25])
        prev=torch.zeros(1,2,2);paid=torch.zeros(1,2,dtype=torch.bool);on=~paid
        phi,a=core.retry_potential(p,h,1.,prev,torch.tensor([True]),paid,on)
        swapped,b=core.retry_potential(p.flip(1),h,1.,prev,torch.tensor([True]),paid,on)
        torch.testing.assert_close(a,b)
        frozen,delta=core.retry_potential(p*0,h,1.,phi,torch.tensor([True]),on,on)
        torch.testing.assert_close(frozen,phi)
        self.assertTrue((delta<=0).all())

    def contact(self,force=(-100.,0.,10.),height=.25,center=(.92,0.,.15),velocity=.3,mask=True):
        p=torch.tensor([[center]*4]);f=torch.tensor([[force]*4]);v=torch.full((1,4),velocity)
        return (p,f,torch.tensor([height]),1.,v,v,torch.tensor([True]),
                torch.zeros(1,4,dtype=torch.bool),torch.zeros(1,4,dtype=torch.long),torch.tensor([mask]),.02)

    def test_wall_impact_once_until_sustained_release(self):
        args=list(self.contact());count=0
        for _ in range(10):
            hold,release,event,cost=core.wall_contact_cost(*args)
            args[7]=hold;args[8]=release;count+=int(event)
            self.assertGreater(cost.item(),0);self.assertLessEqual(cost.item(),1)
        self.assertEqual(count,1)
        args[1].zero_()
        for _ in range(4):
            hold,release,_,_=core.wall_contact_cost(*args);args[7]=hold;args[8]=release
        args[1][...,0]=-100
        self.assertTrue(core.wall_contact_cost(*args)[2].item())

    def test_wall_gate_does_not_punish_airborne_clearance_deck_or_light_edge_touch(self):
        for args in [self.contact(center=(.92,0.,.45)),self.contact(force=(0.,0.,100.)),
                     self.contact(force=(-15.,0.,5.)),self.contact(mask=False),
                     self.contact(center=(1.5,0.,.34))]:
            _,_,impact,squeeze=core.wall_contact_cost(*args)
            self.assertFalse(impact.item());self.assertEqual(squeeze.item(),0)
        args=list(self.contact(velocity=0.))
        _,_,impact,squeeze=core.wall_contact_cost(*args)
        self.assertFalse(impact.item());self.assertGreater(squeeze.item(),0)

    def test_recovery_requires_continuous_posture_speed_and_net_travel(self):
        frames=torch.zeros(1,dtype=torch.long);start=torch.zeros(1);paid=torch.zeros(1,dtype=torch.bool)
        events=0
        for k in range(150):
            good=torch.tensor([k!=40]);x=torch.tensor([.012*k]);v=torch.tensor([.6])
            frames,start,paid,event=core.stable_recovery_event(good,x,v,v,frames,start,paid,torch.tensor([True]),.02)
            events+=int(event)
            if k==40:self.assertEqual(frames.item(),0)
            if k<82:self.assertFalse(event.item())
        self.assertEqual(events,1)

    def test_stationary_or_wrong_speed_cannot_claim_recovery_bonus(self):
        for speed in (0.,1.2):
            frames=torch.zeros(1,dtype=torch.long);start=torch.zeros(1);paid=torch.zeros(1,dtype=torch.bool)
            for k in range(100):
                frames,start,paid,event=core.stable_recovery_event(torch.tensor([True]),torch.tensor([k*.02]),
                    torch.tensor([speed]),torch.tensor([.6]),frames,start,paid,torch.tensor([True]),.02)
                self.assertFalse(event.item())

    def test_terminal_correction_timeout_bootstrap_and_event_dt_budgets(self):
        tree=ast.parse((ROOT/'v11_high_platform.py').read_text());names={'_potential_reward','wall_impact_cost','wall_squeeze_cost','stable_recovery_reward'}
        s={'mask':torch.tensor([True,False]),'style_valid':torch.tensor([True,True]),
           'front_phi':torch.ones(2,2,2),'lift_potential_delta':torch.tensor([.19,.19]),
           'wall_impact':torch.tensor([True,False]),'wall_squeeze':torch.tensor([1.,0.]),'stable_event':torch.tensor([True,False])}
        scope={'state':lambda _:s}
        exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names],type_ignores=[]),'runtime','exec'),scope)
        env=NS(step_dt=.02,cfg=NS(single_platform=NS(potential_gamma=.99)),
               termination_manager=NS(terminated=torch.ones(2,dtype=torch.bool),time_outs=torch.zeros(2,dtype=torch.bool)))
        r=scope['_potential_reward'](env,s,'lift_potential_delta','front_phi',0)*env.step_dt
        torch.testing.assert_close(r,torch.tensor([-.8,0.]))
        env.termination_manager.time_outs[:]=True
        torch.testing.assert_close(scope['_potential_reward'](env,s,'lift_potential_delta','front_phi',0)*env.step_dt,torch.tensor([.19,0.]))
        self.assertAlmostEqual((scope['wall_impact_cost'](env)*env.step_dt*-.75)[0].item(),-.75)
        self.assertAlmostEqual((scope['stable_recovery_reward'](env)*env.step_dt*2.5)[0].item(),2.5)
        self.assertAlmostEqual((scope['wall_squeeze_cost'](env)*env.step_dt*-1.5)[0].item(),-.03)

if __name__=='__main__':unittest.main(verbosity=2)
