"""Exercise the actual landing-state function with CPU tensor scene fixtures."""
from pathlib import Path
from types import SimpleNamespace, ModuleType
from unittest.mock import patch
import ast, importlib.util, json, unittest
import torch
import yaml

ROOT=Path(__file__).resolve().parents[2]
PACKAGE=ROOT/'source/rl_training/rl_training'
MDP=PACKAGE/'tasks/manager_based/locomotion/velocity/mdp'

def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def functions(path,names,scope):
    tree=ast.parse(path.read_text(encoding='utf8'))
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in names]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),scope)

class TargetIntegrationTests(unittest.TestCase):
    def setUp(self):
        transition=module('transition_fixture',PACKAGE/'v11_platform_transition.py')
        pkg=ModuleType('rl_training');pkg.__path__=[]
        self.patch=patch.dict('sys.modules',{'rl_training':pkg,'rl_training.v11_platform_transition':transition})
        self.patch.start();self.addCleanup(self.patch.stop)
        entry=module('entry_fixture',PACKAGE/'v11_stair_entry.py')
        extra=patch.dict('sys.modules',{'rl_training.v11_stair_entry':entry})
        extra.start();self.addCleanup(extra.stop)
        landing=module('landing_fixture',MDP/'v11_landing.py')
        scope=dict(vars(landing));scope.update(Articulation=object)
        functions(MDP/'perceptive_spatial.py',{'wheel_positions_yaw','classify_vertical_riser_contact'},scope)
        functions(MDP/'v11_continuous.py',{'_v11_initialize_landing','_v11_reset_landing',
            '_v11_clear_alternating_target_phase','_v11_softalt_sequence_diagnostic','_v11_alternating_landing_state'},scope)
        self.scope=scope
        bundle=ROOT.parent/'M20_V11_HighPlatform_50_80cm_rough5cm_resume/sim2sim_artifacts/model_v11_fresh_10600_0e476945/env.yaml'
        values=yaml.load(bundle.read_text(encoding='utf8'),Loader=yaml.BaseLoader)['v11_perception']
        def scalar(x):
            if isinstance(x,list):return [scalar(v) for v in x]
            try:return json.loads(x)
            except (ValueError,TypeError):return x
        cfg=SimpleNamespace(**{k:scalar(v) for k,v in values.items()});cfg.strict_stair_step_order=True
        cfg.stair_entry_geometry_guard=True
        cfg.enable_stair_skip_event_credit=True
        names=['fl_wheel','fr_wheel','hl_wheel','hr_wheel','fl_hipy','fr_hipy','fl_knee','fr_knee']
        find=lambda name:([names.index(name)],[name])
        positions=torch.zeros(1,len(names),3);positions[0,:4,2]=.09;positions[0,:2,0]=.4;positions[0,2:,0]=-.4
        asset=SimpleNamespace(find_bodies=find,data=SimpleNamespace(root_pos_w=torch.tensor([[0.,0.,.6]]),
            root_quat_w=torch.tensor([[1.,0.,0.,0.]]),body_pos_w=positions))
        force=torch.zeros_like(positions);force[0,:4,2]=50.
        sensor=SimpleNamespace(find_bodies=find,data=SimpleNamespace(net_forces_w=force))
        self.env=SimpleNamespace(num_envs=1,device='cpu',episode_length_buf=torch.tensor([1]),
            cfg=SimpleNamespace(v11_perception=cfg),scene=SimpleNamespace(sensors={'contact_forces':sensor}))
        self.asset=asset
        self.risers=dict(riser_x=torch.tensor([[1.,1.3]]),riser_y=torch.zeros(1,2),
            riser_height=torch.tensor([[.18,.18]]),riser_lower_world=torch.tensor([[0.,.18]]),valid=torch.ones(1,2,dtype=torch.bool))

    def step(self):
        self.env.episode_length_buf+=1
        return self.scope['_v11_alternating_landing_state'](self.env,self.asset,self.risers,torch.tensor([True]))

    def test_first_visible_l2_does_not_become_l1(self):
        self.risers['valid'][0,0]=False
        state=self.step()
        self.assertFalse(state['reference_valid'].item())
        self.risers['valid'][0,0]=True
        state=self.step()
        self.assertAlmostEqual(state['locked_lower_z'].item(),0.)

    def test_mixed_higher_front_landings_pay_one_skip_not_completion(self):
        self.step()
        # Already past the entry: this locked face must earn its own support.
        self.env._v11_landing['sequence_started'][:]=True
        self.asset.data.body_pos_w[0,:2,0]=torch.tensor([1.45,1.75])
        self.asset.data.body_pos_w[0,:2,2]=torch.tensor([.45,.63])
        events=0
        for _ in range(8):
            state=self.step();events+=int(state['target_skip_event'].item())
            self.assertFalse(state['landing_event'].item())
            self.assertFalse(state['first_tread_completed'].item())
        self.assertEqual(events,1)
        self.assertTrue(state['reference_valid'].item())

    def test_entry_skip_not_double_charged_and_resync_not_first_credit(self):
        self.step()
        self.asset.data.body_pos_w[0,:2,0]=1.45
        self.asset.data.body_pos_w[0,:2,2]=.45
        entry_events=generic_events=0
        for _ in range(7):
            state=self.step()
            entry_events+=int(state['entry_bypass_event'].item())
            generic_events+=int(state['target_skip_event'].item())
            self.assertFalse(state['first_tread_completed'].item())
        self.assertEqual(entry_events,1)
        self.assertEqual(generic_events,0)
        self.assertTrue(state['sequence_started'].item())
        self.assertTrue(state['entry_bypass_paid'].item())
        self.env.episode_length_buf[:]=0
        self.asset.data.body_pos_w[0,:4,2]=.09
        self.asset.data.body_pos_w[0,:2,0]=.4
        state=self.step()
        self.assertFalse(state['entry_bypass_paid'].item())
        self.assertFalse(state['target_skip_paid'].item())

    def test_original_v11_opt_out_has_no_new_credit_state(self):
        self.env.cfg.v11_perception.enable_stair_skip_event_credit=False
        state=self.step()
        self.assertNotIn('first_tread_completed',state)

    def test_actual_b1_support_sets_separate_first_credit(self):
        self.step()
        self.env._v11_landing['clearance'][:]=True
        self.asset.data.body_pos_w[0,0,0]=1.15
        self.asset.data.body_pos_w[0,0,2]=.27
        events=0
        for _ in range(4):
            state=self.step();events+=int(state['first_completion_event'].item())
        self.assertEqual(events,1)
        self.assertTrue(state['first_tread_completed'].item())
        self.assertFalse(state['entry_bypass_paid'].item())

    def test_new_face_resets_skip_debounce_not_entry_ledger(self):
        self.step();state=self.env._v11_landing
        state['target_skip_paid'][:]=True;state['target_skip_count'][:]=3
        state['entry_bypass_paid']=torch.tensor([True])
        self.scope['_v11_clear_alternating_target_phase'](state,torch.tensor([True]))
        self.assertFalse(state['target_skip_paid'].item())
        self.assertEqual(state['target_skip_count'].sum().item(),0)
        self.assertTrue(state['entry_bypass_paid'].item())

    def test_single_front_loaded_on_l2_reports_bypass_once(self):
        self.step()
        self.asset.data.body_pos_w[0,0,0]=1.45
        self.asset.data.body_pos_w[0,0,2]=.45
        events=0
        for _ in range(7):
            state=self.step();events+=int(state['entry_bypass_event'].item())
            self.assertFalse(state['landing_event'].item())
        self.assertEqual(events,1)
        self.assertFalse(state['sequence_started'].item())
        self.env.episode_length_buf[:]=0
        self.asset.data.body_pos_w[0,0,2]=.09
        state=self.step();self.assertFalse(state['entry_bypass_paid'].item())

    def test_l2_compacted_to_slot_zero_is_rejected(self):
        self.risers['riser_lower_world'][:]=torch.tensor([[.18,.36]])
        self.assertFalse(self.step()['reference_valid'].item())

    def test_first_floor_survives_front_wheel_lift_and_resets(self):
        self.risers['valid'][:]=False
        state=self.step()
        self.asset.data.body_pos_w[0,:2,2]=.27
        self.risers['riser_lower_world'][:]=torch.tensor([[.18,.36]])
        self.risers['valid'][:]=True
        self.assertFalse(self.step()['reference_valid'].item())
        self.assertAlmostEqual(state['entry_support_z'].item(),0.)
        self.env.episode_length_buf[:]=0
        self.asset.data.body_pos_w[0,:4,2]=.27
        self.assertTrue(self.step()['reference_valid'].item())
        self.assertAlmostEqual(state['entry_support_z'].item(),.18,places=5)

    def test_scan_loss_alone_keeps_target_when_fronts_still_support_l1(self):
        state=self.step();initial=state['reference_riser_world_xy'].clone()
        # New scan contains only later faces, while both wheels remain loaded
        # at the locked L1 height.
        self.risers['riser_x'][:]=torch.tensor([[1.3,1.6]])
        self.risers['riser_lower_world'][:]=torch.tensor([[.18,.36]])
        self.asset.data.body_pos_w[0,:2,0]=1.75
        self.asset.data.body_pos_w[0,:2,2]=.18+.09
        for _ in range(8):
            state=self.step();self.assertFalse(state['landing_event'].item())
        torch.testing.assert_close(state['reference_riser_world_xy'],initial)
        self.assertTrue(state['reference_valid'].item())
        self.assertEqual(state['skipped_tread_loaded'].item(),0.)

    def test_supported_l1_then_adjacent_l2_and_reset(self):
        self.step();state=self.env._v11_landing
        # Fixture supplies already observed clearance; exercise support/order,
        # not an artificial test of a trajectory integrator.
        state['clearance'][:]=True;state['crossing_clearance_ok'][:]=True
        self.asset.data.body_pos_w[0,:2,0]=1.15;self.asset.data.body_pos_w[0,:2,2]=.27
        events=0
        for _ in range(4):
            state=self.step();events+=int(state['landing_event'].item())
        self.assertEqual(events,1)
        self.assertEqual(state['completed_riser_count'].item(),1)
        self.assertAlmostEqual(state['locked_upper_z'].item(),.36,places=5)
        self.env.episode_length_buf[:]=0
        self.risers['valid'][:]=False
        state=self.step()
        self.assertFalse(state['reference_valid'].item());self.assertFalse(state['sequence_started'].item())

    def test_baseline_still_releases_lost_target(self):
        self.env.cfg.v11_perception.strict_stair_step_order=False
        self.env.cfg.v11_perception.require_first_l1_before_next_edge=False
        self.step();self.risers['valid'][:]=False
        for _ in range(8):state=self.step()
        self.assertFalse(state['reference_valid'].item())

    def test_strict_target_survives_a_single_front_wheel_crossing(self):
        self.step();state=self.env._v11_landing
        self.risers['riser_lower_world'][:]=torch.tensor([[0.,.36]])
        self.risers['riser_x'][:]=torch.tensor([[1.,1.6]])
        self.asset.data.body_pos_w[0,:2,0]=torch.tensor([1.1,1.0])
        self.asset.data.body_pos_w[0,0,2]=.36+.09
        self.asset.data.body_pos_w[0,1,2]=.18+.09
        for _ in range(5):state=self.step()
        self.assertTrue(state['reference_valid'].item())
        self.assertEqual(state['skipped_tread_loaded'].item(),0.)
        self.assertEqual(state['missed_tread_steps'].item(),0)

    def test_joint_skip_resyncs_to_the_observed_loaded_tread(self):
        self.step();state=self.env._v11_landing
        self.risers['riser_lower_world'][:]=torch.tensor([[0.,.36]])
        self.risers['riser_x'][:]=torch.tensor([[1.,1.6]])
        self.risers['valid'][:]=False
        self.asset.data.body_pos_w[0,:2,0]=1.1
        self.asset.data.body_pos_w[0,:2,2]=.36+.09
        count=self.env.cfg.v11_perception.front_support_confirmation_frames
        for _ in range(count):state=self.step()
        self.assertFalse(state['reference_valid'].item())
        self.assertTrue(state['sequence_started'].item())
        self.assertAlmostEqual(state['last_completed_upper_z'].item(),.36,places=5)
        self.assertEqual(state['skipped_tread_loaded'].item(),1.)
        self.risers['valid'][:]=True
        state=self.step()
        self.assertTrue(state['reference_valid'].item())
        self.assertAlmostEqual(state['locked_lower_z'].item(),.36,places=5)
        self.assertAlmostEqual(state['locked_upper_z'].item(),.54,places=5)

    def test_real_state_rejects_repeat_but_accepts_bilateral_completion(self):
        self.step();state=self.env._v11_landing
        state['sequence_started'][:]=True;state['previous_completed_side'][:]=0
        state['last_completed_upper_z'][:]=0.
        state['clearance'][:]=True;state['crossing_clearance_ok'][:]=True
        self.asset.data.body_pos_w[0,0,0]=1.15;self.asset.data.body_pos_w[0,0,2]=.27
        for _ in range(4):
            state=self.step();self.assertFalse(state['landing_event'].item())
        # Same-side lead may wait on the tread for the partner: then count a pair.
        self.asset.data.body_pos_w[0,1,0]=1.15;self.asset.data.body_pos_w[0,1,2]=.27
        events=0
        for _ in range(3):
            state=self.step()
            if state['landing_event'].item():
                events+=1
                self.assertTrue(state['simultaneous_completion_event'].item())
                self.assertFalse(state['first_completion_event'].item())
                self.assertEqual(state['previous_completed_side'].item(),-1)
        self.assertEqual(events,1)

if __name__=='__main__':unittest.main()
