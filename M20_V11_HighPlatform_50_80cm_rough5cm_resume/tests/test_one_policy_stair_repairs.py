"""Mixed stair contracts: physical credit, rear closure and per-geometry speed."""
import ast
import copy
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import torch

from test_one_policy import load_functions, PACKAGE
from test_one_policy_curriculum import mod as curriculum
from test_one_policy_commands import cmd

LANDING = 'tasks/manager_based/locomotion/velocity/mdp/v11_landing.py'
CONTINUOUS = 'tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py'


class PhysicalStairTests(unittest.TestCase):
    def test_reward_geometry_isolated_from_rough_and_actor_contract(self):
        fn = load_functions(CONTINUOUS, {'v11_reward_terrain_masks'})['v11_reward_terrain_masks']
        env = NS(cfg=NS(one_policy_mixed_terrain=True,
                        v11_perception=NS(ascending_stair_terrain_type_ids=(3,), stair_terrain_type_ids=(2, 3))),
                 scene=NS(terrain=NS(terrain_types=torch.tensor([0, 1, 2, 3, 4, 3]))))
        forward = torch.tensor([True, True, True, True, True, False])
        up, down = fn(env, forward)
        self.assertEqual(up.tolist(), [False, False, False, True, False, False])
        self.assertEqual(down.tolist(), [False, False, True, False, False, False])
        env.cfg.one_policy_mixed_terrain = False
        legacy_up, legacy_down = fn(env, forward)
        torch.testing.assert_close(legacy_up, forward)
        torch.testing.assert_close(legacy_down, forward)

    def test_first_physical_reward_and_top_have_same_budget_at_two_rates(self):
        landing = dict(landing_event=torch.ones(5, dtype=torch.bool),
                       alternating_completion_event=torch.zeros(5, dtype=torch.bool),
                       platform_exit_event=torch.ones(5, dtype=torch.bool))
        functions = load_functions('one_policy_mdp.py', {'stair_direction_mask',
            'stair_physical_completion_reward', 'stair_alternating_bonus', 'stair_top_success_reward'},
            {'v11_state': lambda env: dict(landing=landing)})
        env = NS(cfg=NS(v11_perception=NS(ascending_stair_terrain_type_ids=(3,), stair_terrain_type_ids=(2,3))),
                 scene=NS(terrain=NS(terrain_types=torch.arange(5))))
        for dt in (.01, .02):
            env.step_dt = dt
            torch.testing.assert_close(functions['stair_physical_completion_reward'](env) * dt,
                                       torch.tensor([0.,0.,0.,1.,0.]))
            self.assertFalse(functions['stair_alternating_bonus'](env).any())
            torch.testing.assert_close(functions['stair_top_success_reward'](env) * dt * 5.,
                                       torch.tensor([0.,0.,0.,5.,0.]))

    def test_either_side_can_complete_but_missing_clearance_support_or_contact_cannot(self):
        functions = load_functions(LANDING, {'v11_softalt_candidate_ready',
            'v11_classify_soft_alternation', 'v11_latch_responsible_front_wheel'})
        shape = (4, 2)
        clearance = torch.ones(shape, dtype=torch.bool)
        crossing = clearance.clone(); support = clearance.clone()
        contact = torch.zeros(shape, dtype=torch.bool)
        clearance[1] = False; support[2] = False; contact[3] = True
        # Even a non-preferred side and an unloaded previous anchor may complete.
        ready = functions['v11_softalt_candidate_ready'](clearance, crossing, support, contact,
            torch.zeros(shape, dtype=torch.bool), torch.ones(4,dtype=torch.bool),
            torch.zeros(4,dtype=torch.bool), soft_alternation=True)
        self.assertEqual(ready.any(1).tolist(), [True,False,False,False])
        classify = functions['v11_classify_soft_alternation']
        first = classify(torch.tensor([-1]), torch.tensor([[True,False]]))
        repeated = classify(torch.tensor([0]), torch.tensor([[True,False]]))
        alternating = classify(torch.tensor([0]), torch.tensor([[False,True]]))
        self.assertTrue(first['first_completion'].item())
        self.assertTrue(repeated['event'].item()); self.assertFalse(repeated['alternating_completion'].item())
        self.assertTrue(alternating['event'].item()); self.assertTrue(alternating['alternating_completion'].item())

    def test_style_never_terminates_but_measured_contact_does(self):
        soft = load_functions(LANDING, {'v11_softalt_termination'})['v11_softalt_termination']
        state = dict(vertical_contact=torch.tensor([[False,False],[True,False]]),
                     same_side_repeat_event=torch.ones(2,dtype=torch.bool),
                     alternation_violation_confirmed=torch.ones(2,dtype=torch.bool))
        fn = load_functions(CONTINUOUS, {'v11_confirmed_front_riser_contact'}, {
            'SceneEntityCfg': lambda name:NS(name=name), 'v11_state': lambda *a,**k:dict(landing=state),
            'v11_softalt_termination':soft})['v11_confirmed_front_riser_contact']
        env = NS(cfg=NS(v11_perception=NS(soft_alternation=True)))
        self.assertEqual(fn(env).tolist(), [False,True])

    def test_stair_failure_cost_matches_event_scale_without_penalizing_timeout(self):
        functions = load_functions('one_policy_mdp.py', {'failure_termination','platform_mask'},
                                  {'platform_success':lambda env: torch.zeros(4,dtype=torch.bool)})
        env = NS(cfg=NS(one_policy_columns={'stairs':(2,)}, high_platform=NS(terrain_type_ids=(3,))),
                 scene=NS(terrain=NS(terrain_types=torch.tensor([1,2,2,3]))),
                 step_dt=.02, termination_manager=NS(terminated=torch.tensor([True,True,False,False]),
                    time_outs=torch.tensor([False,False,True,True])))
        torch.testing.assert_close(functions['failure_termination'](env)*.02*5,
                                   torch.tensor([.1,5.,0.,5.]))


class DescentClosureTests(unittest.TestCase):
    def make_scene(self):
        helpers = load_functions(LANDING, {'v11_select_next_uncredited_riser', 'v11_confirm_support'})
        helpers.update(Articulation=object, _v11_initialize_landing=lambda *a: None,
                       wheel_positions_yaw=lambda asset,ids: asset.data.body_pos_w[:, ids, :2])
        functions = load_functions(CONTINUOUS, {'_v11_descent_state','v11_descent_phase_active'}, helpers)
        cfg = NS(encounter_riser_switch_distance=.15, target_loss_release_steps=3,
                 enable_persistent_descent_rear_phase=True, wheel_radius=.09, front_margin=.01,
                 upper_support_tolerance=.04, contact_force_threshold=1.,
                 descent_front_support_confirmation_frames=3, descent_rear_support_confirmation_frames=3,
                 descent_rear_follow_timeout_frames=200, descent_rear_roll_speed_scale=.5)
        body = torch.tensor([[[1.2,.2,.09],[1.2,-.2,.09],[.6,.2,.29],[.6,-.2,.29]]])
        asset = NS(data=NS(root_pos_w=torch.zeros(1,3), root_quat_w=torch.tensor([[1.,0.,0.,0.]]),
                           body_pos_w=body, joint_vel=torch.zeros(1,2), root_lin_vel_b=torch.zeros(1,3)))
        forces = torch.zeros(1,4,3); forces[:,:,2] = 100.
        env = NS(num_envs=1, device='cpu', cfg=NS(v11_perception=cfg), episode_length_buf=torch.tensor([1]),
                 scene=NS(sensors={'contact_forces':NS(data=NS(net_forces_w=forces))}),
                 _v11_front_body_ids=[0,1], _v11_rear_body_ids=[2,3],
                 _v11_front_contact_ids=[0,1], _v11_rear_contact_ids=[2,3],
                 _v11_rear_wheel_joint_ids=torch.tensor([0,1]))
        risers = dict(valid=torch.tensor([[True,False]]), riser_x=torch.tensor([[1.,2.]]),
                      riser_y=torch.zeros(1,2), riser_lower_world=torch.zeros(1,2))
        def step():
            env.episode_length_buf += 1
            return functions['_v11_descent_state'](env, asset, risers, torch.tensor([True]))
        return env, asset, risers, step

    def test_rear_finishes_original_edge_after_scan_moves_to_next_edge(self):
        env, asset, risers, step = self.make_scene()
        for _ in range(3): state = step()
        self.assertTrue(state['front_complete'].item()); self.assertFalse(state['rear_complete'].item())
        # A different lower tread becomes visible while the old edge is behind.
        risers['riser_x'][0,0] = 1.5; risers['riser_lower_world'][0,0] = -.2
        for _ in range(12):
            state = step()
            self.assertTrue(state['target_active'].item())
            self.assertEqual(state['target_lower_z'].item(), 0.)
            self.assertFalse(state['completion_event'].item())
        asset.data.body_pos_w[:,2:,0] = 1.2
        asset.data.body_pos_w[:,2:,2] = .09
        events = 0
        for _ in range(3): events += int(step()['completion_event'].item())
        self.assertEqual(events, 1)
        self.assertEqual(state['last_completed_world_xy'][0,0].item(), 1.)
        state = step()
        self.assertFalse(state['completion_event'].item())
        self.assertAlmostEqual(state['reference_lower_z'].item(), -.2, places=6)

    def test_locked_rear_follow_expires_without_a_fake_completion(self):
        env, asset, risers, step = self.make_scene()
        for _ in range(3): state = step()
        risers['valid'][:] = False
        for _ in range(200):
            state = step()
            self.assertFalse(state['completion_event'].item())
        self.assertFalse(state['target_active'].item())
        self.assertFalse(state['reference_valid'].item())


class StairSpeedTests(unittest.TestCase):
    def setUp(self):
        self.columns = dict(flat=(0,), rough=(1,), slope=(2,), stairs=(3,4), platform=(5,))
        self.s = curriculum.TerrainSchedule(2,'cpu',self.columns)

    def observe(self, cap=.8, passed=True, exposure=.6, hits=0, n=64, probe=True):
        collision = torch.zeros(n,dtype=torch.bool); collision[:hits] = True
        return self.s.observe_stair_speed(torch.full((n,),3), torch.full((n,),4),
            torch.full((n,),passed), collision, torch.full((n,),cap),
            torch.full((n,),probe), torch.full((n,),exposure))

    def test_height_direction_speed_bands_and_stale_episode_isolation(self):
        self.s.stage = 7; self.s.platform_frontier = 4
        self.assertEqual(self.s.stair_speed_limits(torch.tensor([3]),torch.tensor([4])).item(),
                         torch.tensor(.8).item())
        result = self.observe(n=128)
        self.assertEqual(result['stair_speed_gate_trial'].sum().item(),64)
        torch.testing.assert_close(self.s.stair_speed_limits(torch.tensor([3,4,3]), torch.tensor([4,4,0])),
                                   torch.tensor([1.2,.8,.8]))
        self.assertFalse(self.observe(cap=.8,passed=False,hits=64)['stair_speed_gate_trial'].any())
        self.observe(cap=1.2)
        self.assertAlmostEqual(self.s.stair_speed_limits(torch.tensor([3]),torch.tensor([4])).item(),1.5)
        self.observe(cap=1.5,passed=False,exposure=0.,hits=64)
        self.assertAlmostEqual(self.s.stair_speed_limits(torch.tensor([3]),torch.tensor([4])).item(),1.2,places=6)

    def test_short_failures_count_no_exposure_cannot_pass_and_contacts_block(self):
        self.assertEqual(self.observe(passed=False,exposure=0.)['stair_speed_gate_trial'].sum().item(),64)
        self.assertEqual(self.s.stair_speed_levels[3,4].item(),0)
        self.assertFalse(self.observe(exposure=0.)['stair_speed_gate_qualified'].any())
        self.assertEqual(self.s.stair_speed_levels[3,4].item(),0)
        self.observe(hits=4)
        self.assertEqual(self.s.stair_speed_levels[3,4].item(),0)
        self.assertFalse(self.observe(probe=False)['stair_speed_gate_trial'].any())

    def test_speed_evidence_restores_independently_of_environment_count(self):
        self.observe(n=20)
        restored = curriculum.TerrainSchedule(8192,'cpu',self.columns)
        restored.restore(copy.deepcopy(self.s.snapshot()))
        self.assertEqual(len(restored.stair_speed_windows['3:4']),20)
        self.s = restored
        self.observe(n=44)
        self.assertEqual(self.s.stair_speed_levels[3,4].item(),1)

    def test_command_cap_latched_until_reset_and_exposure_uses_filtered_command(self):
        tree = ast.parse((PACKAGE/'one_policy_mdp.py').read_text(encoding='utf-8'))
        cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='OnePolicyVelocityCommand')
        class Base:
            def __init__(self,cfg,env):
                self.num_envs=2; self.device='cpu'; self._v6_env=env
                self.vel_command_b=torch.zeros(2,3)
                self.is_standing_env=torch.zeros(2,dtype=torch.bool)
                self.is_heading_env=self.is_standing_env.clone()
                self.v11_path_heading_w=torch.zeros(2); self.v11_path_origin_w=torch.zeros(2,2)
            def reset(self, ids): self._resample_command(ids)
        mode = torch.tensor([3,3])
        ns = dict(torch=torch, UniformThresholdVelocityCommand=Base,
                  sample_profiles=cmd.sample_profiles, slew_command=cmd.slew_command,
                  heading_hold_rate=cmd.heading_hold_rate,
                  wrap_angle=lambda x:torch.atan2(torch.sin(x),torch.cos(x)),
                  phase_command_mode=lambda env:mode)
        exec(compile(ast.Module(body=[cls],type_ignores=[]),'command_adapter','exec'),ns)
        class Scene(dict): pass
        scene = Scene(robot=NS(data=NS(root_quat_w=torch.tensor([[1.,0.,0.,0.]]).repeat(2,1))))
        scene.terrain = NS(terrain_types=torch.tensor([3,4]), terrain_levels=torch.tensor([4,4]))
        self.s.stair_speed_levels[3,4] = 1
        env = NS(num_envs=2, step_dt=.02, scene=scene, _one_policy_schedule=self.s,
                 _one_policy_route={'heading':torch.zeros(2), 'origin':torch.zeros(2,2)})
        term = ns['OnePolicyVelocityCommand'](None,env)
        term._update_command()
        torch.testing.assert_close(term.stair_speed_cap,torch.tensor([1.2,.8]))
        self.assertFalse(term.stair_speed_exposure_s.any())
        term._sample[:,1] = 1.
        for _ in range(100): term._update_command()
        self.assertTrue(term.stair_speed_probe.all())
        self.assertTrue((term.stair_speed_exposure_s >= .5).all())
        self.s.stair_speed_levels[3,4] = 2
        mode[:] = 6; term._update_command()
        mode[:] = 3; term._update_command()
        torch.testing.assert_close(term.stair_speed_cap,torch.tensor([1.2,.8]))
        other_exposure = term.stair_speed_exposure_s[1].clone()
        term.reset(torch.tensor([0]))
        self.assertEqual(term.stair_speed_exposure_s[0].item(),0.)
        torch.testing.assert_close(term.stair_speed_exposure_s[1],other_exposure)
        term._update_command()
        torch.testing.assert_close(term.stair_speed_cap,torch.tensor([1.5,.8]))


if __name__ == '__main__':
    unittest.main()
