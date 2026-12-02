"""CPU contracts for terrain-specific stair and transition safeguards."""
import importlib.util
from pathlib import Path
import unittest
import ast
from types import SimpleNamespace as NS

import torch

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "source/m20_v11/m20_v11/multi_terrain_guard.py"
spec = importlib.util.spec_from_file_location("multi_terrain_guard", path)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class TerrainGuardTests(unittest.TestCase):
    def test_v11_alternating_phase_expands_to_two_wheels_without_mutation(self):
        source = (ROOT / 'source/m20_v11/m20_v11/tasks/manager_based/locomotion/velocity/mdp/v11_continuous.py').read_text(encoding='utf-8')
        start = source.index('    phase_active = target_active[:, None]')
        stop = source.index('\n    wheel_yaw =', start)
        import textwrap
        block = compile(textwrap.dedent(source[start:stop]), 'v11_phase_mask', 'exec')
        for soft in (False, True):
            target = torch.tensor([True, False, True])
            eligible = torch.tensor([[True, False], [False, True], [False, True]])
            scope = dict(target_active=target, eligible_sides=eligible, soft_alternation=soft)
            exec(block, scope)
            expected = target[:, None] if soft else torch.tensor([[True, False], [False, False], [False, True]])
            torch.testing.assert_close(scope['phase_active'], expected)
            torch.testing.assert_close(target, torch.tensor([True, False, True]))

    def test_only_ascending_columns_with_forward_command_are_selected(self):
        types = torch.tensor([0, 1, 2, 1, 4])
        vx = torch.tensor([0.5, 0.5, 0.5, -0.2, 0.5])
        self.assertEqual(guard.ascending_stair_mask(types, (1,), vx).tolist(),
                         [False, True, False, False, False])
        self.assertFalse(guard.ascending_stair_mask(types, (), vx).any())

    def test_support_requires_upward_force(self):
        forces = torch.tensor([[[0., 0., 10.], [20., 0., 0.], [0., 0., 0.], [0., 0., 4.]]])
        self.assertEqual(guard.supported_wheels(forces).tolist(), [[True, False, False, False]])

    def test_one_lift_is_allowed_two_or_more_are_marked(self):
        support = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 1], [0, 0, 1, 1], [0, 0, 0, 1]], dtype=torch.bool)
        wheel_y = torch.tensor([[.3, -.3, .3, -.3]]).repeat(4, 1)
        front_x = torch.zeros((4, 2))
        width, simultaneous, skip = guard.stair_safety_values(
            support, wheel_y, torch.ones(4, dtype=torch.bool), front_x, torch.zeros(4))
        self.assertEqual(simultaneous.tolist(), [False, False, True, True])
        self.assertFalse(skip.any())
        self.assertTrue((width == 0).all())

    def test_spacing_and_uncredited_next_riser(self):
        support = torch.ones((3, 4), dtype=torch.bool)
        wheel_y = torch.tensor([[.3, -.3, .3, -.3], [.05, -.05, .3, -.3], [.3, -.3, .3, -.3]])
        front_x = torch.tensor([[.1, .2], [.1, .1], [.6, .1]])
        width, _, skip = guard.stair_safety_values(support, wheel_y, torch.ones(3, dtype=torch.bool),
                                                    front_x, torch.tensor([.2, .2, .2]))
        self.assertEqual((width > 0).tolist(), [False, True, False])
        self.assertEqual(skip.tolist(), [False, False, True])
        _, _, inactive_skip = guard.stair_safety_values(support, wheel_y, torch.zeros(3, dtype=torch.bool),
                                                        front_x, torch.tensor([.2, .2, .2]))
        self.assertFalse(inactive_skip.any())

    def test_rear_fold_and_reach_are_bounded(self):
        rear_x = torch.tensor([[-.4, -.4], [-.7, -.7], [-.4, -.4]])
        hip_x = torch.tensor([[-.3, -.3]]).repeat(3, 1)
        knee = torch.tensor([[-.6, -.6], [-.6, -.6], [0., 0.]])
        default = torch.tensor([[-.6, -.6]]).repeat(3, 1)
        cost = guard.rear_posture_cost(rear_x, hip_x, knee, default)
        self.assertEqual(float(cost[0]), 0.)
        self.assertGreater(float(cost[1]), 0.)
        self.assertGreater(float(cost[2]), 0.)
        self.assertTrue((cost <= 1).all())

    def test_depth_specific_skip_and_platform_pair_lift_exclusion(self):
        support = torch.tensor([[False, False, True, True]]).repeat(3, 1)
        y = torch.tensor([[.3, -.3, .3, -.3]]).repeat(3, 1)
        x = torch.tensor([[.3, .3]]).repeat(3, 1)
        _, lifts, skips = guard.stair_safety_values(support, y, torch.ones(3, dtype=torch.bool),
            x, torch.zeros(3), step_width=torch.tensor([.25, .4, .25]))
        mask = guard.ascending_stair_mask(torch.tensor([6, 9, 16]), (6, 7, 8, 9), torch.full((3,), .3))
        self.assertEqual(skips.tolist(), [True, False, True])
        self.assertEqual((lifts & mask).tolist(), [True, True, False])

    def test_actual_guard_allows_support_transfer_but_still_terminates_skip(self):
        tree = ast.parse(path.read_text(encoding='utf8'))
        names = {'_state', 'invalid_stair_motion'}
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        for n in nodes:
            n.body = [v for v in n.body if not isinstance(v, ast.ImportFrom)]
        base = {'landing': {'target_active': torch.ones(2, dtype=torch.bool),
                            'target_riser_x': torch.ones(2), 'landing_event': torch.zeros(2, dtype=torch.bool),
                            'clearance': torch.zeros(2, 2, dtype=torch.bool),
                            'crossing': torch.zeros(2, 2, dtype=torch.bool),
                            'current_completed_side': torch.full((2,), -1)},
                'descent': {'target_active': torch.zeros(2, dtype=torch.bool),
                            'completion_event': torch.zeros(2, dtype=torch.bool)},
                'valid': torch.ones(2, 2, dtype=torch.bool)}
        base['landing']['reference_riser_world_xy'] = torch.zeros(2,2)
        ns = dict(vars(guard)); ns['v11_state'] = lambda env: base
        exec(compile(ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[])), 'guard_adapter', 'exec'), ns)
        wheel_names = ['fl_wheel','fr_wheel','hl_wheel','hr_wheel']
        def bodies(name, preserve_order=False):
            return ([4,5], name) if isinstance(name, list) else ([wheel_names.index(name)], [name])
        positions = torch.zeros(2,6,3)
        positions[:, :4, 1] = torch.tensor([.3,-.3,.3,-.3])
        robot = NS(find_bodies=bodies, find_joints=lambda names,preserve_order:([0,1],names),
                   data=NS(body_pos_w=positions, root_pos_w=torch.zeros(2,3),
                           root_quat_w=torch.tensor([[1.,0.,0.,0.]]).repeat(2,1),
                           joint_pos=torch.full((2,2),-.6), default_joint_pos=torch.full((2,2),-.6)))
        force = torch.zeros(2,4,3); force[:,2:,2] = 30.
        contacts = NS(find_bodies=bodies,data=NS(net_forces_w=force))
        class Scene(NS):
            def __getitem__(self,key): return getattr(self,key)
        cfg = NS(support_force=5., min_width=.25, step_width=.30, skip_margin=.03, violation_time_s=.06,
                 terminate_on_multi_lift=False, front_lift_min_height=.01,
                 rear_free_reach=.18,rear_reach_scale=.15,knee_slack=.2,knee_scale=.2,
                 uneven_height=.08,flat_height_tolerance=.06,flat_confirmation_s=.1,recovery_duration_s=1.5)
        env = NS(num_envs=2,device='cpu',step_dt=.02,common_step_counter=0,episode_length_buf=torch.ones(2,dtype=torch.long),
                 cfg=NS(multi_terrain_guard=cfg,v11_perception=NS(ascending_stair_terrain_type_ids=(6,),
                     stair_terrain_type_ids=(2,6),forward_command_threshold=.05,wheel_radius=.09)),
                 scene=Scene(robot=robot,sensors={'contact_forces':contacts},terrain=NS(terrain_types=torch.tensor([6,16]))),
                 command_manager=NS(get_command=lambda key:torch.tensor([[.3,0.,0.]]).repeat(2,1)))
        for step in range(20):
            env.common_step_counter = step
            done = ns['invalid_stair_motion'](env)
        self.assertEqual(done.tolist(), [False, False])
        self.assertFalse(env._multi_terrain_guard['episode_violation'].any())
        # Reset only the platform during the same control step. The stair's
        # contact debounce must not count a fourth physical frame.
        saved = {k: v[0].clone() for k, v in env._multi_terrain_guard.items()
                 if isinstance(v, torch.Tensor)}
        env.episode_length_buf[1] = 0
        env._multi_terrain_guard['last_step'][1] = -1
        ns['invalid_stair_motion'](env)
        for key, value in saved.items():
            torch.testing.assert_close(env._multi_terrain_guard[key][0], value, msg=key)
        self.assertEqual(env._multi_terrain_guard['lift_frames'][0].item(), 20)
        positions[:, :2, 0] = 1.5
        for step in range(20, 23):
            env.common_step_counter = step
            done = ns['invalid_stair_motion'](env)
        self.assertEqual(done.tolist(), [True, False])
        self.assertEqual(env._multi_terrain_guard['episode_violation'].tolist(), [True, False])

    def test_contact_points_distinguish_wall_tread_sidewall_and_neighbor(self):
        # Only contact 0 acts against travel and lies on the target riser.
        force = torch.tensor([[18.], [200.], [60.], [90.], [300.]])
        points = torch.tensor([[1.,0.,.1], [1.,0.,.2], [1.,0.,.1], [1.4,0.,.1], [1.,0.,.1]])
        normals = torch.tensor([[-1.,0.,0.], [0.,0.,1.], [0.,1.,0.], [-1.,0.,0.], [1.,0.,0.]])
        args = (force, points, normals, torch.tensor([[5]]), torch.tensor([[0]]),
                torch.zeros(1,3), torch.zeros(1), torch.tensor([[1.]]), torch.zeros(1,1),
                torch.zeros(1,1), torch.tensor([[.2]]), torch.ones(1,1,dtype=torch.bool))
        fn, counts = guard.contact_point_riser_forces(*args, capacity=5)
        self.assertEqual(fn.tolist(), [18.])
        self.assertEqual(counts.tolist(), [1])
        with self.assertRaisesRegex(RuntimeError, 'overflow'):
            guard.contact_point_riser_forces(*args, capacity=4)
        # Rotate scene by 90 degrees: the measured physical result is invariant.
        points2 = points.clone(); points2[:,0] = -points[:,1]; points2[:,1] = points[:,0]
        normals2 = normals.clone(); normals2[:,0] = -normals[:,1]; normals2[:,1] = normals[:,0]
        rotated = (force, points2, normals2, *args[3:7], torch.tensor([[1.]]), *args[8:])
        rotated = list(rotated); rotated[6] = torch.tensor([torch.pi/2])
        fn2, _ = guard.contact_point_riser_forces(*rotated, capacity=5)
        torch.testing.assert_close(fn, fn2)

    def test_first_front_lift_and_landing_funnel_counts_once_and_resets(self):
        p = guard.StairProgress(2, 'cpu')
        support = torch.ones(2,4,dtype=torch.bool)
        z = torch.zeros(2,4)
        active = torch.tensor([True,False]); dirty = torch.ones(2,dtype=torch.bool)
        landing = dict(clearance=torch.zeros(2,2,dtype=torch.bool), crossing=torch.zeros(2,2,dtype=torch.bool),
                       landing_event=torch.zeros(2,dtype=torch.bool), current_completed_side=torch.full((2,),-1),
                       reference_riser_world_xy=torch.zeros(2,2))
        def update():
            p.update(landing,support,z,active,dirty,torch.tensor([5,0]),torch.zeros(2),.02,.01,
                     torch.tensor([[12.,3.],[0.,0.]]))
        update()
        support[:,0] = False
        update()  # Pure unloading is not a physical lift.
        self.assertFalse(p.seen.any())
        z[:,0] = .04
        update(); update()
        self.assertEqual(p.first_side.tolist(), [0,-1])
        landing['landing_event'][0] = True; landing['current_completed_side'][0] = 1
        update()  # The other wheel's landing must not complete the first lifter's funnel.
        self.assertFalse(p.seen[:,3].any())
        landing['clearance'][0,0] = landing['crossing'][0,0] = True
        landing['landing_event'][0] = True; landing['current_completed_side'][0] = 0
        update()
        landing['landing_event'][:] = False
        update()
        metrics = p.episode_metrics(torch.arange(2))
        self.assertEqual(metrics['stair_first_landing_count'].tolist(), [1,0])
        self.assertEqual(metrics['stair_landing_fl_count'].tolist(), [1,0])
        self.assertEqual(metrics['stair_landing_fr_count'].tolist(), [1,0])
        self.assertEqual(metrics['stair_face_fl_peak_n'].tolist(), [12,0])
        p.reset(torch.tensor([0]))
        self.assertEqual(p.first_side.tolist(), [-1,-1])
        self.assertFalse(p.seen.any())

    def test_recovery_needs_prior_uneven_and_consecutive_flat_support(self):
        seen = torch.tensor([False, False]); frames = torch.zeros(2, dtype=torch.long)
        remaining = torch.zeros(2, dtype=torch.long)
        seen, frames, remaining = guard.update_recovery_state(
            seen, frames, remaining, torch.tensor([True, False]), torch.tensor([False, True]),
            confirm_frames=2, recovery_frames=4)
        self.assertEqual(remaining.tolist(), [0, 0])
        for _ in range(2):
            seen, frames, remaining = guard.update_recovery_state(
                seen, frames, remaining, torch.zeros(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool),
                confirm_frames=2, recovery_frames=4)
        self.assertEqual(remaining.tolist(), [4, 0])
        for _ in range(4):
            seen, frames, remaining = guard.update_recovery_state(
                seen, frames, remaining, torch.zeros(2, dtype=torch.bool), torch.ones(2, dtype=torch.bool),
                confirm_frames=2, recovery_frames=4)
        self.assertEqual(remaining.tolist(), [0, 0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
