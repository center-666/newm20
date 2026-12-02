"""Phase commands: pre-entry corrections, pair-lift protection and recovery."""
import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import math
import torch
from functools import wraps

PACKAGE = Path(__file__).resolve().parents[1] / 'source/m20_v11/m20_v11'
spec = importlib.util.spec_from_file_location('commands_cpu', PACKAGE / 'one_policy_commands.py')
cmd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cmd)


class CommandTests(unittest.TestCase):
    def test_route_heading_hold_is_wrapped_bounded_and_uses_existing_wz_channel(self):
        err = torch.deg2rad(torch.tensor([-90., -10., 0., 10., 90.]))
        rate = cmd.heading_hold_rate(err)
        self.assertAlmostEqual(rate[1].item(), -1.5*math.radians(10), places=6)
        self.assertAlmostEqual(rate[3].item(), 1.5*math.radians(10), places=6)
        torch.testing.assert_close(rate[[0, 4]], torch.tensor([-.5, .5]))
        self.assertEqual(rate[2].item(), 0.)

    def test_faster_stair_ranges_preserve_both_approach_profiles(self):
        u = torch.tensor([[0., 0., .9, .9], [1., 1., .9, .9]])
        for stage, maximum in ((0, .8), (3, .8), (4, .8), (5, .8), (6, .8), (7, .8)):
            climb = cmd.sample_profiles(stage, torch.tensor([3, 3]), u)
            torch.testing.assert_close(climb[:, 0], torch.tensor([.2, maximum]))
            self.assertFalse(climb[:, 1:].any())
        caps = torch.tensor([1.2, 1.5])
        climb = cmd.sample_profiles(0, torch.tensor([3, 3]), u, stair_speed_max=caps)
        torch.testing.assert_close(climb[:, 0], torch.tensor([.2, 1.5]))
        # Climb speed only; platform and early approach stay .15-.35.
        for mode in (2, 4, 5):
            result = cmd.sample_profiles(0, torch.full((2,), mode), u)
            torch.testing.assert_close(result[:, 0], torch.tensor([.15, .35]))

    def test_free_and_slope_speed_expands_after_foundation_gates(self):
        u = torch.tensor([[.9, 0., 0., 0.], [.9, 1., 1., 1.]])
        for stage, extent in ((0, (1., .5, 1.)), (2, (1.5, .75, 1.5)), (4, (2., 1., 2.))):
            free = cmd.sample_profiles(stage, torch.zeros(2, dtype=torch.long), u)
            expected = torch.tensor(extent)
            torch.testing.assert_close(free, torch.stack((-expected, expected)))
            slope = cmd.sample_profiles(stage, torch.ones(2, dtype=torch.long), u)
            torch.testing.assert_close(slope, free * torch.tensor([.6, .5, .5]))

    def test_pre_entry_turn_and_lateral_are_removed_during_platform_pair_lift(self):
        u = torch.tensor([[.7, .5, .9, .9], [.9, .5, .9, .9]])
        approach = cmd.sample_profiles(6, torch.tensor([4, 4]), u)
        self.assertGreater(approach[0, 1], 0)
        self.assertGreater(approach[1, 2], 0)
        for mode in (3, 5):
            climb = cmd.sample_profiles(6, torch.full((2,), mode), u)
            self.assertTrue((climb[:, 0] > 0).all())
            self.assertFalse(climb[:, 1:].any())

    def test_phase_latches_allow_no_oscillation_near_entry(self):
        groups = {'stairs': (6,), 'platform': (16,), 'slope': (14,)}
        types = torch.tensor([6, 16, 14, 0])
        none = torch.zeros(4, dtype=torch.bool)
        mode, stairs, platforms = cmd.phase_modes(types, groups, torch.tensor([.5, .8, 1., 1.]), none, none, none)
        self.assertEqual(mode.tolist(), [3, 5, 1, 0])
        mode, _, _ = cmd.phase_modes(types, groups, torch.full((4,), 2.), stairs, platforms, none)
        self.assertEqual(mode.tolist(), [3, 5, 1, 0])
        mode, _, _ = cmd.phase_modes(types, groups, torch.full((4,), 2.), stairs, platforms, ~none)
        self.assertEqual(mode.tolist(), [6, 5, 6, 6])

    def test_slew_bounds_and_full_modes_on_flat_recovery(self):
        target = torch.tensor([[1., .5, 1.]])
        result = cmd.slew_command(torch.zeros_like(target), target, .02)
        torch.testing.assert_close(result, torch.tensor([[.016, .012, .03]]))
        u = torch.tensor([[.1, .9, .9, .9], [.3, .9, .9, .9], [.5, .9, .9, .9], [.9, .9, .9, .9]])
        flat = cmd.sample_profiles(7, torch.zeros(4, dtype=torch.long), u)
        recovery = cmd.sample_profiles(7, torch.full((4,), 6), u)
        torch.testing.assert_close(flat, recovery)
        self.assertEqual(flat[0, 0], 0)
        self.assertEqual(flat[1, :2].sum(), 0)
        self.assertTrue((flat[2, 1:] == 0).all())
        self.assertTrue((flat[3] != 0).all())

    def test_command_adapter_outputs_the_profile_to_actor_and_rewards(self):
        # Exercise the actual adapter class without importing Isaac.
        tree = ast.parse((PACKAGE / 'one_policy_mdp.py').read_text(encoding='utf8'))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'OnePolicyVelocityCommand')
        class Base:
            def __init__(self, cfg, env):
                self.num_envs = env.num_envs
                self.device = 'cpu'
                self._v6_env = env
                self.vel_command_b = torch.zeros(2, 3)
                self.is_standing_env = torch.zeros(2, dtype=torch.bool)
                self.is_heading_env = torch.zeros(2, dtype=torch.bool)
                self.v11_path_heading_w = torch.zeros(2)
                self.v11_path_origin_w = torch.zeros(2, 2)
            def reset(self, env_ids):
                self._resample_command(env_ids)
        mode = torch.tensor([4, 5])
        ns = dict(torch=torch, UniformThresholdVelocityCommand=Base,
                  sample_profiles=cmd.sample_profiles, slew_command=cmd.slew_command,
                  heading_hold_rate=cmd.heading_hold_rate,
                  wrap_angle=lambda a: torch.atan2(torch.sin(a), torch.cos(a)),
                  phase_command_mode=lambda env: mode)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), 'adapter', 'exec'), ns)
        robot = NS(data=NS(root_quat_w=torch.tensor([[1.,0.,0.,0.],[1.,0.,0.,0.]])))
        class Scene(dict): pass
        env = NS(num_envs=2, step_dt=.02, _one_policy_schedule=NS(stage=7),
                 scene=Scene(robot=robot),
                 _one_policy_route={'heading': torch.ones(2), 'origin': torch.ones(2, 2)})
        term = ns['OnePolicyVelocityCommand'](None, env)
        term.phase_mode = mode.clone()
        term._sample[:] = torch.tensor([.9, .5, .9, .9])
        term._update_command()
        self.assertGreater(term.vel_command_b[0, 2], 0)
        self.assertGreater(term.vel_command_b[1, 2], 0)
        self.assertTrue((term.v11_path_heading_w == 1).all())
        term.reset(torch.tensor([0]))
        self.assertFalse(term._filtered[0].any())
        term.reset(None)
        term.reset(slice(None))

    def test_rectangular_stair_reset_uses_each_actual_tread_depth(self):
        source = PACKAGE / 'tasks/manager_based/locomotion/velocity/mdp/events.py'
        tree = ast.parse(source.read_text(encoding='utf8'))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'v10_reset_root_state_stair_conditioned')
        fn.returns = None
        for arg in fn.args.args:
            arg.annotation = None
        def quaternion(r, p, y):
            return torch.stack((torch.cos(y/2), torch.zeros_like(y), torch.zeros_like(y), torch.sin(y/2)), 1)
        ns = dict(torch=torch, SceneEntityCfg=lambda name: NS(name=name),
                  math_utils=NS(quat_from_euler_xyz=quaternion, quat_mul=lambda a,b:b,
                                sample_uniform=lambda lo,hi,shape,device:torch.zeros(shape, device=device)),
                  _official_reset_root_state_uniform=lambda *a: None)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[])), 'reset', 'exec'), ns)
        n = 64
        class Scene(NS):
            def __getitem__(self, key): return getattr(self, key)
        root = torch.zeros(n, 13); root[:, 2] = .58; root[:, 3] = 1
        pose = torch.zeros(n, 7)
        robot = NS(data=NS(default_root_state=root),
                   write_root_pose_to_sim=lambda value,env_ids:pose.__setitem__(env_ids,value),
                   write_root_velocity_to_sim=lambda *a,**k:None)
        generator = NS(size=(8.,6.), sub_terrains={'pyramid_stairs_inv':NS(border_width=1., platform_width=3., step_width=.3)})
        env = NS(device='cpu', num_envs=n, scene=Scene(robot=robot, env_origins=torch.zeros(n,3),
                    terrain=NS(terrain_types=torch.full((n,),6),cfg=NS(terrain_generator=generator))),
                 cfg=NS(v10_perception=NS(full_stair_column_start=6,full_stair_column_end=10)))
        for depth in (.25,.30,.35,.40):
            ns[fn.name](env, torch.arange(n), {}, {}, stair_step_width=depth,
                        stair_distance_range=(.7,.7),stair_lateral_range=(0.,0.),stair_yaw_jitter_range=(0.,0.))
            steps = int(min((8-2-3)//(2*depth)+1,(6-2-3)//(2*depth)+1))
            expected = torch.tensor([3-steps*depth,2-steps*depth])
            direction = torch.stack((2*pose[:,3].square()-1,2*pose[:,3]*pose[:,6]),1)
            axis = direction.abs().argmax(1)
            distance = (pose[:,:2]*direction).sum(1) + .7
            torch.testing.assert_close(distance, expected[axis], atol=1e-5, rtol=0)


if __name__ == '__main__':
    unittest.main(verbosity=2)
