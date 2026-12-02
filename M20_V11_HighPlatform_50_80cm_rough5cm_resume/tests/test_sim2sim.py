"""Executable MuJoCo/83D interface checks, no Isaac installation required."""
from pathlib import Path
import sys
import json
import unittest
import numpy as np
import torch
import mujoco
from types import SimpleNamespace

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT/'scripts/tools'))
from sim2sim_bridge import JOINT_NAMES, contract, load_actor, ObservationBridge
from sim2sim_m20 import build_scene, Simulation, DEFAULT_MODEL, DEFAULT_BUNDLE
from sim2sim_arena import build_arena, PLATFORM_HEIGHT_CM
from deployment_interface import motor_targets
from mujoco_desktop_view import keyboard_code, global_hotkey_code, format_v11_6d
from m20_workbench import (cycle_station_index, adjust_command_component, COMMAND_LIMITS,
                           STAIR_HEIGHT_CM, STAIR_TREAD_CM, SLOPE_DEGREES)


class Sim2SimTests(unittest.TestCase):
    def test_old_and_new_v11_reject_real_mujoco_slopes_at_all_angles(self):
        bundles=[PROJECT/'sim2sim_artifacts/model_v11_10000_candidate',
                 PROJECT/'sim2sim_artifacts/model_v11_platform_100']
        for bundle in bundles:
            c=contract(bundle/'env.yaml',bundle/'agent.yaml')
            for angle in (10,15,20,25,30):
                model,_,stations=build_arena(c,slope_degrees=angle)
                for station in stations[3:5]:
                    sim=Simulation(model,c,station)
                    for offset in (-.3,1.5,3.3):
                        sim.reset();sim.data.qpos[0]=station['start']+offset
                        sim.data.qpos[2]=3.
                        mujoco.mj_forward(model,sim.data)
                        for _ in range(8):obs=sim.observation([.3,0.,0.])
                        np.testing.assert_array_equal(obs[57:63],0,err_msg=f'{bundle.name}/{angle}/{station["terrain"]}/{offset}')

    def test_new_platform_6d_has_single_slot_for_eleven_heights(self):
        bundle=PROJECT/'sim2sim_artifacts/model_v11_platform_100'
        c=contract(bundle/'env.yaml',bundle/'agent.yaml')
        self.assertTrue(c['v11_platform_actor'])
        actor,iteration=load_actor(bundle/'checkpoint.pt',c)
        model,_,stations=build_arena(c)
        self.assertEqual([s['platform_height'] for s in stations[7:]],[x/100 for x in PLATFORM_HEIGHT_CM])
        for station in stations[7:]:
            sim=Simulation(model,c,station)
            sim.data.qpos[0]=station['start']-.8;mujoco.mj_forward(model,sim.data)
            for _ in range(8):obs=sim.observation([0.,0.,0.])
            self.assertEqual(obs[57],1)
            self.assertAlmostEqual(obs[58],station['platform_height'],places=4)
            np.testing.assert_array_equal(obs[60:63],0)
            with torch.inference_mode():self.assertTrue(torch.isfinite(actor(torch.from_numpy(obs)[None])).all())

    def test_new_single_frame_65d_bridge_has_no_stacked_terrain(self):
        import copy
        c = copy.deepcopy(self.c)
        c['observation_dim'] = 65
        c['obs'].pop('terrain_history', None)
        model, _, stations = build_arena(c)
        sim = Simulation(model, c, stations[0], delay=0)
        obs = sim.observation([.2, 0., 0.])
        self.assertEqual(obs.shape, (65,))
        self.assertTrue(np.isfinite(obs).all())
        np.testing.assert_array_equal(obs[63:], [0.,0.])

    def test_one_policy_63d_uses_randomized_6d_and_yaw_rate_command(self):
        import copy
        c = copy.deepcopy(self.c)
        c['observation_dim'] = 63
        c['one_policy_actor'] = True
        c['obs'] = {k:v for k,v in c['obs'].items() if k in ('base_ang_vel','projected_gravity',
            'velocity_commands','joint_pos','joint_vel','actions','height_scan')}
        c['env']['one_policy_elevation'] = {'latency_steps':'2','randomization':'false',
                                              'feature_noise_enabled':'false'}
        c['env']['v10_pgtt_scanner'] = c['env'].get('v10_pgtt_scanner', c['env']['scene']['v10_pgtt_scanner'])
        model, _, stations = build_arena(c)
        station = next(item for item in stations if item['terrain'] == 'stairs-up')
        sim = Simulation(model, c, station, delay=0)
        sim.data.qpos[0] = station['start'] - .4
        sim.data.qpos[3:7] = [np.cos(.1), 0., 0., np.sin(.1)]
        mujoco.mj_forward(sim.model, sim.data)
        obs = sim.observation([.3,0.,0.])
        self.assertEqual(obs.shape, (63,))
        self.assertTrue(np.isfinite(obs).all())
        self.assertNotEqual(float(sim.obs.command[0,2]), 0.)
        np.testing.assert_allclose(obs[57:], sim.obs.elevation.features.numpy()[0], atol=1e-6)

    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.c=contract(DEFAULT_BUNDLE/'env.yaml',DEFAULT_BUNDLE/'agent.yaml')

    def make(self,terrain='flat'):
        m,_,course=build_scene(DEFAULT_MODEL,self.c,terrain)
        return Simulation(m,self.c,course,delay=0)

    def test_named_mapping_and_pd_direction(self):
        sim=self.make()
        self.assertEqual(sim.qids.tolist(),[7,8,9,11,12,13,15,16,17,19,20,21,10,14,18,22])
        a=np.zeros(16);a[0]=.1;a[12]=.2
        sim.step(a)
        self.assertGreater(sim.data.ctrl[sim.aids[0]],0)
        self.assertGreater(sim.data.ctrl[sim.aids[12]],0)
        self.assertEqual(len(set(sim.aids.tolist())),16)

    def test_observation_layout_gravity_and_wheel_angle_invariance(self):
        sim=self.make();obs=sim.observation([0.,0.,0.])
        self.assertEqual(obs.shape,(83,));np.testing.assert_allclose(obs[3:6],[0,0,-1])
        np.testing.assert_allclose(obs[9:25],0,atol=1e-7)
        sim.data.qpos[sim.qids[12:]]+=100.;mujoco.mj_forward(sim.model,sim.data)
        obs2=sim.observation([0.,0.,0.]);np.testing.assert_allclose(obs[9:25],obs2[9:25])

    def test_rays_and_original_detector_distinguish_ascent_descent(self):
        for terrain,sign in [('stairs-up',1),('stairs-down',-1)]:
            sim=self.make(terrain);points,yaw=sim.scan()
            self.assertEqual(points.shape,(21,15,3))
            self.assertTrue(np.isfinite(points).all())
            pool=sim.obs.elevation.extractor(torch.tensor(points)[None],corridor_half_width=.2,h_min=.048,
                                          d_end=-.3,min_separation=.15,signed_edges=True)
            self.assertTrue(pool['valid'][0,0])
            self.assertAlmostEqual(pool['riser_height'][0,0].item(),sign*.08,places=5)

    def test_original_history_delay_and_reset(self):
        sim=self.make('stairs-up')
        for i in range(30):
            sim.control_step=i;obs=sim.observation([.3,0,0])
        self.assertGreater(obs[57],.5)
        np.testing.assert_allclose(obs[63:69],obs[57:63])
        sim.reset();obs=sim.observation([0.,0.,0.])
        np.testing.assert_array_equal(obs[57:81],0)

    def test_loaded_actor_and_physics_are_finite(self):
        actor,iteration=load_actor(DEFAULT_BUNDLE/'checkpoint.pt',self.c)
        self.assertEqual(iteration,200)
        sim=self.make()
        for _ in range(25):
            obs=sim.observation([.2,0,0])
            with torch.inference_mode():a=actor(torch.tensor(obs)[None]).numpy()[0]
            self.assertEqual(a.shape,(16,));sim.step(a)
        self.assertTrue(np.isfinite(sim.data.qpos).all())
        self.assertFalse(any(w.number for w in sim.data.warning))

    def test_actor_matches_server_rsl_rl_reference(self):
        actor,_=load_actor(DEFAULT_BUNDLE/'checkpoint.pt',self.c)
        reference=json.loads((DEFAULT_BUNDLE/'isaac_actor_reference.json').read_text())
        inputs=torch.linspace(-2.,2.,83*16).reshape(16,83)
        with torch.inference_mode():actual=actor(inputs)
        torch.testing.assert_close(actual,torch.tensor(reference['actions']),rtol=1e-5,atol=2e-6)

    def test_arena_has_all_stations_and_bounded_roughness(self):
        model,_,stations=build_arena(self.c)
        self.assertEqual(len(stations),18)
        self.assertEqual(len({(s['spawn_x'],s['spawn_y']) for s in stations}),18)
        for station in stations:
            sim=Simulation(model,self.c,station)
            for _ in range(30):sim.step(np.zeros(16))
            self.assertTrue(np.isfinite(sim.observation([0.,0.,0.])).all())
            self.assertAlmostEqual(sim.data.xpos[sim.base,2]-station['spawn_height'],.56,delta=.04)
            self.assertFalse(any(w.number for w in sim.data.warning))
        for i in range(model.ngeom):
            name=model.geom(i).name or ''
            if name.startswith('block_'):
                top=model.geom_pos[i,2]+model.geom_size[i,2]
                self.assertLessEqual(abs(top),.025+1e-6)
            if name.startswith('stone_'):
                self.assertLessEqual(model.geom_size[i,2],.05+1e-6)
        platform_stations=[s for s in stations if s['terrain'].startswith('platform')]
        self.assertEqual([s['platform_height'] for s in platform_stations],
                         [x/100 for x in PLATFORM_HEIGHT_CM])
        for station in platform_stations:
            top_geoms=[i for i in range(model.ngeom)
                       if (model.geom(i).name or '').startswith(f'high_{station["id"]-1}')]
            self.assertTrue(top_geoms)
            self.assertTrue(all(abs(model.geom_pos[i,2]+model.geom_size[i,2]-station['platform_height'])<1e-8
                                for i in top_geoms))
        data=mujoco.MjData(model);mujoco.mj_forward(model,data)
        groups=np.array([1,0,0,0,0,0],dtype=np.uint8);gid=np.zeros(1,dtype=np.int32)
        for index in (3,4):
            station=stations[index];origin=np.array([station['start']+1.5,station['spawn_y'],10.])
            dist=mujoco.mj_ray(model,data,origin,np.array([0.,0.,-1.]),groups,True,-1,gid)
            self.assertAlmostEqual(10-dist,np.tan(np.deg2rad(10))*1.5,places=5)

    def test_ui_offers_full_stair_combinations_slope_range_and_speed_limits(self):
        self.assertEqual(len(STAIR_HEIGHT_CM)*len(STAIR_TREAD_CM),32)
        self.assertEqual(STAIR_HEIGHT_CM,(8,10,12,14,16,18,20,22))
        self.assertEqual(STAIR_TREAD_CM,(25,30,35,40))
        self.assertEqual(SLOPE_DEGREES,(10,15,20,25,30))
        np.testing.assert_allclose(COMMAND_LIMITS,[1.5,.5,1.0])
        self.assertEqual(adjust_command_component(1.49,0,.05),1.5)
        self.assertEqual(adjust_command_component(-.49,1,-.05),-.5)
        with self.assertRaises(ValueError):build_arena(self.c,slope_degrees=31)
        _,_,stations=build_arena(self.c,height=.22,depth=.40,slope_degrees=30)
        self.assertEqual((stations[5]['height'],stations[5]['depth']),(0.22,.40))
        self.assertEqual(stations[3]['title'],'上坡 30°')

    def test_shared_motor_targets_have_expected_order_and_limits(self):
        action=np.ones(16);q,dq=motor_targets(action,self.c)
        np.testing.assert_allclose(q[:12]-self.c['default_q'][:12],[.125,.25,.25]*4)
        np.testing.assert_array_equal(dq[:12],0);np.testing.assert_allclose(dq[12:],5.)
        with self.assertRaises(ValueError):motor_targets(np.full(16,np.nan),self.c)

    def test_all_station_keyboard_navigation_wraps(self):
        self.assertEqual(keyboard_code(SimpleNamespace(keysym='bracketleft',keycode=219,char='[')),91)
        self.assertEqual(keyboard_code(SimpleNamespace(keysym='bracketright',keycode=221,char=']')),93)
        for key,code in [('w',87),('s',83),('a',65),('d',68),('q',81),('e',69),('p',80),('x',88)]:
            self.assertEqual(global_hotkey_code(SimpleNamespace(widget=None,keysym=key,keycode=code,char=key)),code)
        self.assertIsNone(global_hotkey_code(SimpleNamespace(widget=SimpleNamespace(winfo_class=lambda:'TEntry'),
                                                              keysym='w',keycode=87,char='w')))
        self.assertEqual(cycle_station_index(0,-1,14),13)
        self.assertEqual(cycle_station_index(13,1,14),0)

    def test_v11_six_d_overlay_displays_both_signed_edge_triplets(self):
        text=format_v11_6d([1,.08,.31,1,-.08,.61])
        self.assertIn('B=1  H=+0.080 m  D=+0.310 m',text)
        self.assertIn('B=1  H=-0.080 m  D=+0.610 m',text)
        with self.assertRaises(ValueError):format_v11_6d([1,2,3])

    def test_native_v11_63d_checkpoint_bundle_runs_through_bridge(self):
        bundle=PROJECT/'sim2sim_artifacts/model_v11_1000_candidate'
        if not bundle.exists():self.skipTest('No server V11 checkpoint bundle is staged locally')
        c=contract(bundle/'env.yaml',bundle/'agent.yaml')
        self.assertEqual(c['observation_dim'],63)
        actor,iteration=load_actor(bundle/'checkpoint.pt',c)
        self.assertEqual(iteration,1000)
        model,_,stations=build_arena(c)
        sim=Simulation(model,c,stations[5],delay=1)
        # Interior map evidence on both sides is required by slope rejection.
        sim.data.qpos[0]=stations[5]['start']-.8
        mujoco.mj_forward(model,sim.data)
        features=[]
        for step in range(12):
            sample=sim.read_sample()
            obs=sim.obs.build(sample.omega_body,sample.gravity_body,sample.joint_pos,sample.joint_vel,
                              sample.elevation_points_yaw,sample.yaw,step,[.4,0.,0.],True)
            with torch.inference_mode():action=actor(torch.from_numpy(obs)[None]).numpy()[0]
            self.assertEqual(obs.shape,(63,));self.assertTrue(np.isfinite(obs).all())
            self.assertEqual(action.shape,(16,));self.assertTrue(np.isfinite(action).all())
            features.append(obs[57:])
            sim.step(action)
        self.assertTrue(any(feature[0]>.5 for feature in features))

    def test_requested_v11_checkpoints_load_as_native_63d_actors(self):
        for iteration in (1000,10000,20000):
            bundle=PROJECT/f'sim2sim_artifacts/model_v11_{iteration}_candidate'
            self.assertTrue(bundle.is_dir(),f'missing downloaded checkpoint {iteration}')
            c=contract(bundle/'env.yaml',bundle/'agent.yaml')
            actor,loaded=load_actor(bundle/'checkpoint.pt',c)
            self.assertEqual(loaded,iteration)
            self.assertEqual(c['observation_dim'],63)
            with torch.inference_mode():
                result=actor(torch.zeros(1,63))
            self.assertEqual(tuple(result.shape),(1,16))
            self.assertTrue(torch.isfinite(result).all())

    def test_latest_platform_checkpoint_receives_single_high_ledge_in_actor_6d(self):
        bundle=PROJECT/'sim2sim_artifacts/model_v11_platform_15200'
        c=contract(bundle/'env.yaml',bundle/'agent.yaml')
        self.assertTrue(c['v11_platform_actor'])
        model,_,stations=build_arena(c)
        for station in [s for s in stations if s.get('platform_height') in (.25,.40,.75)]:
            sim=Simulation(model,c,station,delay=1);obs=None
            for step in range(12):obs=sim.observation([.3,0.,0.])
            self.assertEqual(obs[57],1.)
            self.assertAlmostEqual(obs[58],station['platform_height'],places=3)
            self.assertGreaterEqual(obs[59],0.)
            self.assertLessEqual(obs[59],1.5)
            np.testing.assert_array_equal(obs[60:63],0.)


if __name__=='__main__':unittest.main(verbosity=2)
