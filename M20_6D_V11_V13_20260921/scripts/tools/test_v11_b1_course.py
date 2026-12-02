"""Geometry, curriculum evidence and reset isolation without Isaac imports."""
from pathlib import Path
import ast,importlib.util,unittest,copy
from unittest.mock import patch
from types import SimpleNamespace as NS
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2]/'source/rl_training/rl_training'
spec=importlib.util.spec_from_file_location('b1_course',ROOT/'v11_b1_course.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def configs():
    tree=ast.parse((ROOT/'v11_b1_course_cfg.py').read_text())
    scope=dict(configclass=lambda c:c,SubTerrainBaseCfg=NS,course=m)
    nodes=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef))]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'course_cfg','exec'),scope)
    return scope


class Tests(unittest.TestCase):
    def test_geometry_only_first_tread_widens_and_height_independent(self):
        for width in [.6,.5,.4,.3]:
            c=NS(size=(8.,8.),curriculum_rows=11,step_height_range=(.08,.22),face_x=2.5,origin_distance=1.2,
                 first_width=width,step_width=.3,steps=6)
            mesh,origin=m.mesh(.0001,c);faces=[v.bounds[0,0] for v in mesh[1:]]
            self.assertAlmostEqual(faces[1]-faces[0],width)
            np.testing.assert_allclose(np.diff(faces)[1:],.3)
            self.assertAlmostEqual(mesh[1].bounds[1,2],.08)
            self.assertAlmostEqual(mesh[-1].bounds[1,2],.48)
            np.testing.assert_allclose(origin,[1.3,4.,0.])
            other,_=m.mesh(.9999,c);self.assertAlmostEqual(other[-1].bounds[1,2],1.32)

    def test_column_split_preserves_platform_and_other_types_and_disable(self):
        scope=configs();c=scope['B1EntryCourseCfg']()
        counts={'flat':10,'pyramid_stairs':15,'pyramid_stairs_inv':29,'boxes':10,'random_rough':10,'hf_pyramid_slope':6,'hf_pyramid_slope_inv':6}
        old={k:NS(proportion=n/100) for k,n in counts.items()}
        cfg=NS(b1_entry_course=c,single_platform=NS(start_immediately=True),scene=NS(terrain=NS(terrain_generator=NS(size=(8.,8.),num_rows=11,sub_terrains=dict(old),curriculum=True))))
        result=scope['configure'](cfg,counts)
        self.assertEqual(sum(result.values()),86);self.assertEqual(result['pyramid_stairs_inv'],23)
        names=[key for key,n in result.items() for _ in range(n)]
        baseline=[key for key,n in counts.items() for _ in range(n)]
        self.assertEqual(names[:25],baseline[:25]);self.assertEqual(names[54:],baseline[54:])
        self.assertEqual(c.column_groups,((25,26),(27,28),(29,30)))
        for key in old:self.assertIs(cfg.scene.terrain.terrain_generator.sub_terrains[key],old[key])
        c.enabled=False;self.assertIs(scope['configure'](cfg,counts),counts)

    def test_full_installer_keeps_ascent_ids_and_platform_cutoff(self):
        import inspect
        scope=configs();course=scope['B1EntryCourseCfg']()
        tree=ast.parse((ROOT/'v11_high_platform_cfg.py').read_text())
        nodes=[n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='SinglePlatformCfg' or isinstance(n,ast.FunctionDef) and n.name=='install']
        class Term(NS):pass
        class Done(Term):pass
        def dummy(env,**kw):pass
        class HP:
            def __getattr__(self,name):return dummy
            def reward_dispatch(self,f,n):return f
            def termination_dispatch(self,f,n):return f
        ns=dict(configclass=lambda c:c,HEIGHTS=tuple(i/100 for i in range(25,76,5)),inspect=inspect,
                RewTerm=Term,DoneTerm=Done,ObsTerm=Term,hp=HP(),SinglePlatformTerrainCfg=NS,__package__='test_course_pkg')
        exec(compile(ast.Module(body=nodes,type_ignores=[]),'hp_cfg','exec'),ns)
        names=['flat','pyramid_stairs','pyramid_stairs_inv','boxes','random_rough','hf_pyramid_slope','hf_pyramid_slope_inv']
        terrain=NS(size=(8.,8.),num_rows=10,num_cols=20,curriculum=True,sub_terrains={k:NS(proportion=.1) for k in names})
        cfg=NS(b1_entry_course=course,single_platform=ns['SinglePlatformCfg'](),scene=NS(terrain=NS(terrain_generator=terrain)),
            v10_perception=NS(),v11_perception=NS(),commands=NS(base_velocity=NS()),
            events=NS(randomize_reset_base=NS(func=dummy)),curriculum=NS(terrain_levels=NS(func=dummy)),
            observations=NS(policy=NS()),rewards=NS(),terminations=NS())
        with patch.dict('sys.modules',{'test_course_pkg.v11_b1_course_cfg':NS(configure=scope['configure']),
                'test_course_pkg':NS(v11_b1_course=m)}):
            ns['install'](cfg)
        self.assertEqual(cfg.v11_perception.ascending_stair_terrain_type_ids,tuple(range(25,54)))
        self.assertEqual(cfg.v11_perception.stair_terrain_type_ids,tuple(range(10,54)))
        self.assertEqual(cfg.single_platform.first_column,86)
        self.assertEqual(cfg.single_platform.double_platform_first_column,98)
        self.assertEqual(cfg.single_platform.terrain_names_by_type.count('pyramid_stairs_inv'),23)
        self.assertEqual(cfg.terminations.b1_course_end.time_out,True)
        self.assertIs(cfg.terminations.b1_course_end.func,m.end_of_deck)

    def env(self):
        c=configs()['B1EntryCourseCfg']();c.column_groups=((25,26),(27,28),(29,30))
        types=torch.tensor([25,28,35,86,10]);n=len(types)
        origins=torch.zeros(11,100,3)
        for row in range(11):
            origins[row,:,0]=row*8.;origins[row,:,1]=torch.arange(100)*8.
        terrain=NS(terrain_types=types,terrain_levels=torch.tensor([2]*n),terrain_origins=origins,
                   env_origins=origins[torch.tensor([2]*n),types].clone(),cfg=NS(terrain_generator=NS(num_rows=11,size=(8.,8.))))
        class Scene(dict):pass
        scene=Scene();scene.terrain=terrain;scene.env_origins=terrain.env_origins.clone()
        root=torch.zeros(n,13);root[:,2]=.6;root[:,3]=1.
        writes=[];robot=NS(data=NS(default_root_state=root,root_pos_w=scene.env_origins.clone()),
            write_root_pose_to_sim=lambda value,ids:writes.append(('pose',value.clone(),ids.clone())),
            write_root_velocity_to_sim=lambda value,ids:writes.append(('vel',value.clone(),ids.clone())))
        scene['robot']=robot
        env=NS(num_envs=n,device='cpu',cfg=NS(b1_entry_course=c),scene=scene,step_dt=.02,
            termination_manager=NS(terminated=torch.zeros(n,dtype=torch.bool),time_outs=torch.ones(n,dtype=torch.bool)),
            episode_length_buf=torch.full((n,),50))
        return env,writes

    def test_only_reserved_environments_reset_with_clearance_and_no_leg_order(self):
        env,writes=self.env();s=m.state(env);before=env.scene.terrain.terrain_types.clone()
        torch.manual_seed(42);m.reset(env,torch.arange(5))
        pose=writes[0][1];ids=writes[0][2];self.assertEqual(ids.tolist(),[0,1])
        delta=pose[:,:3]-env.scene.env_origins[ids]
        distance=env.cfg.b1_entry_course.origin_distance-delta[:,0]
        self.assertTrue(((distance>=.90)&(distance<=1.50)).all())
        self.assertTrue((delta[:,1].abs()<=.15).all());torch.testing.assert_close(delta[:,2],torch.full((2,),.6))
        torch.testing.assert_close(env.scene.terrain.terrain_types[2:],before[2:])
        self.assertTrue((env.scene.terrain.terrain_types[:2]<=26).all())

    def test_B1_then_B2_required_no_touch_or_initial_skip_credit(self):
        env,_=self.env();s=m.state(env);ids=torch.tensor([0,1]);on=torch.ones(2,2,dtype=torch.bool);off=~on
        vel=torch.full((2,),.8);cmd=vel.clone()
        m.update_evidence(s,ids,on,off,vel,cmd,.02,.06)
        m.update_evidence(s,ids,off,off,vel,cmd,.02,.06)
        self.assertFalse(s['B1'].any())
        # Env 1 skipped to B2 first, permanently invalidating its chain.
        skip=off.clone();skip[1]=True;m.update_evidence(s,ids,off,skip,vel,cmd,.02,.06)
        for _ in range(3):m.update_evidence(s,ids,on,off,vel,cmd,.02,.06)
        self.assertTrue(s['B1'][ids].all())
        for _ in range(3):m.update_evidence(s,ids,off,on,vel,cmd,.02,.06)
        self.assertTrue(s['B2'][ids].all());self.assertEqual(s['premature_B2'][ids].tolist(),[False,True])

    def test_stage_needs_window_and_preserves_height(self):
        env,_=self.env();s=m.state(env);ids=torch.tensor([0,1]);c=env.cfg.b1_entry_course;c.episode_window=8
        height=env.scene.terrain.terrain_levels.clone()
        for i in range(8):
            s['steps'][ids]=50;s['owned_B1'][ids]=True
            s['chain_samples'][ids]=20;s['chain_error'][ids]=0;s['chain_ratio'][ids]=20
            m.curriculum(env,ids)
            self.assertEqual(s['stage'][0].item(),0 if i<7 else 1)
        torch.testing.assert_close(env.scene.terrain.terrain_levels,height)
        self.assertEqual(env.scene.terrain.terrain_types[ids].tolist(),[27,28])
        for _ in range(8):
            s['chain_ratio'][ids]=0 # standing cannot progress
            m.curriculum(env,ids)
        self.assertEqual(s['stage'][ids].tolist(),[0,0])

    def test_width_attribution_separates_warmup_from_narrow_skill(self):
        env,_=self.env();c=env.cfg.b1_entry_course
        c.initial_stage_distribution=(.2,.3,.5)
        env.num_envs=9
        env.scene.terrain.terrain_types=torch.tensor([25,28,25,28,25,28,25,28,25])
        s=m.state(env)
        counts=torch.bincount(s['stage'][s['reserved']],minlength=3)
        self.assertEqual(counts.tolist(),[2,3,4])
        env,_=self.env();s=m.state(env);c=env.cfg.b1_entry_course
        env.scene.terrain.terrain_types[:2]=torch.tensor([25,28])
        env.scene.terrain.terrain_levels[:2]=torch.tensor([2,2])
        env.termination_manager.time_outs[:2]=True
        ids=torch.tensor([0,1]);s['stage'][ids]=0;c.episode_window=8
        for _ in range(8):
            s['steps'][ids]=50;s['owned_B1'][ids]=True
            s['owned_chain'][ids]=False;s['episode_height'][ids]=2
            m.curriculum(env,ids)
        self.assertEqual(s['stage'][ids].tolist(),[1,1])
        self.assertEqual(s['stage_completed'].tolist(),[16.,0.,0.])
        self.assertEqual(s['stage_owner_B1'].tolist(),[16.,0.,0.])
        self.assertEqual(s['stage_chain_success'].tolist(),[0.,0.,0.])

    def test_narrow_stage_requires_follower_chain_and_speed(self):
        env,_=self.env();s=m.state(env);ids=torch.tensor([0]);c=env.cfg.b1_entry_course
        c.episode_window=8;c.narrow_chain_promote_rate=.5
        env.termination_manager.time_outs[0]=True
        env._v11_stride={'second_event':torch.zeros(env.num_envs,dtype=torch.bool)}
        s['stage'][ids]=1
        for _ in range(8):
            s['steps'][ids]=50;s['owned_B1'][ids]=True;s['owned_chain'][ids]=True
            s['after_samples'][ids]=20;s['after_error'][ids]=0.;s['after_ratio'][ids]=20.
            m.curriculum(env,ids)
        self.assertEqual(s['stage'][0].item(),2)
        self.assertEqual(s['stage_chain_success'].tolist(),[0.,8.,0.])

    def test_height_rows_rotate_independently_within_each_width_stage(self):
        env,_=self.env();s=m.state(env);ids=torch.tensor([0,1]);c=env.cfg.b1_entry_course
        s['stage'][ids]=torch.tensor([1,2])
        rows=[]
        for _ in range(6):
            m.reset(env,ids)
            rows.append(env.scene.terrain.terrain_levels[ids].clone())
        for col in range(2):
            self.assertEqual(sorted(int(x[col]) for x in rows),list(range(6)))

    def test_partial_reset_failure_and_skip_cannot_promote(self):
        env,_=self.env();s=m.state(env);ids=torch.tensor([0,1]);s['steps'][ids]=49
        m.curriculum(env,ids);self.assertEqual(float(s['completed_total'].sum()),0.)
        s['steps'][ids]=50;s['B1'][ids]=True;s['B2'][ids]=True;s['chain_samples'][ids]=20;s['chain_ratio'][ids]=20
        s['premature_B2'][0]=True;env.termination_manager.terminated[1]=True
        m.curriculum(env,ids);self.assertEqual(float(s['success_total'].sum()),0.)

    def test_real_update_deduplicates_and_identifies_B1_then_B2(self):
        env,_=self.env();s=m.state(env);ids=torch.tensor([0]);robot=env.scene['robot']
        names=['fl_wheel','fr_wheel']
        robot.find_bodies=lambda n:([names.index(n)],[n])
        force=torch.zeros(5,2,3);force[:,:,2]=20.
        env.scene.sensors={'contact_forces':NS(find_bodies=robot.find_bodies,data=NS(net_forces_w=force))}
        robot.data.body_pos_w=env.scene.env_origins[:,None,:].repeat(1,2,1)
        robot.data.root_lin_vel_w=torch.tensor([[.8,0.,0.]]*5)
        env.cfg.v11_perception=NS(wheel_radius=.09,front_margin=.01)
        env.command_manager=NS(get_command=lambda _:torch.tensor([[.8,0.,0.]]*5))
        c=env.cfg.b1_entry_course;h=m.height_for_row(2,11,c.step_height_range)
        robot.data.body_pos_w[0,:,0]+=c.origin_distance+.15
        robot.data.body_pos_w[0,:,2]+=h+.09
        for i in range(3):
            env.common_step_counter=i;m.update(env,ids);m.update(env,ids)
        self.assertEqual(float(s['steps'][0]),3.);self.assertTrue(s['B1'][0]);self.assertFalse(s['B2'][0])
        robot.data.body_pos_w[0,:,0]+=.50;robot.data.body_pos_w[0,:,2]+=h
        for i in range(3,6):env.common_step_counter=i;m.update(env,ids)
        self.assertTrue(s['B2'][0]);self.assertFalse(s['premature_B2'][0]);self.assertEqual(float(s['steps'][1:].sum()),0.)

    def test_outcome_boundaries_cannot_terminate_other_terrain(self):
        env,_=self.env();m.state(env)
        env.scene['robot'].data.root_pos_w[:,0]+=7.
        self.assertEqual(m.end_of_deck(env).tolist(),[True,True,False,False,False])
        env.scene['robot'].data.root_pos_w[:,1]+=1.4
        self.assertEqual(m.out_of_lane(env).tolist(),[True,True,False,False,False])

    def test_inactive_course_has_no_side_effects(self):
        env,writes=self.env();env.cfg.b1_entry_course.enabled=False
        before=copy.deepcopy(env.scene.terrain.terrain_types)
        m.update(env,torch.arange(5));m.reset(env,torch.arange(5));m.curriculum(env,torch.arange(5))
        self.assertEqual(writes,[]);torch.testing.assert_close(env.scene.terrain.terrain_types,before)
        self.assertFalse(m.reserved(env).any());self.assertEqual(m.metrics(env),{})

if __name__=='__main__':unittest.main(verbosity=2)
