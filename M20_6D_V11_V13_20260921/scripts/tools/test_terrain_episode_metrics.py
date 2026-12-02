"""Verify pre-reset grouping, denominators, returns and no-sample omission."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest
import torch
path=Path(__file__).resolve().parents[2]/'source/rl_training/rl_training/v11_stair_episode_metrics.py'
spec=importlib.util.spec_from_file_location('metrics',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class Tests(unittest.TestCase):
    def test_route_terminal_pass_is_distinct_from_previous_crossing_and_quality(self):
        terrain=NS(terrain_types=torch.zeros(2,dtype=torch.long),terrain_levels=torch.zeros(2,dtype=torch.long),
                   cfg=NS(terrain_generator=NS(num_rows=11)))
        env=NS(num_envs=2,device='cpu',cfg=NS(single_platform=NS(terrain_names_by_type=('single_high_platform',))),
            scene=NS(terrain=terrain),episode_length_buf=torch.tensor([10,10]),step_dt=.02,
            reward_manager=NS(_episode_sums={}),termination_manager=NS(active_terms=[]),
            _single_platform={'route_reward_paid':torch.tensor([True,True]),
                              'success':torch.tensor([False,True]),'quality_success':torch.tensor([True,False])})
        metric=m.TerrainEpisodeMetrics(env);metric.live['steps'][:]=10
        metric.live['episodes_with_platform_success'][:]=5  # both crossed earlier
        metric.finish(env,torch.tensor([1,0]))
        records=list(metric.buckets['TerrainEpisodes/single_high_platform/all_levels'])
        self.assertEqual([r['episodes_with_platform_success'] for r in records],[1.,0.])
        self.assertEqual([r['platform_quality_success_seen'] for r in records],[0.,1.])
    def test_logger_writes_integer_count_once_without_rollout_averaging(self):
        calls=[]
        native=NS(writer=NS(add_scalar=lambda *args:calls.append(args)),log=lambda *a,**k:None)
        env=NS(_v11_stair_episode_metrics=NS(scalars=lambda:{'TerrainEpisodes/test/window_episodes':7.}))
        logger=m.EpisodeMetricsLogger(native,env)
        logger.log(it=2500)
        self.assertEqual(calls,[('TerrainEpisodes/test/window_episodes',7.,2500)])
    def test_completed_records_are_grouped_before_reset(self):
        names=('flat','pyramid_stairs_inv','pyramid_stairs','single_high_platform')
        terrain=NS(terrain_types=torch.tensor([1,0,2,3]),terrain_levels=torch.tensor([4,1,2,0]),cfg=NS(terrain_generator=NS(num_rows=10)))
        env=NS(num_envs=4,device='cpu',cfg=NS(single_platform=NS(terrain_names_by_type=names)),scene=NS(terrain=terrain),
            episode_length_buf=torch.tensor([100,200,300,400]),step_dt=.02,
            reward_manager=NS(_episode_sums={'track_lin_vel_xy_exp':torch.tensor([1.,2.,3.,4.])}),
            termination_manager=NS(active_terms=['illegal_contact'],get_term=lambda name:torch.tensor([False,True,False,False])))
        metric=m.TerrainEpisodeMetrics(env)
        self.assertEqual(metric.scalars(),{'TerrainEpisodes/excluded_partial_episodes_total':0.})
        metric.live['steps'][:]=torch.tensor([100,200,300,400])
        metric.live['episodes_with_top_confirmed'][0]=1
        metric.live['descent_completion_events'][2]=2
        metric.live['episodes_with_platform_success'][3]=1
        metric.live['platform_stage_paid'][1,2]=.75
        metric.live['restore_requested'][0]=20
        metric.live['restore_level_support'][0]=10
        metric.live['restore_low_clearance'][0]=3
        metric.live['hl_knee_valid'][0]=5
        metric.live['hl_knee_angle_sum'][0]=600
        metric.live['hl_knee_outside'][0]=1
        metric.finish(env,torch.tensor([2,0,3,1]))
        out=metric.scalars()
        self.assertEqual(out['TerrainEpisodes/pyramid_stairs_inv/level_04/v11_top_confirmed_rate'],1)
        self.assertEqual(out['TerrainEpisodes/pyramid_stairs/level_02/at_least_one_completed_descent_step_rate'],1)
        self.assertEqual(out['TerrainEpisodes/pyramid_stairs/all_levels/mean_completed_steps'],2)
        self.assertEqual(out['TerrainEpisodes/flat/all_levels/reward_return/track_lin_vel_xy_exp'],2)
        flat_row=next(r for r in metric.buckets['TerrainEpisodes/flat/all_levels'])
        self.assertEqual(flat_row['platform_stage_2'],.75)
        self.assertEqual(out['TerrainEpisodes/flat/all_levels/termination_illegal_contact_rate'],1)
        self.assertFalse(any('/level_09/' in k for k in out))
        prefix='TerrainEpisodes/pyramid_stairs_inv/all_levels/diagnosis/'
        self.assertEqual(out[prefix+'restore_low_clearance_fraction'],.3)
        self.assertEqual(out[prefix+'hl_knee_angle_deg'],120)
        self.assertEqual(out[prefix+'hl_knee_outside_fraction'],.2)
        self.assertNotIn(prefix+'pitch_excess_fraction',out)
        self.assertEqual(metric.live['steps'].sum(),0)
        for name in names:self.assertEqual(out[f'TerrainEpisodes/{name}/all_levels/window_episodes'],1)

if __name__=='__main__':unittest.main(verbosity=2)
