"""Physical entry and per-wheel stride regression, including optional MuJoCo replay."""
import importlib.util
import json
from pathlib import Path
import unittest

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('stride', ROOT/'source/rl_training/rl_training/v11_stair_stride.py')
stride = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stride)


class StrideTests(unittest.TestCase):
    def setUp(self):
        self.s = stride.initialize(1, 'cpu')
        self.z = [0., 0.]
        self.frame()

    def frame(self, airborne=()):
        bottom = torch.tensor([self.z])
        force = torch.zeros(1, 2, 3)
        force[:, :, 2] = 20
        for side in airborne:
            force[0, side, 2] = 0
        yes = torch.ones(1, dtype=torch.bool)
        stride.update(self.s, bottom, force, bottom*0+.20, bottom[:, 0]*0,
                      bottom[:, 0]*0+.18, yes, yes, 3, (bottom-.18).abs()<.04)

    def swing(self, side, tread, graze=False):
        self.z[side] += .06
        self.frame([side])
        repeat = self.s['repeat'].item()
        if graze:
            self.z[side] = .18
            self.frame()
        self.z[side] = .18*tread
        for _ in range(3):
            self.frame()
        return repeat, self.s['over_two_count'].item()

    def test_both_leads_and_both_styles(self):
        for lead in [0,1]:
            for follower_tread in [1,2]:
                self.setUp()
                self.swing(lead,1)
                self.assertTrue(self.s['first_event'].item())
                self.swing(1-lead,follower_tread)
                self.assertEqual(self.s['second_tread'].item(),follower_tread)
                self.assertEqual(self.swing(lead,3),(False,0))
                self.assertFalse(self.s['repeat'].item())
                self.frame()
                self.assertFalse(self.s['second_event'].item())

    def test_repeat_and_per_leg_limit(self):
        self.swing(0,1)
        self.assertEqual(self.swing(0,2),(True,0))
        self.assertEqual(self.swing(1,3,True),(False,1))
        self.assertEqual(self.s['second_tread'].item(),0)
        self.frame()
        self.assertEqual(self.s['over_two_count'].item(),0)

    def test_same_side_retry_preserves_opposite_follower_credit(self):
        self.swing(0, 1)
        self.assertEqual(self.swing(0, 2), (True, 0))
        self.assertTrue(self.s['follower_pending'].item())
        self.swing(1, 1)
        self.assertEqual(self.s['second_tread'].item(), 1)
        self.assertTrue(self.s['follower_B1_seen'].item())

        self.setUp()
        self.swing(0, 1)
        self.swing(0, 2)
        self.swing(1, 2)
        self.assertEqual(self.s['second_tread'].item(), 2)
        self.assertTrue(self.s['follower_B2_seen'].item())

    def test_failed_owner_cannot_be_replaced(self):
        self.assertEqual(self.swing(1,3,True),(False,1))
        self.assertTrue(self.s['owner_high'].item())
        self.swing(0,1)
        self.assertFalse(self.s['entry_ok'].item())

    def test_simultaneous_takeoff_has_no_lead(self):
        self.z=[.06,.06]
        self.frame([0,1])
        self.z=[.18,.18]
        for _ in range(3): self.frame()
        self.assertFalse(self.s['entry_ok'].item())

    def test_other_leg_cannot_repair_premature_takeoff(self):
        self.z[0]=.06
        self.frame([0])
        self.z[1]=.06
        self.frame([0,1])
        self.assertTrue(self.s['order_cost'].item())
        self.z=[.18,.18]
        for _ in range(3):self.frame()
        self.assertEqual(self.s['second_tread'].item(),0)

    def test_saved_first_landings(self):
        folder=ROOT/'artifacts/sim2sim_swing_50800'
        if not folder.is_dir():
            self.skipTest('Local MuJoCo trajectory bundle unavailable')
        report=json.loads((folder/'report.json').read_text())
        runs=[x for x in report['results'] if x['station']['terrain']=='stairs-up']
        self.assertEqual(len(runs),6)
        for run in runs:
            s=stride.initialize(1,'cpu')
            data=np.load(folder/(run['case']+'.npz'))
            face=run['station']['start']
            h=run['station']['height']
            yes=torch.tensor([True])
            for wheels,load,surface in zip(data['wheels'],data['force'],data['surface']):
                z=torch.tensor(wheels[None,:2,2]-.09)
                gap=torch.tensor(face-wheels[None,:2,0])
                f=torch.zeros(1,2,3)
                f[0,:,2]=torch.tensor(load[:2])
                stride.update(s,z,f,gap,torch.tensor([0.]),torch.tensor([h]),yes,yes,3,
                              torch.tensor(surface[None,:2]==1))
            self.assertGreater(s['number'].item(),0,run['case'])
            self.assertFalse(s['entry_ok'].item(),run['case'])


if __name__=='__main__':
    unittest.main()

