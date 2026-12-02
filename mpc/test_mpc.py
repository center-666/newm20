"""Check the force convention and physical constraints independently of rollout."""
import unittest
import xml.etree.ElementTree as ET
import numpy as np
from centroidal_mpc import StandingMPC
from model import URDF, build_model


class MPCTest(unittest.TestCase):
    def setUp(self):
        self.mass = 34.5
        self.feet = np.array([[.31,.23,-.45],[.31,-.23,-.45],
                              [-.31,.23,-.45],[-.31,-.23,-.45]])
        self.state = np.zeros(12)
        self.state[5] = .45
        self.inertia = np.diag([1.,2.,2.])

    def test_static_gravity_and_friction(self):
        solver=StandingMPC(self.mass)
        f=solver.solve(self.state,self.state,self.feet,self.inertia)
        np.testing.assert_allclose(f.sum(axis=0),[0,0,self.mass*9.81],atol=.05)
        self.assertTrue(np.all(f[:,2]>=-1e-3))
        self.assertTrue(np.all(np.abs(f[:,:2])<=solver.mu*f[:,2,None]+1e-3))

    def test_tilt_causes_restoring_moment(self):
        target=self.state.copy()
        self.state[0]=.08
        solver=StandingMPC(self.mass)
        f=solver.solve(self.state,target,self.feet,self.inertia)
        moment=np.cross(self.feet,f).sum(axis=0)
        self.assertLess(moment[0],0.)
        self.assertTrue(np.all(np.abs(f[:,:2])<=solver.mu*f[:,2,None]+1e-2))

    def test_urdf_dynamics_and_actuators_preserved(self):
        source=ET.parse(URDF).getroot()
        expected=sum(float(x.get('value')) for x in source.findall('link/inertial/mass'))
        model=build_model()
        self.assertAlmostEqual(float(model.body_mass.sum()),expected,places=9)
        self.assertEqual(model.nu,16)
        self.assertEqual(model.nv,22)
        self.assertEqual(model.neq,0)  # no welds or hidden support constraints
        for joint in source.findall('joint'):
            if joint.get('type')=='fixed':
                continue
            name=joint.get('name')
            effort=float(joint.find('limit').get('effort'))
            np.testing.assert_allclose(model.actuator_ctrlrange[model.actuator(name).id],[-effort,effort])


if __name__=='__main__':
    unittest.main()
