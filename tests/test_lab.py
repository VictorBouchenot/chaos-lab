import unittest
import numpy as np
from scipy.integrate import solve_ivp
from chaoslab.data import TRAIN, TEST, angles
from chaoslab.demo import first_crossing, ideal_model
from chaoslab.model import Model, circular_error, endpoints, integrate
from chaoslab.study import initial_states


class PhysicalTests(unittest.TestCase):
    def test_rest_stays_at_rest(self):
        np.testing.assert_array_equal(integrate(ideal_model(),np.zeros(4),[100],.01),np.zeros((1,4)))

    def test_positive_mass_matrix_required(self):
        for p in [(1,1,1,1),(0,0,1,1),(2,1,1,1,-1),(2,1,np.nan,1)]:
            with self.assertRaises(ValueError): Model(*p)

    def test_single_uncoupled_link_matches_gravity(self):
        m=Model(2.,0., 8.,5.)
        np.testing.assert_allclose(m.rhs(np.array([np.pi/2,np.pi/2,0,0])),[0,0,-4,-5])

    def test_rigid_lengths(self):
        p,t=endpoints(np.array([[.13,7.],[-1.,1.]]),.25,.1925)
        np.testing.assert_allclose(np.linalg.norm(p,axis=1),.25)
        np.testing.assert_allclose(np.linalg.norm(t-p,axis=1),.1925)

    def test_no_damping_preserves_energy(self):
        m=ideal_model(); x=[1.4,-.3,.02,.05]
        s=integrate(m,x,np.arange(0,501,5),.002)
        np.testing.assert_allclose(m.energy(s),m.energy(x),rtol=1e-6)

    def test_damping_dissipates_predicted_power(self):
        m=Model(4,1,12,8,.4,.6); x=np.array([1.,-.7,2.1,-.6]); h=1e-6
        f=m.rhs(x); d=(m.energy(x+h*f)-m.energy(x-h*f))/(2*h)
        self.assertAlmostEqual(d,-m.c1*x[2]**2-m.c2*(x[2]-x[3])**2,places=6)

    def test_integration_agrees_with_dop853(self):
        x=[1.2,.35,-.4,.1]; m=ideal_model()
        ref=solve_ivp(lambda t,y:m.rhs(y),(0,1),x,method='DOP853',rtol=1e-11,atol=1e-13).y[:,-1]
        np.testing.assert_allclose(integrate(m,x,[500],.002)[0],ref,atol=3e-6)

    def test_batch_matches_single_simulations(self):
        x=np.array([[1.2,.35,-.4,.1],[.8,1.2,0,0]]); m=ideal_model()
        batch=integrate(m,x,[0,50,100],.004)
        np.testing.assert_allclose(batch[:,1],integrate(m,x[1],[0,50,100],.004))

    def test_bad_time_grid_rejected(self):
        for steps,dt in [([1,1],.01),([2,1],.01),([-1],.01),([1],0),([],1)]:
            with self.assertRaises(ValueError): integrate(ideal_model(),[0]*4,steps,dt)


class StudyTests(unittest.TestCase):
    def test_angles_sign_and_order(self):
        np.testing.assert_allclose(angles(np.array([[0,0,3,0,3,4]])),[[np.pi/2,0]])

    def test_collapsed_marker_rejected(self):
        with self.assertRaises(ValueError): angles(np.array([[0,0,0,0,3,4]]))

    def test_angle_error_wraps(self):
        self.assertAlmostEqual(np.rad2deg(circular_error(np.deg2rad(179),np.deg2rad(-179))),-2.)

    def test_initialisation_is_causal_and_recovers_wrapped_linear(self):
        t=np.arange(100)/400; q=(np.column_stack((3.+4*t,-3.-2*t))+np.pi)%(2*np.pi)-np.pi
        prior=initial_states(q,np.array([40])); q[41:]=np.pi
        np.testing.assert_allclose(initial_states(q,np.array([40])),prior)
        np.testing.assert_allclose(prior[:,2:],[[4,-2]],atol=1e-10)

    def test_held_out_runs_disjoint_and_complete(self):
        self.assertFalse(set(TRAIN)&set(TEST)); self.assertEqual(set(TRAIN)|set(TEST),set(range(21)))

    def test_threshold_reports_first_crossing_or_none(self):
        self.assertEqual(first_crossing([0,.11,.15],[0,1,2]),1.)
        self.assertIsNone(first_crossing([0,.02],[0,1]))

if __name__=='__main__': unittest.main()
