"""Analytic two-level and independent screening identities, in Hartree."""
import unittest
import numpy as np
from gw import solve, modes, poles, correlation


def two_levels():
    # Unique pair ordering 00, 01, 11. Positive definite Coulomb metric.
    k = np.array([[.75, .125, .0625], [.125, .3125, -.25], [.0625, -.25, .625]])
    assert np.linalg.eigvalsh(k).min() > 0
    pairs = np.add.outer(np.arange(2), np.arange(2))
    return np.array([-.5, .5]), k[pairs[:, :, None, None], pairs[None, None, :, :]]


class TestGW(unittest.TestCase):
    def test_two_levels(self):
        eps, eri = two_levels()
        vxc = np.array([-.54, -.32])
        result = solve(eps, eri, 1, vxc)
        # D=1, K=5/16. epsilon_RPA(w) = 1-4K/(w^2-1).
        # The screened pole is 3/2 and residue multiplier is 4/3.
        self.assertAlmostEqual(result['rpa_omega_Ha'][0], 1.5, places=14)
        _, omega, xy = modes(eps, eri, 1)
        for p, row in enumerate(result['orbitals']):
            sx = [-.75, -.3125][p]
            occupied = [.125, .3125][p]
            empty = [.3125, -.25][p]
            a, b = [(1.5, -2.5), (2.5, -1.5)][p]
            sc = 4/3 * (occupied**2/a + empty**2/b)
            deriv = -4/3 * ((occupied/a)**2 + (empty/b)**2)
            z = 1/(1-deriv)
            expected = [sx, sc, deriv, z, eps[p]+z*(sx+sc-vxc[p])]
            actual = [row[key] for key in ('sigma_x_Ha','sigma_c_Ha','dsigma_c_dw','Z','linear_energy_Ha')]
            np.testing.assert_allclose(actual, expected, atol=2e-15, rtol=0)
            args = poles(p, eps, eri, 1, omega, xy)
            h = 1e-5
            fd = (correlation(eps[p]+h, *args)[0]-correlation(eps[p]-h, *args)[0])/(2*h)
            self.assertLess(abs(fd - deriv), 1e-11)
            off = .125
            target = 4/3*(occupied**2/(off+2.) + empty**2/(off-2.))
            self.assertAlmostEqual(correlation(off, *args)[0], target, places=14)

    def test_no_screening_no_vxc(self):
        eps, eri = two_levels()
        result = solve(eps, 0*eri, 1)
        self.assertFalse(result['linearized'])
        for row in result['orbitals']:
            self.assertEqual(row['Z'],1)
            self.assertEqual(row['sigma_xc_Ha'],0)
            self.assertNotIn('linear_energy_Ha',row)

    def test_dyson_imaginary_axis(self):
        # Direct inversion of 1 - chi0 K is independent of RPA diagonalization.
        rng = np.random.default_rng(92)
        eps = np.array([-1.1,-.7,.2,.3,.45])
        factors = rng.normal(size=(5,5,5))*.09
        factors += factors.swapaxes(1,2)
        eri = np.einsum('xpq,xrs->pqrs', factors, factors)
        gap, omega, xy = modes(eps, eri, 2)
        k = eri[:2,2:,:2,2:].reshape(6,6)
        for u in (0.,.17,1.2,10.):
            chi0 = np.diag(-4*gap/(u*u+gap**2))
            direct = np.linalg.solve(np.eye(6)-chi0@k, chi0)
            spec = (xy*(-4*omega/(u*u+omega**2))) @ xy.T
            np.testing.assert_allclose(spec,direct,rtol=0,atol=2e-14)

    def test_invalid(self):
        eps, eri = two_levels()
        with self.assertRaises(ValueError):
            solve(eps[::-1],eri,1)
        with self.assertRaises(ValueError):
            correlation(2., np.array([2.]), np.array([1.]))
        eri[0,1,0,0] += .01
        with self.assertRaises(ValueError):
            solve(eps,eri,1)


if __name__=='__main__':
    unittest.main(verbosity=2)
