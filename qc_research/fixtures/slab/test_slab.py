import unittest
from slab import kernel,real_energy,closed_form,reciprocal,math,pi,quad


class SlabTests(unittest.TestCase):
    def test_zero_mode(self):
        with self.assertRaises(ValueError):
            kernel(0.,0,30.)
        self.assertEqual(kernel(0.,0,30.,neutral=True),0.)
        for n in (-6,-3,-2,-1,1,2,3,6):
            expected = 8*pi/(2*pi*n/30.)**2 if n%2 else 0
            self.assertAlmostEqual(kernel(0,n,30.),expected,delta=2e-13)

    def test_small_q(self):
        L=30.
        for q in (1e-18,1e-100,1e-200):
            self.assertAlmostEqual(kernel(q,0,L)*q/(2*pi*L),1,places=14)
            self.assertAlmostEqual(kernel(q,2,L)/q*(4*pi/L)**2/(2*pi*L),1,places=14)

    def test_finite_q_integral(self):
        # Fourier transform of 2 pi exp(-q |z|)/q on [-L/2,L/2].
        for L in (12.,32.):
            for q in (.015,.2,1.3,3.):
                for n in (-7,-2,0,1,4):
                    g=2*pi*n/L
                    raw,_=quad(lambda z:math.exp(-q*z),0,L/2,weight='cos',wvar=g,epsabs=2e-13,epsrel=2.e-13)
                    expected=4*pi/q*raw
                    self.assertAlmostEqual(kernel(q,n,L),expected,delta=2e-11*max(1.,abs(expected)))

    def test_gaussian_layers(self):
        for d,s,sigma in [(4.,.5,.01),(3.,.35,.04)]:
            ref=real_energy(d,s,sigma)
            self.assertAlmostEqual(ref,closed_form(d,s,sigma),delta=2e-15)
            for L in (24.,32.,48.,64.,96.):
                self.assertAlmostEqual(reciprocal(L,d,s,sigma,24.),ref,delta=2e-15)
                periodic=reciprocal(L,d,s,sigma,24.,False)
                self.assertAlmostEqual(ref-periodic,2*pi*(d*sigma)**2/L,delta=2e-15)
        self.assertGreater(abs(reciprocal(12.,4.,.5,.01,24.)-real_energy(4.,.5,.01)),1.e-8)

    def test_invalid(self):
        for q,n,L in [(-1,0,1),(1,.5,12),(1,0,0),(float('nan'),0,1)]:
            with self.assertRaises(ValueError):
                kernel(q,n,L)


if __name__ == '__main__':
    unittest.main(verbosity=2)
