import unittest
import numpy as np
from bse import solve


def interaction(n):
    x = np.random.default_rng(7).normal(size=(n, n, 8))*0.04
    x += x.swapaxes(0, 1)
    return np.einsum("pqk,rsk->pqrs", x, x)


class TestBSE(unittest.TestCase):
    def test_scalar(self):
        # Rank-one Coulomb kernel. W_00,11 = .2*.3/(1+4*.1^2/.5).
        y = np.array([[.2, .1], [.1, .3]])
        v = np.einsum("ij,kl->ijkl", y, y)
        r = solve([-.3, .2], v, 1)
        self.assertAlmostEqual(r["triplet"][0], .5-.06/1.08)
        self.assertAlmostEqual(r["singlet"][0], .5-.06/1.08+.02)

    def test_full_dyson_and_spin(self):
        e = np.array([-.6, -.3, .1, .11, .6])
        v = interaction(5)
        r = solve(e, v, 2)
        pairs = [(i, a) for i in range(2) for a in range(2, 5)]
        # Independent Dyson solve in ordered pair space, both ia and ai.
        pol = np.zeros((5, 5))
        for i, a in pairs:
            pol[i, a] = pol[a, i] = -2/(e[a]-e[i])
        mat = v.reshape(25, 25)
        w = np.linalg.solve(np.eye(25)-mat@np.diag(pol.ravel()), mat).reshape(v.shape)
        np.testing.assert_allclose(w, r["w"], atol=1e-13, rtol=0)
        self.assertGreaterEqual(np.linalg.eigvalsh(mat-w.reshape(25, 25)).min(), -1e-12)
        # Explicit spin-conserving basis. Spin exchange cancels in odd sector.
        h = np.zeros((12, 12))
        for p, (i, a) in enumerate(pairs):
            for q, (j, b) in enumerate(pairs):
                for s in range(2):
                    for t in range(2):
                        h[6*s+p, 6*t+q] = (v[i,a,j,b] - (s==t)*w[i,j,a,b]
                                           + (s==t and p==q)*(e[a]-e[i]))
        for spin, sign in [("singlet", 1), ("triplet", -1)]:
            c = r[spin+"_vectors"]
            x = np.vstack([c, sign*c])/np.sqrt(2)
            np.testing.assert_allclose(h@x, x*r[spin], atol=1e-13, rtol=0)
            np.testing.assert_allclose(x.T@x, np.eye(6), atol=1e-13, rtol=0)

    def test_scissor(self):
        e = np.array([-.5, -.2, .4, .7])
        v = interaction(4)
        ks = solve(e, v, 2)
        qp = solve(e, v, 2, qp=e+[0,0,.12,.12])
        np.testing.assert_array_equal(qp["w"], ks["w"])
        for spin in ("singlet", "triplet"):
            np.testing.assert_allclose(qp[spin], ks[spin]+.12, atol=1e-13, rtol=0)

    def test_zero(self):
        r = solve([-.6,-.5,.2,.2], np.zeros((4,)*4), 2)
        for spin in ("singlet", "triplet"):
            np.testing.assert_allclose(r[spin], [.7,.7,.8,.8])

    def test_reject(self):
        v = interaction(2)
        with self.assertRaises(ValueError):
            solve([1,1],v,1)
        with self.assertRaises(ValueError):
            solve([0,1],v,1,[2,0])
        v[0,1,1,1] += .1
        with self.assertRaises(ValueError):
            solve([0,1],v,1)


if __name__ == "__main__":
    unittest.main()
