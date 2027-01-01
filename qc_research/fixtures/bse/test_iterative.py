import unittest
import numpy as np
from bse import solve
from iterative import compare_si, lowest, operator, screen
from test_bse import interaction


class Iterative(unittest.TestCase):
    def test_action(self):
        e = np.linspace(-1,1,8)
        v = interaction(len(e))
        r = solve(e,v,3)
        w = screen(e,3,v)
        x = np.random.default_rng(505).normal(size=(15,4))
        for b in (1,2,7):
            for spin in ("singlet", "triplet"):
                op = operator(e,3,v,w,spin,b)
                np.testing.assert_allclose(op@x,r["h_"+spin]@x,rtol=0,atol=1e-12)

    def test_degenerate(self):
        e = np.array([-2., -1., .2, .2, .2, 1., 1.1])
        v = np.zeros((7,)*4)
        op = operator(e,2,v,v,"triplet")
        en, c, res = lowest(op,3)
        np.testing.assert_allclose(en,1.2,rtol=0,atol=1e-12)
        np.testing.assert_allclose(c@c.T,np.diag([0]*5+[1]*3+[0]*2),rtol=0,atol=1e-12)
        self.assertLess(max(res),1e-12)

    def test_si(self):
        compare_si()


if __name__ == "__main__":
    unittest.main()
