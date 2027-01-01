"""Ordered impurity solves on frequency-first stacks of complex matrices."""

import unittest

import numpy as np
import pin


def weiss_update(g, sigma):
    """Remove the self-energy (eV) from G to recover G0 (inverse eV)."""
    return np.linalg.solve(np.eye(g.shape[-1]) + g @ sigma, g)


def dyson_update(g0, sigma):
    """Dress G0 with the self-energy (eV) to recover G (inverse eV)."""
    return np.linalg.solve(np.eye(g0.shape[-1]) - g0 @ sigma, g0)


# Full impurity blocks from pin.py (NumPy 2.6.0), in inverse eV.
G0 = np.array(
    [
        [
            [0.22965676038233285 - 1.8397869360364636j, -0.23595889638188206 - 0.16370099356287982j],
            [-0.23345801816381442 + 0.15007275710184456j, 1.1548279206630683 - 1.0738396178860914j],
        ],
        [
            [-0.03601915183932074 - 0.7785177071599004j, -0.07325278480181938 - 0.03881349026900168j],
            [-0.06326436746793651 + 0.052104220071776834j, 0.25435781630618126 - 0.7344058755965671j],
        ],
        [
            [-0.02025713723557018 - 0.4912455718818577j, -0.029895760135205313 - 0.016799242874121045j],
            [-0.026819320023024857 + 0.020992433069622087j, 0.09906913859021442 - 0.48209500194475613j],
        ],
        [
            [-0.011661653901323617 - 0.3568365946108215j, -0.015745837946124573 - 0.009225313911074272j],
            [-0.014500173378756254 + 0.010933301650616581j, 0.05169410825719996 - 0.35358320144068395j],
        ],
    ]
)
G = np.array(
    [
        [
            [0.01862315475883619 - 1.7817422671881988j, -0.051339209999467096 + 0.02470751508580639j],
            [0.04265531735255799 + 0.1001216328982529j, 0.9406636617003236 - 1.3355573391238273j],
        ],
        [
            [-0.046299220067098766 - 0.7630221908212996j, -0.04826495539959514 - 0.044137656645665393j],
            [-0.05242051047399354 + 0.02751700215417257j, 0.22007528251327685 - 0.720700699720047j],
        ],
        [
            [-0.021970989579585775 - 0.486812504888018j, -0.024274116956554702 - 0.020159410618540687j],
            [-0.026163806478705344 + 0.01424170616474205j, 0.0926307363823075 - 0.4753202380375791j],
        ],
        [
            [-0.012145646660874877 - 0.35507111243146117j, -0.013805125067177718 - 0.010841481730415915j],
            [-0.014643251154476221 + 0.00834484467309419j, 0.04981373841837432 - 0.3505408942449982j],
        ],
    ]
)


class WeissUpdateTest(unittest.TestCase):
    sigma = pin.pole(pin.Z)

    @staticmethod
    def assert_matrices(actual, expected):
        for stack in (actual, expected):
            np.testing.assert_equal(stack.shape, (4, 2, 2))
            np.testing.assert_array_equal(np.isfinite(stack), True)
        np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)

    def test_replay_full_resolvents(self):
        self.assert_matrices(pin.project(pin.H0, pin.Z), G0)
        self.assert_matrices(pin.project(pin.H1, pin.Z), G)

    def test_weiss_from_dressed(self):
        self.assert_matrices(weiss_update(G, self.sigma), G0)

    def test_dyson_from_weiss(self):
        self.assert_matrices(dyson_update(G0, self.sigma), G)

    def test_inverse_weiss_from_bath(self):
        z = pin.Z[:, None, None]
        bath = (pin.V @ pin.V.conj().T) / (z - pin.B)
        self.assert_matrices(np.linalg.inv(G) + self.sigma, z * np.eye(2) - pin.H - bath)

    def test_self_energy_from_inverse_difference(self):
        self.assert_matrices(np.linalg.inv(G0) - np.linalg.inv(G), self.sigma)

    def test_reversed_dyson_product_fails(self):
        reverse = self.sigma @ G0
        np.testing.assert_array_less(1e-4, np.max(abs(G0 @ self.sigma - reverse)))
        wrong = np.linalg.solve(np.eye(2) - reverse, G0)
        np.testing.assert_array_equal(np.isfinite(wrong), True)
        np.testing.assert_array_less(1e-6, np.max(abs(wrong - G)))
