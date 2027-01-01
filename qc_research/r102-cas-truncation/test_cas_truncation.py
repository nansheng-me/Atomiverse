"""Check the CAS cut against explicit normalized spin-chain projections."""

import unittest
from functools import partial
from importlib import import_module

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal, assert_equal

chain = import_module("r98-cas-dmrg-truncation.schmidt")
schmidt = import_module("cas-schmidt.schmidt").schmidt
pin = import_module("r102-cas-truncation.pin")

# pin.py, truncations[*].retained, NumPy 2.6.0 and SciPy 1.18.1.
RETAINED = np.array([0.962333101985923, 0.9999939016082328, 0.9999997911317665, 1.0])
FIDELITY_ERROR = "CAS retained weight differs from state fidelity"
assert_probability = partial(assert_allclose, atol=pin.ATOL, rtol=pin.RTOL, equal_nan=False)


def occupation(index):
    """Read site 1 from the high bit, with up = alpha and down = beta."""
    return tuple(1 if index & (1 << bit) else 2 for bit in range(7, -1, -1))


def assert_fidelity(ground, states, tails):
    fidelity = abs(ground.conj() @ states) ** 2
    retained = np.subtract(1, tails)
    assert_probability(retained, fidelity, err_msg=FIDELITY_ERROR)
    assert_probability(retained, RETAINED)
    assert_probability(fidelity, RETAINED)


class TestCasTruncation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assert_equal(chain.RANKS, pin.RANKS)
        cls.result = chain.solve()
        ground, states = cls.result.ground, cls.result.states
        assert_equal(ground.shape, (256,))
        assert_equal(states.shape, (256, 4))
        vectors = np.column_stack((ground, states))
        assert_probability(np.linalg.norm(vectors, axis=0), 1)
        sector = np.bitwise_count(np.arange(256)) == 4
        assert_probability(np.sum(abs(vectors[~sector]) ** 2, axis=0), 0)

        cls.occupations = {occupation(index): ground[index] for index in np.flatnonzero(sector)}
        cls.rank, cls.tails = schmidt(cls.occupations, 4, chain.RANKS)

    def test_signed_site_order(self):
        assert_equal(occupation(0b11110000), (1, 1, 1, 1, 2, 2, 2, 2))
        assert_equal(len(self.occupations), 70)
        restored = np.zeros_like(self.result.ground)
        for sites, amplitude in self.occupations.items():
            assert_equal((sites.count(1), sites.count(2)), (4, 4))
            index = np.packbits(np.array(sites) == 1, bitorder="big")[0]
            restored[index] = amplitude
        assert_array_equal(restored, self.result.ground)

    def test_full_space_reference(self):
        rows = pin.reference()["truncations"]
        assert_array_equal([row["rank"] for row in rows], chain.RANKS)
        assert_probability([row["retained"] for row in rows], RETAINED)
        assert_probability(self.tails, [row["discarded"] for row in rows])

    def test_retained_fidelity(self):
        assert_equal(self.rank, 16)
        assert_equal(np.shape(self.tails), (4,))
        assert_equal(self.result.discarded.shape, (4,))
        assert_probability(self.tails, self.result.discarded)
        assert_fidelity(self.result.ground, self.result.states, self.tails)
        assert_probability(self.tails[-1], 0)

    def test_reject_swapped_central_sites(self):
        swapped = {(*sites[:3], sites[4], sites[3], *sites[5:]): value for sites, value in self.occupations.items()}
        rank, tails = schmidt(swapped, 4, chain.RANKS)
        assert_equal(rank, 16)
        assert_equal(len(tails), len(pin.RANKS))
        assert_equal(np.isfinite(tails).all(), True)
        with np.testing.assert_raises_regex(AssertionError, FIDELITY_ERROR):
            assert_fidelity(self.result.ground, self.result.states, tails)

    def test_reject_swapped_state_columns(self):
        swapped = self.result.states[:, [1, 0, 2, 3]]
        assert_probability(np.linalg.norm(swapped, axis=0), 1)
        with np.testing.assert_raises_regex(AssertionError, FIDELITY_ERROR):
            assert_fidelity(self.result.ground, swapped, self.tails)
