"""Check spatial singlet terms and eigenpairs against unrestricted spin matrices."""

import json
import unittest
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
from fixtures.bse.bse import solve


class TestSinglet(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        lines = Path(__file__).with_name("reference.jsonl").read_text().splitlines()
        cls.scalar, cls.coupled = map(json.loads, lines)

    def test_scalar(self):
        energy = self.check_singlet(self.scalar, "scalar", 2, 1, 1e-13)
        np.testing.assert_allclose(energy, [0.5 - 0.06 / 1.08 + 0.02], rtol=0, atol=1e-13, equal_nan=False)

    def test_coupled(self):
        self.check_singlet(self.coupled, "coupled", 5, 2, 1e-12)

    def check_singlet(self, record, name, n, nocc, atol):
        np.testing.assert_equal(record["case"], name)
        np.testing.assert_equal(record["atol_Ha"], atol)
        np.testing.assert_equal(record["nocc"], nocc)
        eps = np.asarray(record["eps_Ha"])
        factors = np.asarray(record["factors"])
        np.testing.assert_equal(eps.shape, (n,))
        np.testing.assert_equal(factors.shape[1:], (n, n))
        pairs = np.array(list(product(range(nocc), range(nocc, n))))
        np.testing.assert_array_equal(record["pairs"], pairs, strict=True)
        m = len(pairs)
        spin = np.asarray(record["spin_Ha"])
        np.testing.assert_equal(spin.shape, (2 * m, 2 * m))
        aa, ab = spin[:m, :m], spin[:m, m:]
        ba, bb = spin[m:, :m], spin[m:, m:]
        u = np.tile(np.eye(m), (2, 1)) / np.sqrt(2)
        projected = u.T @ spin @ u

        result = solve(eps, np.tensordot(factors, factors, axes=(0, 0)), nocc)
        i, a = pairs.T
        np.testing.assert_array_equal(result["i"], i, strict=True)
        np.testing.assert_array_equal(result["a"], a, strict=True)
        gap = np.diag(eps[a] - eps[i])
        triplet, singlet = result["h_triplet"], result["h_singlet"]
        np.testing.assert_equal(triplet.shape, (m, m))
        direct = triplet - gap
        exchange = singlet - triplet
        close = partial(np.testing.assert_allclose, rtol=0, atol=atol, equal_nan=False, strict=True)
        close(direct, aa - ab - gap)
        close(direct, bb - ba - gap)
        close(exchange, ab + ba)
        close(singlet, projected)

        energies, vectors = result["singlet"], result["singlet_vectors"]
        np.testing.assert_equal(energies.shape, (m,))
        np.testing.assert_equal(vectors.shape, (m, m))
        close(energies, np.asarray(record["singlet_Ha"]))
        lifted = u @ vectors
        close(spin @ lifted, lifted * energies)
        close(lifted.T @ lifted, np.eye(m), atol=1e-12)

        for fault, wrong in (
            ("half exchange", triplet + exchange / 2),
            ("double direct", singlet + direct),
        ):
            with self.subTest(fault=fault):
                np.testing.assert_array_less(100 * atol, np.max(np.abs(wrong - projected)))
                np.testing.assert_raises(AssertionError, close, wrong, projected)
        return energies
