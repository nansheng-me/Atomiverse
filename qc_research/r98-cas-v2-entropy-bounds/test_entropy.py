"""Check the actual determinant contraction against projector traces and analytic limits."""

import json
import unittest
from itertools import combinations, islice, product
from math import log, sqrt

import numpy as np
from entropy import orbital_entropies
from numpy.testing import assert_allclose, assert_array_equal, assert_equal
from pin import cases, dense_trace, record

ATOL = 1e-12


class TestOrbitalEntropies(unittest.TestCase):
    def test_reductions_and_information(self):
        for name, state in cases().items():
            with self.subTest(state=name):
                ref = dense_trace(state)
                result = orbital_entropies(state)
                m = len(next(iter(state)))
                expected = np.zeros((m, m))
                assert_equal(set(result.pairs), set(combinations(range(m), 2)))
                assert_equal(set(result.pair_entropies), set(result.pairs))
                for key, (rho, spectrum, entropy) in ref.items():
                    if len(key) == 1:
                        (i,) = key
                        actual = result.singles[i]
                        value = result.single_entropies[i]
                    else:
                        i, j = key
                        actual = result.pairs[key]
                        value = result.pair_entropies[key]
                        expected[i, j] = expected[j, i] = ref[i,][2] + ref[j,][2] - entropy
                    assert_allclose(actual, rho, rtol=0, atol=ATOL, equal_nan=False)
                    assert_allclose(actual, actual.conj().T, rtol=0, atol=ATOL)
                    assert_allclose(actual.trace(), 1, rtol=0, atol=ATOL)
                    eigenvalues = np.linalg.eigvalsh(actual)
                    assert_array_equal(eigenvalues[0] >= -ATOL, True)
                    assert_allclose(eigenvalues, spectrum, rtol=0, atol=ATOL)
                    assert_allclose(value, entropy, rtol=0, atol=ATOL, equal_nan=False)
                info = result.mutual_information
                assert_allclose(info, expected, rtol=0, atol=ATOL, equal_nan=False)
                assert_allclose(info, info.T, rtol=0, atol=0)
                assert_allclose(info.diagonal(), 0, rtol=0, atol=0)
                singles = result.single_entropies
                assert_array_equal(singles >= -ATOL, True)
                assert_array_equal(singles <= log(4) + ATOL, True)
                assert_array_equal(info >= -ATOL, True)
                assert_array_equal(info <= 2 * np.minimum.outer(singles, singles) + ATOL, True)

    def test_pin_round_trip(self):
        for name, state in cases().items():
            with self.subTest(state=name):
                pin = json.loads(json.dumps(record(state), allow_nan=False))
                restored = {tuple(s): complex(re, im) for s, re, im in pin["coefficients"]}
                assert_equal(restored, state)
                result = orbital_entropies(restored)
                assert_allclose(result.single_entropies, pin["single_entropies"], rtol=0, atol=ATOL)
                assert_allclose(result.mutual_information, pin["mutual_information"], rtol=0, atol=ATOL)
                for row in pin["reductions"]:
                    sites = tuple(row["sites"])
                    if len(sites) == 2:
                        assert_allclose(result.pair_entropies[sites], row["entropy"], rtol=0, atol=ATOL)
                        assert_allclose(np.linalg.eigvalsh(result.pairs[sites]), row["spectrum"], rtol=0, atol=ATOL)

    def test_product(self):
        result = orbital_entropies(cases()["product"])
        assert_allclose(result.single_entropies, 0, rtol=0, atol=ATOL)
        assert_allclose(result.mutual_information, 0, rtol=0, atol=ATOL)

    def test_empty_sites_with_many_small_amplitudes(self):
        # Each small probability is below half a rounding unit at the dominant weight.
        spins = combinations(range(2, 12), 5)
        state = {
            tuple((i in a) + 2 * (i in b) for i in range(12)): 7e-9 for a, b in islice(product(spins, repeat=2), 30_001)
        }
        state[next(iter(state))] = sqrt(1 - 30_000 * (7e-9) ** 2)
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                result = orbital_entropies(dict(reversed(state.items())) if reverse else state)
                assert_allclose(result.singles[:2].trace(axis1=1, axis2=2), 1, rtol=0, atol=ATOL)
                assert_allclose(result.single_entropies[:2], 0, rtol=0, atol=ATOL)
                assert_allclose(result.mutual_information[0, 1], 0, rtol=0, atol=ATOL)

    def test_mixed_integer_occupations(self):
        result = orbital_entropies({(np.uint64(1), 0, np.uint64(2)): 1})
        assert_allclose(result.singles.diagonal(axis1=1, axis2=2), np.eye(4)[[1, 0, 2]], rtol=0, atol=ATOL)
        assert_allclose(result.single_entropies, 0, rtol=0, atol=ATOL)
        assert_allclose(result.mutual_information, 0, rtol=0, atol=ATOL)
        for invalid in (1.0, np.float64(2), np.uint64(2**64 - 1), True, np.timedelta64(1, "D")):
            with self.subTest(invalid=invalid), np.testing.assert_raises(ValueError):
                orbital_entropies({(np.uint64(1), invalid, 0): 1})

    def test_maximally_entangled_pair(self):
        result = orbital_entropies(cases()["maximal"])
        assert_allclose(result.single_entropies, log(4), rtol=0, atol=ATOL)
        assert_allclose(result.pair_entropies[0, 1], 0, rtol=0, atol=ATOL)
        assert_allclose(result.mutual_information[0, 1], 2 * log(4), rtol=0, atol=ATOL)

    def test_unsigned_swap_destroys_cancellation(self):
        state = cases()["crossing"]
        result = orbital_entropies(state)
        assert_allclose(result.single_entropies[[0, 2]], log(2), rtol=0, atol=ATOL)
        assert_allclose(result.pairs[0, 2][4, 1], 0, rtol=0, atol=ATOL)
        info = result.mutual_information[0, 2]
        assert_allclose(info, log(2), rtol=0, atol=ATOL)

        # Intentionally move site 2 past 1 without the fermionic phase.
        psi = np.zeros((4,) * 4)
        for occupation, amplitude in state.items():
            psi[occupation] = amplitude
        wrong = psi.swapaxes(1, 2).reshape(16, 16)
        unsigned = wrong @ wrong.T
        assert_allclose(unsigned[4, 1], 0.5, rtol=0, atol=ATOL)
        positive = np.linalg.eigvalsh(unsigned)
        positive = positive[positive > 0]
        wrong_info = 2 * log(2) + positive @ np.log(positive)
        assert_allclose(wrong_info, 2 * log(2), rtol=0, atol=ATOL)
        assert_allclose(wrong_info - info, log(2), rtol=0, atol=ATOL)

    def test_invalid_amplitudes(self):
        for value in (0, 0.99, 1 + 1e-10, 1e300, np.inf, np.nan, complex(0, np.nan)):
            with self.subTest(value=value), np.testing.assert_raises_regex(ValueError, "finite|norm"):
                orbital_entropies({(0, 3): value})

    def test_invalid_determinants(self):
        for state in ({}, {(): 1}, {(-1, 0): 1}, {(4, 0): 1}, {(1.5, 0): 1}, {(0,): 0.6, (0, 0): 0.8}):
            with self.subTest(state=state), np.testing.assert_raises(ValueError):
                orbital_entropies(state)

    def test_spin_populations_must_match(self):
        with np.testing.assert_raises_regex(ValueError, "alpha and beta"):
            orbital_entropies({(0, 1): 0.6, (2, 0): 0.8})
