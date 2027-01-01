"""Time-reversal reduction of the independent-particle density response."""

import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np


def representatives(size):
    """Yield q, representative k indices and their weights in this q block."""
    mesh = np.arange(size)
    for q in range(size // 2 + 1):
        if q == -q % size:
            k = mesh[mesh <= -mesh % size]
            yield q, k, np.where(k == -k % size, 1, 2) / size
        else:
            yield q, mesh, np.full(size, 1 / size)


def reduced_response(energies, spinors, frequencies):
    """Return chi0[q, u, site, site'] in Ha^-1 assuming time reversal."""
    size = len(energies)
    response = np.empty((size, len(frequencies), 2, 2), dtype=complex)
    for q, k, weights in representatives(size):
        j = (k + q) % size
        gap = energies[j, 1] - energies[k, 0]
        columns = (spinors[k, :, 0].conj() * spinors[j, :, 1]).T
        adjoint = columns.conj().T
        numerator = -4 * weights * gap
        gap_squared = gap**2
        for index, u in enumerate(frequencies):
            factors = numerator / (gap_squared + u**2)
            response[q, index] = (columns * factors) @ adjoint
        if q == -q % size:
            response[q].imag.fill(0)
        else:
            np.conjugate(response[q], out=response[-q])
    return response


class TestTimeReversal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pin = Path(__file__).with_name("pin.py")
        record = json.loads(subprocess.check_output([sys.executable, "-B", pin]))
        np.testing.assert_array_equal(record["q"], np.arange(6))
        np.testing.assert_array_equal(record["u_Ha"], [0.0, 0.3, 1.2])
        cls.frequencies = np.array(record["u_Ha"])
        cls.energies = np.array(record["energies_Ha"])
        cls.shifted = np.array(record["shifted_energies_Ha"])

        def unpack(key):
            values = record[key]
            data = np.asarray(values["real"]) + 1j * np.asarray(values["imag"])
            np.testing.assert_array_equal(np.isfinite(data), True)
            return data

        cls.spinors = unpack("spinors")
        cls.symmetric = unpack("symmetric_Ha_inv")
        cls.broken = unpack("broken_Ha_inv")

    def test_orbit_coverage_and_normalization(self):
        size = len(self.energies)
        visits = np.zeros((size, size), dtype=int)
        count = 0
        for q, indices, weights in representatives(size):
            np.testing.assert_allclose(weights.sum(), 1, rtol=0, atol=1e-15, equal_nan=False)
            for k, weight in zip(indices, weights, strict=True):
                count += 1
                orbit = {(q, k), (-q % size, -k % size)}
                for pair in orbit:
                    visits[pair] += 1
                multiplicity = sum(transfer == q for transfer, _ in orbit)
                np.testing.assert_equal(weight, multiplicity / size)
        np.testing.assert_equal(count, 20)
        np.testing.assert_array_equal(visits, 1)

    def test_complex_response_matches_full_mesh(self):
        np.testing.assert_allclose(self.energies[-np.arange(6)], self.energies, rtol=0, atol=1e-15, equal_nan=False)
        np.testing.assert_allclose(
            self.spinors[-np.arange(6)], self.spinors.conj(), rtol=0, atol=1e-15, equal_nan=False
        )
        response = reduced_response(self.energies, self.spinors, self.frequencies)
        np.testing.assert_array_equal(response.shape, (6, 3, 2, 2))
        np.testing.assert_array_equal(np.isfinite(response), True)
        np.testing.assert_allclose(response, self.symmetric, rtol=0, atol=1e-12, equal_nan=False)
        np.testing.assert_allclose(response[-np.arange(6)], response.conj(), rtol=0, atol=1e-12, equal_nan=False)
        np.testing.assert_array_less(1e-2, abs(response[1, 0, 0, 1].imag))

    def test_broken_symmetry_invalidates_reduction(self):
        shift = np.zeros_like(self.energies)
        shift[5, 1] = 0.25
        np.testing.assert_array_equal(self.shifted, self.energies + shift)
        np.testing.assert_allclose(self.shifted[5, 1] - self.shifted[1, 1], 0.25, atol=1e-15, rtol=0, equal_nan=False)
        # A Hermitian projection would erase this finite-frequency signal.
        np.testing.assert_array_less(1e-12, abs(self.broken[1, 1, 0, 0].imag))
        # Deliberately violate the precondition. At q=0 the representative k=1 misses the shift at k=5.
        forced = reduced_response(self.shifted, self.spinors, self.frequencies)
        np.testing.assert_array_equal(np.isfinite(forced), True)
        change = (self.broken - self.symmetric)[0, 0, 0, 0]
        error = (self.broken - forced)[0, 0, 0, 0]
        np.testing.assert_array_less(1e-2, abs(error))
        np.testing.assert_allclose([change, error], 25 / 1209, rtol=0, atol=1e-12, equal_nan=False)
