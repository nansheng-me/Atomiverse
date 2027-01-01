"""Independent thermal trace, quadrature and sampling checks."""

import unittest

import numpy as np
import pin
import thermal_lanczos as cpu
from numpy.testing import assert_allclose, assert_array_equal

# pin.py, NumPy 2.6.0, open four-site chain, JSON moments for the five beta values.
PINNED = np.array(
    [
        [16.0, -4.440892098500626e-16, 8.999999999999996],
        [16.00000004500075, -0.0009000225018445107, 9.00045005531453],
        [16.294875988427933, -2.421599324127369, 10.506129404334104],
        [21.84919954785812, -13.83101176154278, 22.27874961088771],
        [53.73357969704207, -60.16672729152185, 85.98987069580787],
    ]
)
TOL = 1e-11


class ThermalLanczosTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = pin.hamiltonian()
        levels, cls.vectors = np.linalg.eigh(cls.h)
        cls.terms = pin.spectral_terms(levels)
        cls.trace = cls.terms.sum(axis=-1)
        cls.basis = np.eye(16)
        cls.probes = cpu.sign_probes()
        cls.sweep = cpu.estimate(cls.basis, pin.BETA)
        cls.seeded = cpu.estimate(cls.probes, pin.BETA)

    def test_dense_spectrum_trace(self):
        analytic = pin.spectral_terms(pin.multiplets()).sum(axis=-1)
        assert_allclose(self.trace, analytic, atol=1e-12, rtol=0)
        assert_allclose(self.trace, PINNED, atol=1e-12, rtol=0)

    def test_bit_action(self):
        assert_array_equal(np.column_stack([cpu._apply(q) for q in self.basis]), self.h)

    def test_invariant_subspace(self):
        nodes, weights = cpu._quadrature(self.basis[0], 16)
        assert_array_equal(nodes, [0.75])
        assert_array_equal(weights, [1.0])

    def test_sign_probes(self):
        assert_array_equal(self.probes.shape, (512, 16))
        assert_array_equal(self.probes, cpu.sign_probes())
        assert_array_equal(abs(self.probes), 0.25)
        expected = np.random.Generator(np.random.PCG64(98)).choice([-1.0, 1.0], size=(512, 16))
        assert_array_equal(self.probes, expected / 4)

    def test_unit_probe_projections_and_ratios(self):
        for probes, result in ((self.basis, self.sweep), (self.probes, self.seeded)):
            with self.subTest(count=len(probes)):
                for values in result:
                    assert_array_equal(np.isfinite(values), True)
                # At beta zero the zeroth moment is the sum of Ritz weights.
                assert_allclose(result.per_probe[:, 0, 0], 1, atol=TOL, rtol=0)
                assert_allclose(result.moments[0, 0], 16, atol=TOL, rtol=0)
                overlaps = (probes @ self.vectors) ** 2
                exact = np.einsum("ra,bka->rbk", overlaps, self.terms)
                assert_allclose(result.per_probe, exact, atol=TOL, rtol=0)
                trace = 16 * exact.mean(axis=0)
                assert_allclose(result.moments, trace, atol=TOL, rtol=0)
                z, first, second = trace.T
                energy = first / z
                capacity = pin.BETA**2 * (second / z - energy**2)
                assert_allclose(result.energy, energy, atol=TOL, rtol=0)
                assert_allclose(result.heat_capacity, capacity, atol=TOL, rtol=0)

    def test_complete_trace_high_temperature(self):
        assert_allclose(self.sweep.moments, self.trace, atol=TOL, rtol=0)
        assert_allclose(self.sweep.energy[0], 0, atol=TOL, rtol=0)
        assert_allclose(self.sweep.heat_capacity[0], 0, atol=TOL, rtol=0)
        assert_allclose(self.sweep.moments[0, 2] / 16, 9 / 16, atol=TOL, rtol=0)
        beta = pin.BETA[1]
        assert_allclose(-self.sweep.energy[1] / beta, 9 / 16, atol=4e-5, rtol=0)
        assert_allclose(self.sweep.heat_capacity[1] / beta**2, 9 / 16, atol=4e-5, rtol=0)

    def test_sign_sampling_variance(self):
        r, dim = self.probes.shape
        operators = (self.vectors * self.terms[..., None, :]) @ self.vectors.T
        off = operators[..., ~np.eye(dim, dtype=bool)]
        variance = 2 * (off**2).sum(axis=-1) / (r * dim**2)
        error = abs(self.seeded.moments / dim - self.trace / dim)
        assert_array_equal(error <= 4 * np.sqrt(variance) + TOL, True)

    def test_missing_trace_factor_fails_normalization(self):
        unscaled = self.seeded.per_probe[:, 0, 0].mean()
        assert_allclose(unscaled, 1, atol=TOL, rtol=0)
        assert_array_equal(abs(unscaled - 16) > TOL, True)

    def test_one_step_misses_neel_variance(self):
        neel = self.basis[0b0101]
        truncated = cpu.estimate([neel], [0], steps=1).per_probe[0, 0, 2]
        exact = neel @ self.h @ self.h @ neel
        assert_allclose(exact - truncated, 0.75, atol=TOL, rtol=0)
        assert_array_equal(abs(truncated - exact) > TOL, True)

    def test_invalid_inputs(self):
        for bad in ([], self.basis[0], self.basis[:, :-1], 2 * self.basis, 1j * self.basis):
            np.testing.assert_raises(ValueError, cpu.estimate, bad, [0])
        for beta in ([], [-1], [np.inf], [np.nan], [1j], 1.0):
            np.testing.assert_raises(ValueError, cpu.estimate, self.basis, beta)
        for steps in (0, 17, 1.5, True):
            np.testing.assert_raises(ValueError, cpu.estimate, self.basis, [0], steps)
