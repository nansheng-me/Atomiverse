"""CPU regression for half-cell Coulomb truncation at fixed physical cutoffs."""

import math
import unittest

from fixtures.slab.slab import closed_form, kernel, real_energy, reciprocal
from numpy.testing import assert_allclose, assert_equal, assert_raises
from pin import ATOL, CASES, finite_energy

CUTOFFS = (20, 24)
PLATEAU_START = 20  # bohr


class SlabTests(unittest.TestCase):
    def test_neutral_head_and_parity(self):
        height = 24
        with assert_raises(ValueError):
            kernel(0, 0, height)
        assert_equal(kernel(0, 0, height, neutral=True), 0)
        for n in (-4, -3, -1, 1, 3, 4):
            g = 2 * math.pi * n / height
            expected = 8 * math.pi / g**2 if n % 2 else 0
            assert_allclose(kernel(0, n, height, neutral=True), expected, rtol=2e-15, atol=0)

    def test_real_space_pins(self):
        # Offline pin.py, SciPy 1.18.1, half_cell_Ha_bohr2 and analytic_Ha_bohr2.
        assert_allclose(finite_energy(12, 4, 0.5, 0.01), 0.00215816884404035, rtol=0, atol=ATOL)
        assert_allclose(finite_energy(16, 4, 0.5, 0.01), 0.0021587833526907313, rtol=0, atol=ATOL)
        for params, expected in (
            ((4, 0.5, 0.01), 0.0021587833538356167),
            ((3, 0.35, 0.04), 0.026188992849491284),
        ):
            assert_allclose(real_energy(*params), expected, rtol=0, atol=ATOL)
            assert_allclose(closed_form(*params), expected, rtol=0, atol=ATOL)

    def test_cutoff_and_vacuum_convergence(self):
        for d, width, sigma, heights in CASES:
            isolated = real_energy(d, width, sigma)
            for height in heights:
                with self.subTest(d=d, height=height):
                    args = (height, d, width, sigma)
                    energies = [reciprocal(*args, cutoff) for cutoff in CUTOFFS]
                    assert_allclose(energies, finite_energy(*args), rtol=0, atol=ATOL)
                    assert_allclose(*energies, rtol=0, atol=ATOL)
                    if height >= PLATEAU_START:
                        assert_allclose(energies, isolated, rtol=0, atol=ATOL)

    def test_insufficient_vacuum(self):
        isolated = real_energy(4, 0.5, 0.01)
        for cutoff in CUTOFFS:
            errors = [abs(reciprocal(h, 4, 0.5, 0.01, cutoff) - isolated) for h in (12, 16, 20)]
            assert errors[0] > 1e-8
            assert errors[0] > errors[1] > errors[2]

    def test_isolated_plateau_rejects_periodic_images(self):
        for d, width, sigma, heights in CASES:
            isolated = real_energy(d, width, sigma)
            for height in heights:
                if height < PLATEAU_START:
                    continue
                deficit = 2 * math.pi * (sigma * d) ** 2 / height
                for cutoff in CUTOFFS:
                    with self.subTest(d=d, height=height, cutoff=cutoff):
                        periodic = reciprocal(height, d, width, sigma, cutoff, truncate=False)
                        assert math.isfinite(periodic)
                        with assert_raises(AssertionError):
                            assert_allclose(periodic, isolated, rtol=0, atol=ATOL)
                        assert_allclose(isolated - periodic, deficit, rtol=0, atol=ATOL)
