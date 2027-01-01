"""Spin-1 AKLT bond, edge multiplet and ring-gap checks."""

import unittest

import numpy as np
from aklt import bond_projector, spectra
from pin import dense_spectra

# pin.py JSON gap fields, in (open, periodic) order. NumPy 2.6.0, SciPy 1.18.1.
GAPS = {
    4: (0.4489558658593634, 0.33333333333333365),
    5: (0.4132398059490845, 0.4539565987693803),
    6: (0.39845123178043057, 0.3478657293446492),
}
TOL = 1e-11


def sorted_levels(sectors):
    """Merge all magnetization sectors without collapsing degenerate levels."""
    return np.sort(np.concatenate(list(sectors.values())))


def check_ring(energies, gap):
    """Test uniqueness first so an omitted closing bond has a specific diagnostic."""
    assert np.count_nonzero(abs(energies) <= TOL) == 1, "ring ground state must be unique"
    assert energies[1] > TOL
    np.testing.assert_allclose(energies[1] - energies[0], gap, atol=TOL, rtol=0)


class TestAKLT(unittest.TestCase):
    def test_spin_two_projector(self):
        h = bond_projector()
        np.testing.assert_allclose(h, h.T, atol=1e-13, rtol=0)
        np.testing.assert_allclose(h @ h, h, atol=1e-13, rtol=0)
        np.testing.assert_allclose(np.linalg.eigvalsh(h), [0] * 4 + [1] * 5, atol=1e-13, rtol=0)
        # Sector-local indexing requires a conserved sum of the two magnetic numbers.
        rows, cols = np.nonzero(h)
        np.testing.assert_array_equal(rows // 3 + rows % 3, cols // 3 + cols % 3)

    def test_distinct_sites(self):
        for solve in (spectra, dense_spectra):
            with self.subTest(solver=solve.__name__), np.testing.assert_raises_regex(ValueError, "at least three"):
                solve(2)

    def test_fixed_width_site_counts(self):
        for solve in (spectra, dense_spectra):
            expected = solve(5)
            for dtype in (np.int8, np.uint8):
                with self.subTest(solver=solve.__name__, dtype=dtype.__name__):
                    np.testing.assert_equal(solve(dtype(5)), expected)

    def test_complete_spectra(self):
        for n in GAPS:
            reference = dense_spectra(n)
            actual = spectra(n)
            for boundary in ("open", "periodic"):
                with self.subTest(n=n, boundary=boundary):
                    sectors = actual[boundary]
                    assert sorted(sectors) == list(range(-n, n + 1))
                    energies = sorted_levels(sectors)
                    assert energies.size == 3**n
                    assert np.isfinite(energies).all()
                    assert energies[0] >= -TOL
                    np.testing.assert_allclose(energies, reference[boundary], atol=TOL, rtol=0)

    def test_edge_multiplet_and_ring_gap(self):
        for n, (open_gap, ring_gap) in GAPS.items():
            with self.subTest(n=n):
                chain = spectra(n)
                for boundary, expected in (("open", {-1: 1, 0: 2, 1: 1}), ("periodic", {0: 1})):
                    for m, levels in chain[boundary].items():
                        assert np.count_nonzero(abs(levels) <= TOL) == expected.get(m, 0), (boundary, m)
                opened = sorted_levels(chain["open"])
                assert np.count_nonzero(abs(opened) <= TOL) == 4
                assert opened[4] > TOL
                np.testing.assert_allclose(opened[4] - opened[0], open_gap, atol=TOL, rtol=0)
                ring = sorted_levels(chain["periodic"])
                check_ring(ring, ring_gap)
                with np.testing.assert_raises_regex(AssertionError, "ring ground state must be unique"):
                    check_ring(opened, ring_gap)
                assert abs((opened[1] - opened[0]) - ring_gap) > TOL
