"""Checks against a finite torus, closed walks, and the continuous phase distribution."""

import unittest

import numpy as np
import pin
from magnon_dos import branches, dos
from numpy.testing import assert_allclose, assert_array_equal, assert_raises


def check_fourth_moment(energies):
    assert_allclose(np.mean((energies - 3) ** 4), pin.WALKS[4], atol=1e-11, rtol=0)


class MagnonDosTest(unittest.TestCase):
    def test_high_symmetry_points(self):
        x = branches(6)
        assert_allclose(x[:, 0, 0], [0, 6], atol=1e-12, rtol=0)
        assert_allclose(x[:, 2, 4], [3, 3], atol=1e-12, rtol=0)
        assert_allclose(x[:, 3, 0], [2, 4], atol=1e-12, rtol=0)

    def test_dense_spectrum_and_multiplicities(self):
        x = branches(6)
        reference = pin.dense_spectrum()
        assert_allclose(np.sort(x.ravel()), reference, atol=1e-12, rtol=0)
        edges, counts, density = dos(x)
        boundaries = np.linspace(0, 6, 32)
        assert_array_equal(edges, boundaries)
        # The lower 36 and upper 36 modes meet at 3, inside the central bin.
        # Compare only interior edges so endpoint roundoff keeps its full weight.
        bands = reference.reshape(2, 36)
        cumulative = np.count_nonzero(bands[:, :, None] < boundaries[1:-1], axis=1)
        expected = np.diff(cumulative, axis=1, prepend=0, append=36)
        assert_array_equal(counts, expected)
        assert_allclose(density * np.diff(edges), expected / 72, atol=1e-12, rtol=0)

    def test_closed_walk_moments(self):
        x = branches(6)
        assert_allclose([np.mean(x**p) for p in range(5)], pin.MOMENTS, atol=1e-11, rtol=0)
        check_fourth_moment(x)

    def test_two_bond_control_fails_fourth_moment(self):
        phase = np.exp(2j * np.pi * np.arange(6) / 6)
        radius = np.sqrt(1.5) * np.abs(1 + phase[:, None])
        radius = np.broadcast_to(radius, (6, 6))
        x = np.stack((3 - radius, 3 + radius))
        assert_allclose([np.mean(x**p) for p in range(4)], pin.MOMENTS[:4], atol=1e-11, rtol=0)
        assert_allclose(np.mean((x - 3) ** 4), 13.5, atol=1e-11, rtol=0)
        with assert_raises(AssertionError):
            check_fourth_moment(x)

    def test_continuum_convergence(self):
        reference = pin.continuum_masses()
        assert np.all(reference >= 0)
        assert_allclose(reference.sum(), 1, atol=1e-12, rtol=0)
        errors = []
        for n in (24, 48, 96, 192):
            edges, counts, density = dos(branches(n))
            assert_array_equal(counts.sum(axis=1), [n**2, n**2])
            assert np.isfinite(density).all() and np.all(density >= 0)
            masses = density * np.diff(edges)
            assert_allclose(masses.sum(axis=1), [0.5, 0.5], atol=1e-12, rtol=0)
            assert_allclose(masses.sum(), 1, atol=1e-12, rtol=0)
            errors.append(np.abs(masses.sum(axis=0) - reference).sum())
        assert np.all(np.diff(errors) < 0), errors
        assert errors[-1] < 0.01, errors

    def test_float32_normalization(self):
        for n in (8, 11):
            with self.subTest(n=n):
                edges, _, density = dos(branches(n).astype(np.float32))
                weights = density @ np.diff(edges)
                assert_allclose(weights, [0.5, 0.5], atol=1e-12, rtol=0)
                assert_allclose(weights.sum(), 1, atol=1e-12, rtol=0)
                assert_array_equal(edges, np.linspace(0, 6, 32))

    def test_endpoint_roundoff_and_invalid_energies(self):
        x = branches(1)
        x[:, 0, 0] = [-5e-13, 6 + 5e-13]
        _, counts, _ = dos(x)
        assert counts[0, 0] == counts[1, -1] == 1
        with assert_raises(ValueError):
            dos(x + 1j)
        for value in (-2e-12, 6 + 2e-12, np.nan, np.inf):
            x[0, 0, 0] = value
            with assert_raises(ValueError):
                dos(x)

    def test_invalid_mesh(self):
        with assert_raises(ValueError):
            branches(0)
        with assert_raises(ValueError):
            dos(np.zeros((2, 3, 4)))
