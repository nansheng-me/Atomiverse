"""Three-state length-gauge regression and checks of the two-sided contraction."""

import unittest

import numpy as np
from biorthogonal import solve, transform, transitions
from numpy.testing import assert_allclose, assert_raises, assert_raises_regex
from pin import lehmann, model

ATOL = 1e-12
S = np.array([[1, 1 / 2, 1j / 4], [0, 1, -3 / 8], [0, 0, 1]])
SCALES = np.array([2j, -1 / 2, 1 + 1j])


class OscillatorStrength(unittest.TestCase):
    def test_hermitian_pin_against_exact_fractions(self):
        h, dipoles = model()
        assert_allclose(h, h.conj().T, rtol=0, atol=ATOL)
        assert_allclose(dipoles, dipoles.conj().transpose(0, 2, 1), rtol=0, atol=ATOL)
        gaps, weights, strengths = lehmann(h, dipoles)
        assert_allclose(gaps, [2, 3], rtol=0, atol=ATOL)
        assert_allclose(weights, [[1 / 4, 0, 1 / 16], [0, 1 / 8, 1 / 32]], rtol=0, atol=ATOL)
        assert_allclose(weights.sum(axis=1), [5 / 16, 5 / 32], rtol=0, atol=ATOL)
        assert_allclose(strengths, [5 / 12, 5 / 16], rtol=0, atol=ATOL)

    def test_similarity_transform(self):
        h, dipoles = model()
        a, transformed = transform(h, dipoles, S)
        assert abs(a - a.conj().T).max() > ATOL
        assert_allclose(S @ a, h @ S, rtol=0, atol=ATOL)
        assert_allclose(S @ transformed, dipoles @ S, rtol=0, atol=ATOL)

    def test_paired_roots(self):
        a, _ = transform(*model(), S)
        energies, bras, kets = solve(a)
        assert_allclose(energies, [-1, 1, 2], rtol=0, atol=ATOL)
        assert_allclose(bras @ kets, np.eye(3), rtol=0, atol=ATOL)
        assert_allclose(a @ kets, kets * energies, rtol=0, atol=ATOL)
        assert_allclose(bras @ a, energies[:, None] * bras, rtol=0, atol=ATOL)

    def test_unsupported_roots(self):
        for roots in ([0, 0], [0, 1j], [0, np.inf]):
            with self.subTest(roots=roots), assert_raises(ValueError):
                solve(np.diag(roots))

    def test_transitions_require_one_energy_per_root_pair(self):
        h, dipoles = model()
        energies, kets = np.linalg.eigh(h)
        bras = kets.conj().T
        for levels, left, right in (
            (energies[:, None], bras, kets),
            (energies[:2], bras, kets),
            (energies, bras[:2], kets),
            (energies, bras, kets[:, :2]),
        ):
            shapes = levels.shape, left.shape, right.shape
            with self.subTest(shapes=shapes), assert_raises_regex(ValueError, "energy vector"):
                transitions(levels, left, right, dipoles)

    def test_spectrum_before_and_after_complex_rescaling(self):
        h, dipoles = model()
        reference = lehmann(h, dipoles)
        a, transformed = transform(h, dipoles, S)
        energies, bras, kets = solve(a)
        for scales in (np.ones(3), SCALES):
            with self.subTest(scales=scales):
                left = bras / scales[:, None]
                right = kets * scales
                assert_allclose(left @ right, np.eye(3), rtol=0, atol=ATOL)
                spectrum = transitions(energies, left, right, transformed)
                for actual, expected in zip(spectrum, reference, strict=True):
                    assert_allclose(actual, expected, rtol=0, atol=ATOL)
                weights = spectrum[1]
                assert_allclose(weights.imag, 0, rtol=0, atol=ATOL)
                assert_allclose(weights.sum(axis=1), reference[1].sum(axis=1), rtol=0, atol=ATOL)

    def test_one_sided_square_fails_after_rescaling(self):
        h, dipoles = model()
        _, weights, _ = lehmann(h, dipoles)
        a, transformed = transform(h, dipoles, S)
        _, bras, kets = solve(a)
        forward = (bras[0] / SCALES[0]) @ transformed @ (kets[:, 1:] * SCALES[1:])
        one_sided = abs(forward.T) ** 2
        assert abs(one_sided - weights).max() > 1e-3

    def test_complex_weight_rejected_before_cartesian_sum(self):
        # The two imaginary products cancel in the strength.
        dipoles = np.zeros((3, 2, 2), dtype=complex)
        dipoles[:2, 0, 1] = 1
        dipoles[:2, 1, 0] = [1j, -1j]
        with assert_raises_regex(ValueError, "complex transition"):
            transitions(np.array([0, 1]), np.eye(2), np.eye(2), dipoles)
