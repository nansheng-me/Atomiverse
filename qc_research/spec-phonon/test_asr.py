"""Unit checks and three-atom acoustic sum rule regression."""

import unittest

import numpy as np
from asr import project_asr
from pin_asr import ATOL, dense_reference, spring_case


def assert_translations(matrix):
    translations = np.tile(np.eye(3), (matrix.shape[0] // 3, 1))
    np.testing.assert_allclose(matrix @ translations, 0, atol=ATOL, rtol=0)
    np.testing.assert_allclose(translations.T @ matrix, 0, atol=ATOL, rtol=0)


class TestProjectAsr(unittest.TestCase):
    def test_spring_regression(self):
        phi, exact = spring_case()
        reference = dense_reference(phi)
        np.testing.assert_allclose(reference, exact, atol=ATOL, rtol=0)
        projected = project_asr(phi)
        np.testing.assert_allclose(projected, reference, atol=ATOL, rtol=0)
        np.testing.assert_allclose(projected, exact, atol=ATOL, rtol=0)
        assert_translations(projected)

    def test_scalar_row_sums_miss_translation_defect(self):
        phi, _ = spring_case()
        np.testing.assert_allclose(phi.sum(axis=1), 0, atol=ATOL, rtol=0)
        assert np.max(np.abs(phi @ np.tile(np.eye(3), (3, 1)))) > 1e-3
        with np.testing.assert_raises(AssertionError):
            assert_translations(phi)

    def test_preserves_balanced_springs(self):
        _, exact = spring_case()
        np.testing.assert_allclose(project_asr(exact), exact, atol=ATOL, rtol=0)

    def test_symmetric_and_idempotent(self):
        raw = np.random.default_rng(93).standard_normal((15, 15))
        phi = raw + raw.T
        projected = project_asr(phi)
        np.testing.assert_allclose(projected, dense_reference(phi), atol=ATOL, rtol=0)
        np.testing.assert_array_equal(projected, projected.T)
        np.testing.assert_allclose(project_asr(projected), projected, atol=ATOL, rtol=0)
        assert_translations(projected)

    def test_owns_float64_output(self):
        phi = np.asfortranarray(spring_case()[0], dtype=np.float32)
        original = phi.copy()
        projected = project_asr(phi)
        assert projected.dtype == np.float64
        assert not np.shares_memory(projected, phi)
        np.testing.assert_array_equal(phi, original)
        np.testing.assert_allclose(projected, dense_reference(original), atol=ATOL, rtol=0)

    def test_single_atom_has_only_translations(self):
        np.testing.assert_array_equal(project_asr(np.eye(3) + 1), np.zeros((3, 3)))

    def test_large_uniform_translation(self):
        np.testing.assert_array_equal(project_asr(np.full((6, 6), 1e308)), np.zeros((6, 6)))

    def test_projected_float64_limit(self):
        a, b, c = 2**54, -14 * 2**51, -9
        matrix = np.array([[a, b, b], [b, c, c], [b, c, c]], dtype=float)
        limit = np.finfo(float).max
        # Centering leaves only the contrast (2, -1, -1), with this exact peak.
        assert 4 * (a - 2 * b + c) * 2**969 == 9 * int(limit)
        contrast = np.array([1, -0.5, -0.5])
        expected = np.kron(limit * np.outer(contrast, contrast), np.eye(3))
        for sign in (1, -1):
            with self.subTest(sign=sign):
                phi = np.kron(np.ldexp(sign * matrix, 969), np.eye(3))
                np.testing.assert_array_equal(project_asr(phi), sign * expected)

        # Increasing c by one puts the peak less than half an ulp beyond the limit.
        matrix[1:, 1:] += 1
        with np.testing.assert_raises(FloatingPointError):
            project_asr(np.kron(np.ldexp(matrix, 969), np.eye(3)))

    def test_invalid_matrix(self):
        for phi in ([], np.empty((0, 0)), np.ones((3, 6)), np.eye(4), np.triu(np.ones((3, 3)))):
            with self.subTest(shape=np.shape(phi)), np.testing.assert_raises(ValueError):
                project_asr(phi)

    def test_nonfinite(self):
        for value in (np.nan, np.inf, -np.inf):
            with self.subTest(value=value), np.testing.assert_raises(ValueError):
                project_asr(np.full((3, 3), value))

    def test_nonreal_dtype(self):
        for dtype in (complex, str, bool, object):
            with self.subTest(dtype=dtype), np.testing.assert_raises(TypeError):
                project_asr(np.eye(3, dtype=dtype))
