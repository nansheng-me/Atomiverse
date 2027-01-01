"""CPU checks for rotation invariance and sensitivity to lost tensor entries."""

import unittest
from fractions import Fraction

import numpy as np
from pin import ATOL, SPECTRA, principal_invariants, rotated_cases
from raman import raman_invariants


class TestRamanInvariants(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tensors, cls.pins = rotated_cases()

    def test_rotated_batch(self):
        # Both oblique rotations must mix all three Cartesian pairs.
        mixed = self.tensors[2:, list(SPECTRA).index("mixed")]
        i, j = np.triu_indices(3, 1)
        assert np.all(np.abs(mixed[:, i, j]) > ATOL)
        actual = raman_invariants(self.tensors)
        for result, reference in zip(actual, np.moveaxis(self.pins, -1, 0), strict=True):
            assert result.shape == self.tensors.shape[:-2]
            np.testing.assert_allclose(result, reference, atol=ATOL, rtol=0, equal_nan=False)

    def test_single_tensors(self):
        for index in np.ndindex(self.tensors.shape[:-2]):
            with self.subTest(index=index):
                actual = raman_invariants(self.tensors[index])
                np.testing.assert_allclose(actual, self.pins[index], atol=ATOL, rtol=0, equal_nan=False)

    def test_lost_off_diagonals(self):
        # The second orientation is a pi/4 rotation around z of diag(-2, 0, 2).
        index = (1, list(SPECTRA).index("traceless"))
        tensor = self.tensors[index]
        reference = self.pins[index][2]
        mean, _, full = raman_invariants(tensor)
        np.testing.assert_allclose(full, reference, atol=ATOL, rtol=0, equal_nan=False)

        corrupted_mean, _, corrupted = raman_invariants(np.diag(np.diag(tensor)))
        np.testing.assert_allclose(corrupted_mean, mean, atol=ATOL, rtol=0, equal_nan=False)
        np.testing.assert_allclose(full - corrupted, 3 * tensor[0, 1] ** 2, atol=ATOL, rtol=0, equal_nan=False)
        assert abs(corrupted - reference) > ATOL
        with np.testing.assert_raises(AssertionError):
            np.testing.assert_allclose(corrupted, reference, atol=ATOL, rtol=0, equal_nan=False)

    def test_near_isotropy(self):
        # Eigenvalue gaps 1, 1, 2 give γ² = 3 even with a large common shift.
        shift = 10**9
        tensor = np.diag([shift - 1, shift, shift + 1])
        np.testing.assert_allclose(raman_invariants(tensor), (shift, shift**2, 3), atol=ATOL, rtol=0, equal_nan=False)

        for offset, dtype in ((2**52, np.float64), (2**53, np.int64)):
            values = (offset, offset + 1, offset + 1)
            expected = principal_invariants(values)[2]
            for k in range(3):
                with self.subTest(offset=offset, rotation=k):
                    tensor = np.diag(np.roll(np.array(values, dtype=dtype), k))
                    np.testing.assert_equal(raman_invariants(tensor)[2], expected)

    def test_trace_cancellation(self):
        large = 2**53
        for values, dtype in (((large, 1, -large), np.float64), ((large + 1, 0, -large), np.int64)):
            batch = np.array([np.diag(np.roll(values, k)) for k in range(3)], dtype=dtype)
            mean, square, _ = raman_invariants(batch)
            expected_mean, expected_square, _ = principal_invariants(values)
            np.testing.assert_array_equal(mean, expected_mean)
            np.testing.assert_array_equal(square, expected_square)

    def test_numpy_integer_reference(self):
        expected = (2**32 / 3, 2**64 / 9, float(2**64))
        for dtype in (np.int64, np.uint64):
            values = np.array([2**32, 0, 0], dtype=dtype)
            with self.subTest(dtype=dtype):
                np.testing.assert_equal(principal_invariants(values), expected)
                np.testing.assert_equal(principal_invariants(values.tolist()), expected)

    def test_numpy_fraction_reference(self):
        large = np.int64(2**32)
        for gap, x in ((Fraction(large, 1), 2.0**32), (Fraction(1, large), 2.0**-32)):
            with self.subTest(gap=gap):
                # For (x, 0, 0), the two nonzero principal gaps both equal x.
                expected = (x / 3, x**2 / 9, x**2)
                np.testing.assert_equal(principal_invariants((gap, 0, 0)), expected)

    def test_finite_isotropic_square(self):
        # Rounding the trace first gives a mean of 2**512, whose square overflows.
        b = 2**512
        values = (b, b, b - 2**460)
        expected = principal_invariants(values)
        tensor = np.diag(np.array(values, dtype=float))
        with np.errstate(over="raise"):
            np.testing.assert_equal(raman_invariants(tensor), expected)
            batch = np.stack([tensor, -tensor, np.eye(3)])
            mean, square, gamma2 = raman_invariants(batch)
            np.testing.assert_array_equal(mean, [expected[0], -expected[0], 1])
            np.testing.assert_array_equal(square, [expected[1], expected[1], 1])
            np.testing.assert_array_equal(gamma2, [expected[2], expected[2], 0])

    def test_finite_squared_anisotropy(self):
        # A uniaxial tensor has γ² equal to its squared principal gap.
        gap = 1e154
        np.testing.assert_equal(raman_invariants(np.diag([gap, 0, 0]))[2], gap**2)

    def test_axis_cycle_near_overflow(self):
        x, y = 7.587699178863368e153, 1.0839570255519097e153
        tensor = np.array([[0, x, y], [x, 0, y], [y, y, 0]])
        rotation = np.eye(3)[[2, 0, 1]]
        batch = np.stack([tensor, rotation @ tensor @ rotation.T])
        # For a traceless tensor, γ² is 3/2 times its squared Frobenius norm.
        expected = float(3 * (Fraction(x) ** 2 + 2 * Fraction(y) ** 2))
        with np.errstate(over="raise"):
            np.testing.assert_array_equal(raman_invariants(batch)[2], [expected, expected])

    def test_subnormal_squared_gap(self):
        gap = 2.0**-537
        tensor = np.diag([4 * gap, 3 * gap, 3 * gap])
        expected = np.finfo(np.float64).smallest_subnormal
        np.testing.assert_equal(raman_invariants(tensor)[2], expected)
        batch = np.array([[np.eye(3), tensor], [np.diag([1e154, 0, 0]), np.diag([2, 0, 0])]])
        np.testing.assert_array_equal(raman_invariants(batch)[2], [[0, expected], [1e308, 4]])

    def test_invalid_shapes(self):
        for shape in ((), (3,), (3, 2), (2, 3), (3, 3, 1)):
            with self.subTest(shape=shape), np.testing.assert_raises_regex(ValueError, "shape"):
                raman_invariants(np.zeros(shape))

    def test_invalid_entries(self):
        with np.testing.assert_raises_regex(ValueError, "real"):
            raman_invariants(np.eye(3) * (1 + 1j))
        for value in (np.nan, np.inf, -np.inf):
            batch = np.zeros((2, 3, 3))
            batch[1, 2, 2] = value
            with self.subTest(value=value), np.testing.assert_raises_regex(ValueError, "finite"):
                raman_invariants(batch)

    def test_integer_asymmetry(self):
        for dtype in (np.int64, np.uint64):
            tensor = np.zeros((3, 3), dtype=dtype)
            tensor[0, 1], tensor[1, 0] = 2**53 + 1, 2**53
            with self.subTest(dtype=dtype), np.testing.assert_raises_regex(ValueError, "symmetric"):
                raman_invariants(tensor)

    def test_list_asymmetry(self):
        n = 2**53
        for upper, lower in ((n + 1, n), (n + 1, float(n)), (2**63 + 1, 2**63), (0, 2**63)):
            tensor = [[0.0, upper, 0], [lower, 0, 0], [0, 0, 0]]
            with self.subTest(upper=upper, lower=lower), np.testing.assert_raises_regex(ValueError, "symmetric"):
                raman_invariants(tensor)

    def test_invalid_list_entries(self):
        for value, message in (
            (1j, "real"),
            (True, "real"),
            (np.timedelta64(18, "ns"), "real"),
            (np.inf, "finite"),
            (np.nan, "finite"),
        ):
            with self.subTest(value=value), np.testing.assert_raises_regex(ValueError, message):
                raman_invariants([[value, 0, 0], [0, 0, 0], [0, 0, 0]])

    def test_nested_temporal_arrays(self):
        for dtype in ("timedelta64[ns]", "datetime64[ns]"):
            tensor = np.diag([18, 0, 0]).astype(dtype)
            for data in ([tensor], (np.eye(3), tensor), [list(tensor)]):
                with self.subTest(dtype=dtype, data=data), np.testing.assert_raises_regex(ValueError, "real"):
                    raman_invariants(data)

    def test_list_diagonal_precision(self):
        # Even with integer zeros, mixing signed and unsigned ranges can infer float64.
        for n, zero in ((2**53, 0.0), (2**63, 0.0), (2**63, 0)):
            gaps = (n + 1, n, n)
            cancellation = (n + 1, 0, -n)
            batch = [[[x, 0, 0], [0, y, 0], [0, 0, z]] for x, y, z in (gaps, cancellation)]
            batch[1][1][1] = zero
            mean, square, gamma2 = raman_invariants(batch)
            with self.subTest(offset=n, zero=zero, invariant="gap"):
                np.testing.assert_equal(gamma2[0], principal_invariants(gaps)[2])
            with self.subTest(offset=n, zero=zero, invariant="trace"):
                np.testing.assert_equal((mean[1], square[1]), principal_invariants(cancellation)[:2])

    def test_rounded_symmetry_difference(self):
        tensor = np.zeros((3, 3))
        tensor[0, 1], tensor[1, 0] = ATOL, -1e-28
        assert tensor[0, 1] - tensor[1, 0] == ATOL
        assert Fraction(ATOL) - Fraction(-1e-28) > Fraction(1, 10**12)
        for data in (tensor, tensor.T, tensor.tolist()):
            with self.subTest(kind=type(data)), np.testing.assert_raises_regex(ValueError, "symmetric"):
                raman_invariants(data)

    def test_absolute_symmetry_threshold(self):
        for i, j in ((0, 1), (0, 2), (1, 2)):
            tensor = np.zeros((3, 3))
            tensor[i, j] = ATOL
            np.testing.assert_equal(raman_invariants(tensor)[2], 1.5 * ATOL**2)
            tensor[i, j] = tensor[j, i] = 1
            tensor[i, j] += 2 * ATOL
            with self.subTest(pair=(i, j)), np.testing.assert_raises_regex(ValueError, "symmetric"):
                raman_invariants(tensor)
