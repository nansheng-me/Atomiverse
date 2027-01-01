"""Analytic CAS(2,1) checks for the orbital stability diagnostic."""

import unittest

import numpy as np
from curvature import diagnose
from pin import cases, stationary_derivatives

HADAMARD_FRAME = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2


def check_curvature(actual, expected):
    """Compare finite curvatures in Ha/rad², including the diagonal-only control."""
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11, equal_nan=False)


class TestCurvature(unittest.TestCase):
    def test_stationary_spectra_and_directions(self):
        for case in cases():
            with self.subTest(point=case["diagnosis"], rotated=case["rotated"]):
                frame = np.array(case["frame"], dtype=float)
                original = frame.copy()
                result = diagnose(np.diag(case["energies"]), frame)
                np.testing.assert_array_equal(frame, original)
                assert result.diagnosis == case["diagnosis"]
                assert np.isfinite(result.slopes).all()
                np.testing.assert_allclose(result.slopes, case["slopes"], rtol=0, atol=1e-12, equal_nan=False)
                check_curvature(result.spectrum, case["spectrum"])
                directions = np.array(case["directions"])
                check_curvature(np.einsum("ki,ij,kj->k", directions, result.hessian, directions), case["curvatures"])

    def test_dense_reference_matches_scalar_gaps(self):
        for case in cases():
            with self.subTest(point=case["diagnosis"], rotated=case["rotated"]):
                slopes, hessian, spectrum = stationary_derivatives(np.diag(case["energies"]), np.array(case["frame"]))
                np.testing.assert_allclose(slopes, case["slopes"], rtol=0, atol=1e-12)
                check_curvature(spectrum, case["spectrum"])
                for d, expected in zip(case["directions"], case["curvatures"], strict=True):
                    check_curvature(d @ hessian @ d, expected)

    def test_dense_reference_rejects_nonstationary_integer_input(self):
        # The slope 4 * 64 = 256 would wrap to zero in int8.
        for dtype in (np.int8, float):
            with self.subTest(dtype=dtype), np.testing.assert_raises_regex(ValueError, "stationary occupied orbital"):
                stationary_derivatives(np.array([[0, 64], [64, 0]], dtype=dtype), np.eye(2, dtype=dtype))

    def test_dense_reference_rejects_shifted_nonstationary_orbitals(self):
        # In this frame the slope is 2(h_00 - h_11), independent of the common shift.
        frame = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        for a, i, j in ((100.0, 2, 38), (4096.0, 11, 12)):
            unit = np.spacing(a)
            for shift in (0, a):
                with self.subTest(a=a, shift=shift):
                    h = np.array([[i * unit, -a / 2], [-a / 2, j * unit]]) + shift * np.eye(2)
                    assert abs(2 * (h[0, 0] - h[1, 1])) > 1e-12
                    with np.testing.assert_raises_regex(ValueError, "stationary occupied orbital"):
                        stationary_derivatives(h, frame)

    def test_dense_reference_requires_finite_real_inputs(self):
        for invalid in (np.diag([0, "a"]), np.diag([0, np.nan]), np.diag([0, np.inf]), np.diag([0, 1j])):
            with self.subTest(h=invalid), np.testing.assert_raises(ValueError):
                stationary_derivatives(invalid, np.eye(2))
            with self.subTest(frame=invalid), np.testing.assert_raises(ValueError):
                stationary_derivatives(np.eye(2), invalid)

    def test_dense_reference_checks_all_external_axes(self):
        # Dropping the last column hides the only nonzero slope, 4 Ha/rad.
        h = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 2]])
        with np.testing.assert_raises_regex(ValueError, "stationary occupied orbital"):
            stationary_derivatives(h, np.eye(3))
        with np.testing.assert_raises_regex(ValueError, "square"):
            stationary_derivatives(h, np.eye(3)[:, :2])
        with np.testing.assert_raises_regex(ValueError, "orthonormal"):
            stationary_derivatives(h, np.eye(3)[:, [0, 1, 1]])

    def test_dense_reference_checks_symmetry_before_stationarity(self):
        # E'(0) = 2(h_01 + h_10) = 1.8e-12 Ha/rad in all three representations.
        h = np.array([[0, 9e-13], [0, 1]])
        for matrix in (h, h.T, (h + h.T) / 2):
            with self.subTest(h=matrix), np.testing.assert_raises_regex(ValueError, "stationary occupied orbital"):
                stationary_derivatives(matrix, np.eye(2))
        with np.testing.assert_raises_regex(ValueError, "symmetric"):
            stationary_derivatives([[0, 2e-12], [0, 1]], np.eye(2))

    def test_dense_reference_uses_symmetric_part_for_gaps(self):
        # The two external eigenvalues are ±(h_12 + h_21)/2.
        h = np.zeros((3, 3))
        h[1, 2] = 9e-13
        for matrix in (h, h.T):
            with self.subTest(h=matrix):
                _, hessian, gaps = stationary_derivatives(matrix, np.eye(3))
                np.testing.assert_allclose(hessian, [[0, 1.8e-12], [1.8e-12, 0]], rtol=0, atol=1e-15)
                np.testing.assert_allclose(gaps, [-1.8e-12, 1.8e-12], rtol=0, atol=1e-15)

    def test_positive_diagonal_hides_saddle(self):
        case = next(p for p in cases() if p["rotated"] and p["diagnosis"] == "saddle")
        result = diagnose(np.diag(case["energies"]), case["frame"])
        diagonal_only = np.sort(result.hessian.diagonal())
        assert np.all(diagonal_only > 0)
        assert result.spectrum[0] < 0 < result.spectrum[1]
        check_curvature(result.spectrum, case["spectrum"])
        with np.testing.assert_raises(AssertionError):
            check_curvature(diagonal_only, case["spectrum"])

    def test_shifted_saddle_in_rotated_frame(self):
        # The occupied antisymmetric combination has energy -1 before the shift.
        s = 1 / np.sqrt(2)
        frame = [[s, s, 0], [-s, s, 0], [0, 0, 1]]
        for shift in (0, 2**22):
            with self.subTest(shift=shift):
                h = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -2]]) + shift * np.eye(3)
                original = h.copy()
                result = diagnose(h, frame)
                np.testing.assert_array_equal(h, original)
                np.testing.assert_allclose(result.slopes, [0, 0], rtol=0, atol=1e-12)
                check_curvature(result.spectrum, [-4, 8])
                assert result.diagnosis == "saddle"

    def test_scaled_two_orbital_minimum(self):
        # The symmetric and antisymmetric orbitals have energies 7s and 21s.
        frame = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        for scale in (1, 2**22):
            with self.subTest(scale=scale):
                h = scale * np.array([[14, -7], [-7, 14]])
                result = diagnose(h, frame)
                np.testing.assert_allclose(result.slopes, [0], rtol=0, atol=1e-12)
                check_curvature(result.spectrum, [56 * scale])
                assert result.diagnosis == "minimum"
                slopes, hessian, gaps = stationary_derivatives(h, frame)
                np.testing.assert_allclose(slopes, [0], rtol=0, atol=1e-12)
                check_curvature(hessian, [[56 * scale]])
                check_curvature(gaps, [56 * scale])

    def test_scaled_minimum_with_unequal_occupied_coefficients(self):
        # (1, 5) and (5, -1) have eigenvalues -13 and 13 + 26e before scaling.
        frame = np.array([[1, 5], [5, -1]]) / np.sqrt(26)
        e = 2.0**-49
        for scale in (1, 2**22):
            with self.subTest(scale=scale):
                h = scale * np.array([[12 + 25 * e, -5 - 5 * e], [-5 - 5 * e, -12 + e]])
                result = diagnose(h, frame)
                np.testing.assert_allclose(result.slopes, [0], rtol=0, atol=1e-12)
                check_curvature(result.spectrum, [104 * (1 + e) * scale])
                assert result.diagnosis == "minimum"

    def test_small_slope_survives_large_off_diagonal_coupling(self):
        # The off-diagonal terms cancel in 4 vᵀhc, leaving -2 h_11.
        frame = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        for scale in (1, 2**22):
            with self.subTest(scale=scale):
                result = diagnose([[0.0, -scale], [-scale, 2.0**-32]], frame)
                np.testing.assert_allclose(result.slopes, [-(2.0**-31)], rtol=0, atol=1e-12)
                check_curvature(result.spectrum, [8 * scale])
                assert result.diagnosis == "nonstationary"

    def test_centered_integer_slope_matches_float(self):
        # The off-diagonal terms cancel, even when the shifted h_11 is 2**53 + 1.
        frame = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        for dtype in (np.float64, np.int64):
            with self.subTest(dtype=dtype):
                h = np.array([[0, -(2**53)], [-(2**53), 1]], dtype=dtype)
                result = diagnose(h, frame)
                np.testing.assert_allclose(result.slopes, [-2], rtol=0, atol=1e-12)
                assert result.diagnosis == "nonstationary"

    def test_tiny_longdouble_occupied_energy(self):
        limits = np.finfo(np.longdouble)
        frame = np.eye(3)
        for energy in (limits.tiny, limits.smallest_subnormal):
            with self.subTest(energy=energy):
                h = np.diag([energy, -1, 1])
                slopes, hessian, gaps = stationary_derivatives(h, frame)
                result = diagnose(h, frame)
                np.testing.assert_array_equal(result.slopes, slopes)
                check_curvature(result.hessian, hessian)
                check_curvature(result.spectrum, gaps)
                assert result.diagnosis == "saddle"

    def test_longdouble_shift_preserves_saddle(self):
        # Four times the positive gap is 2**-12, above the soft-mode threshold.
        for shift in (0, 2**40):
            with self.subTest(shift=shift):
                h = np.diag(shift + np.array([0, -1, 2.0**-14], dtype=np.longdouble))
                result = diagnose(h, np.eye(3))
                check_curvature(result.spectrum, [-4, 2.0**-12])
                assert result.diagnosis == "saddle"
                _, _, gaps = stationary_derivatives(h, np.eye(3))
                check_curvature(gaps, [-4, 2.0**-12])

    def test_longdouble_shift_preserves_rotated_slope(self):
        frame = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        for shift in (0, 2**22):
            with self.subTest(shift=shift):
                h = np.array([[0, -1], [-1, 2.0**-32]], dtype=np.longdouble) + shift * np.eye(2, dtype=np.longdouble)
                result = diagnose(h, frame)
                np.testing.assert_allclose(result.slopes, [-(2.0**-31)], rtol=0, atol=1e-12)
                assert result.diagnosis == "nonstationary"
                with np.testing.assert_raises_regex(ValueError, "stationary occupied orbital"):
                    stationary_derivatives(h, frame)

    def test_integer_gaps_before_rounding(self):
        for shift, dtype in ((0, np.int64), (2**53, np.int64), (2**64 - 2, np.uint64)):
            with self.subTest(shift=shift):
                h = np.diag(np.array([shift, shift - 1, shift + 1], dtype=dtype))
                result = diagnose(h, np.eye(3))
                np.testing.assert_allclose(result.slopes, [0, 0], rtol=0, atol=1e-12)
                check_curvature(result.spectrum, [-4, 4])
                assert result.diagnosis == "saddle"

    def test_python_integer_gaps_across_signed_boundary(self):
        # Mixed signed and unsigned ranges can trigger float inference.
        shift = 2**63
        h = [[shift, 0, 0], [0, shift - 1, 0], [0, 0, shift + 1]]
        result = diagnose(h, np.eye(3))
        np.testing.assert_allclose(result.slopes, [0, 0], rtol=0, atol=1e-12)
        check_curvature(result.spectrum, [-4, 4])
        assert result.diagnosis == "saddle"
        _, _, gaps = stationary_derivatives(h, np.eye(3))
        check_curvature(gaps, [-4, 4])

    def test_integer_gaps_with_fractional_coupling(self):
        # The external eigenvalues relative to the occupied orbital are 1 ± 0.25 Ha.
        frame = np.eye(3)
        for shift in (0, 2**54):
            with self.subTest(shift=shift):
                h = [[shift, 0, 0], [0, shift + 1, 0.25], [0, 0.25, shift + 1]]
                result = diagnose(h, frame)
                _, hessian, gaps = stationary_derivatives(h, frame)
                check_curvature(result.spectrum, [3, 5])
                check_curvature(result.spectrum, gaps)
                check_curvature(result.hessian, hessian)
                assert result.diagnosis == "minimum"

    def test_delocalized_occupied_gap(self):
        # L(4I - 11ᵀ) annihilates the uniform orbital. Its three orthogonal
        # partners have energy 4L and the isolated fifth orbital has energy 1.
        scale = 2**53
        frame = np.eye(5)
        frame[:4, :4] = HADAMARD_FRAME
        h = np.zeros((5, 5), dtype=np.int64)
        h[:4, :4] = scale * (4 * np.eye(4, dtype=np.int64) - 1)
        h[4, 4] = 1
        for shift, dtype in ((0, float), (0, np.int64), (-4 * scale, np.int64), (2**60, np.int64)):
            with self.subTest(shift=shift, dtype=dtype):
                result = diagnose(h + shift * np.eye(5, dtype=dtype), frame)
                np.testing.assert_allclose(result.slopes, np.zeros(4), rtol=0, atol=1e-12)
                check_curvature(result.spectrum, [4, 16 * scale, 16 * scale, 16 * scale])
                assert result.diagnosis == "minimum"

    def test_external_rotation_preserves_stationary_minimum(self):
        # Every row sums to 2**22 Ha. The uniform orbital has gaps (4, 4, 6) times that energy.
        h = 2**22 * np.array([[5, -2, -1, -1], [-2, 5, -1, -1], [-1, -1, 4, -1], [-1, -1, -1, 4]])
        for rotation in (np.eye(2), np.array([[0.6, -0.8], [0.8, 0.6]])):
            with self.subTest(rotation=rotation):
                frame = HADAMARD_FRAME.copy()
                frame[:, 1:3] = frame[:, 1:3] @ rotation
                result = diagnose(h, frame)
                np.testing.assert_allclose(result.slopes, np.zeros(3), rtol=0, atol=1e-12)
                assert result.diagnosis == "minimum"

    def test_distant_first_level_does_not_erase_occupied_gap(self):
        result = diagnose(np.diag([2**54, 0, 1]), np.eye(3)[:, [1, 0, 2]])
        check_curvature(result.spectrum, [4, 2**56])
        assert result.diagnosis == "minimum"

    def test_gap_exceeding_signed_integer_range(self):
        limits = np.iinfo(np.int64)
        result = diagnose(np.diag([limits.min, limits.max]), np.eye(2))
        check_curvature(result.spectrum, [float(4 * (limits.max - limits.min))])
        assert result.diagnosis == "minimum"

    def test_small_coupling_survives_large_diagonal_curvatures(self):
        # In the eigenframe of the occupied orbital, H_12 = 4 h_12.
        h = np.diag([0.0, 65536.0, 65536.0])
        h[1, 2] = h[2, 1] = 2.0**-38
        result = diagnose(h, np.eye(3))
        check_curvature(result.hessian[0, 1], 2.0**-36)

    def test_dense_hamiltonian_in_a_four_orbital_frame(self):
        # The uniform orbital has energy zero. In its complement the
        # Hamiltonian is I - 11ᵀ, with eigenvalues -2, 1, 1.
        h = np.array([[-3, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]]) / 2
        result = diagnose(h, HADAMARD_FRAME)
        check_curvature(result.hessian, 4 * (np.eye(3) - np.ones((3, 3))))
        check_curvature(result.spectrum, [-8, 4, 4])
        assert result.diagnosis == "saddle"

    def test_tilted_orbital_is_not_a_minimum(self):
        # c=(4,3)/5, u=(-3,4)/5 give 4 uᵀhc=48/25 and 4 (uᵀhu-cᵀhc)=28/25.
        frame = np.array([[4, -3], [3, 4]]) / 5
        result = diagnose(np.diag([-2, -1]), frame)
        np.testing.assert_allclose(result.slopes, [48 / 25], rtol=0, atol=1e-12)
        check_curvature(result.spectrum, [28 / 25])
        assert result.diagnosis == "nonstationary"
        with np.testing.assert_raises(ValueError):
            stationary_derivatives(np.diag([-2, -1]), frame)

    def test_gradient_threshold_uses_norm(self):
        h = np.diag([0.0, 1.0, 2.0])
        h[0, 1] = h[1, 0] = 2.5e-11
        assert diagnose(h, np.eye(3)).diagnosis == "minimum"
        h[0, 1:] = h[1:, 0] = 2e-11
        assert diagnose(h, np.eye(3)).diagnosis == "nonstationary"

    def test_slope_uses_symmetric_part_within_input_tolerance(self):
        # E'(0) = 2(h_01 + h_10) for either ordering of the accepted roundoff.
        h = np.array([[0, 2.55e-11], [2.46e-11, 1]])
        for matrix in (h, h.T):
            result = diagnose(matrix, np.eye(2))
            np.testing.assert_allclose(result.slopes, [1.002e-10], rtol=0, atol=1e-12)
            assert result.diagnosis == "nonstationary"

    def test_half_spacing_contributions_to_stationarity(self):
        # In 2 Vᵀ(h + hᵀ)c the two changed couplings contribute -unit * (1, 1, 0).
        unit = np.spacing(4096.0)
        for k in (0, 63):
            h = np.full((4, 4), -4096.0)
            np.fill_diagonal(h, 8192.0)
            h[0, 1:3] -= unit
            h[0, 0] -= k * unit
            for matrix in (h, h.T):
                with self.subTest(k=k, transposed=matrix is not h):
                    with np.testing.assert_raises_regex(ValueError, "stationary occupied orbital"):
                        stationary_derivatives(matrix, HADAMARD_FRAME)
                    result = diagnose(matrix, HADAMARD_FRAME)
                    np.testing.assert_array_equal(result.slopes, -unit * np.array([k + 1, k + 1, k]))
                    assert result.diagnosis == ("nonstationary" if k else "minimum")

    def test_soft_modes_cannot_establish_a_sign(self):
        for gap in (-2.5e-5, 0, 2.5e-5):
            with self.subTest(gap=gap):
                result = diagnose(np.diag([0, gap, 1]), np.eye(3))
                check_curvature(result.spectrum, [4 * gap, 4])
                assert result.diagnosis == "soft"

    def test_no_external_orbital(self):
        result = diagnose([[-2]], [[1]])
        assert result.diagnosis == "no rotations"
        assert result.slopes.shape == result.spectrum.shape == (0,)
        assert result.hessian.shape == (0, 0)

    def test_reject_invalid_inputs(self):
        identity = np.eye(2)
        for invalid in (
            [],
            np.empty((0, 0)),
            np.ones((2, 1)),
            np.eye(3),
            identity.astype(complex),
            [[0, 2**53], [2**53 + 1, 0]],
            [[0, 2**63], [2**63 - 1, 0]],
            [[None, 0], [0, None]],
            [[True, False], [False, True]],
            np.diag([1, np.inf]),
            np.diag([1, np.nan]),
        ):
            with self.subTest(invalid=invalid), np.testing.assert_raises(ValueError):
                diagnose(invalid, identity)
            with self.subTest(frame=invalid), np.testing.assert_raises(ValueError):
                diagnose(identity, invalid)

    def test_absolute_matrix_tolerances(self):
        with np.testing.assert_raises(ValueError):
            diagnose([[0, 1], [1 + 2e-12, 0]], np.eye(2))
        with np.testing.assert_raises(ValueError):
            diagnose(np.eye(2), np.diag([1, 1 + 2e-12]))
