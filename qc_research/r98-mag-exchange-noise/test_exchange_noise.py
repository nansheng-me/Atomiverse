"""Unit limits and a correlated four-state simulation regression."""

import unittest

import numpy as np
import pin
from exchange_noise import exchange_covariance


class ExchangeCovarianceTest(unittest.TestCase):
    def test_common_shift_cancels(self):
        joint = exchange_covariance(np.full((36, 36), 0.3**2))
        np.testing.assert_allclose(joint, 0, atol=1e-12, rtol=0)

    def test_independent_equal_variance(self):
        variance = 0.2**2
        joint = exchange_covariance(variance * np.eye(36))
        np.testing.assert_allclose(joint[:9, :9], variance / 4 * np.eye(9), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(joint[9:, 9:], variance / 8 * np.eye(3), atol=1e-12, rtol=1e-12)

    def test_singular_correlated_modes(self):
        # Different sign patterns for every pair, with only three latent modes.
        modes = np.random.default_rng(17).normal(size=(3, 36))
        response = pin.fit(modes)
        joint = exchange_covariance(modes.T @ modes)
        np.testing.assert_allclose(joint, response.T @ response, atol=1e-12, rtol=1e-12)

    def test_large_antisymmetric_mode(self):
        # One noise X gives J_yz = X, J_zy = -X and D_x = X.
        mode = np.zeros((9, 4))
        mode[5] = [1, -1, -1, 1]
        mode[7] = -mode[5]
        response = np.zeros(12)
        response[[5, 7, 9]] = [1, -1, 1]
        with np.errstate(over="raise"):
            joint = exchange_covariance(1e308 * np.outer(mode, mode))
        np.testing.assert_array_equal(joint, 1e308 * np.outer(response, response))

    def test_real_object_covariance(self):
        joint = exchange_covariance(np.eye(36, dtype=object))
        np.testing.assert_array_equal(joint.diagonal(), [0.25] * 9 + [0.125] * 3)

    def test_invalid_energy_covariance(self):
        mixed = np.eye(36, dtype=object)
        mixed[0, 1] = np.complex128(0.5j)
        mixed[1, 0] = mixed[0, 1].conjugate()
        structured = np.zeros((36, 36), dtype=[("cov", "c16")])
        structured["cov"] = mixed
        dates = np.full((36, 36), np.datetime64("1970-01-01"))
        dates[0, 0] = np.datetime64("NaT", "D")
        boxed = np.eye(36, dtype=object)
        boxed[0, 0] = dates[0, 0]
        for invalid in (
            np.eye(9),
            np.zeros((4, 324)),
            np.eye(36) * 1j,
            mixed,
            structured,
            dates,
            boxed,
            np.zeros((36, 36), dtype="timedelta64[D]"),
            np.eye(36).astype(str),
            np.full((36, 36), np.nan),
        ):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype), np.testing.assert_raises(ValueError):
                exchange_covariance(invalid)


class CorrelatedNoiseRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        factor = pin.noise_factor()
        cls.energy = factor @ factor.T
        cls.joint = exchange_covariance(cls.energy)
        cls.exact, cls.sample = pin.reference()
        variances = cls.exact.diagonal()
        cls.bound = 6 * np.sqrt((np.outer(variances, variances) + cls.exact**2) / (pin.REPEATS - 1)) + 1e-12

    def test_joint_response(self):
        np.testing.assert_allclose(self.joint, self.exact, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(self.joint, self.joint.T, atol=1e-12, rtol=0)
        assert np.linalg.eigvalsh(self.joint).min() >= -1e-12

    def test_simulated_repeats(self):
        assert (pin.SEED, pin.REPEATS) == (98, 16_384)
        assert np.all(np.abs(self.sample - self.joint) <= self.bound)

    def test_diagonal_only_loses_correlations(self):
        diagonal_only = exchange_covariance(np.diag(self.energy.diagonal()))
        # Cov(J_yz, J_zy) and Cov(D_x, D_y) from the standalone fit.
        for i, j, expected in ((5, 7, -0.140625), (9, 10, 0.046875)):
            with self.subTest(i=i, j=j):
                assert abs(self.exact[i, j] - expected) <= 1e-12
                assert abs(self.sample[i, j] - diagonal_only[i, j]) > self.bound[i, j]

    def test_reversed_dmi_sign_fails_cross_block(self):
        # The D-D block alone cannot distinguish D from -D.
        assert abs(self.exact[5, 9] - 0.145625) <= 1e-12
        reversed_cross = -self.joint[:9, 9:]
        assert not np.allclose(reversed_cross, self.exact[:9, 9:], atol=1e-12, rtol=1e-12)
