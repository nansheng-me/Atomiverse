"""Neutral CC response in the complete one-alpha, one-beta sector."""

import unittest

import numpy as np
import pin
from response import Response
from scipy.linalg import eig

# pin.py, PySCF 2.15.1 / SciPy 1.18.1, gaps and root.derivatives.1e-20.Jv.
GAPS = [1.1350042313145194, 2.258410112892961, 4.146602581050603]
ROOT_JV = [0.7350042313145191, -2.6700084626290383, 0.5204746694111235]


class TestResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h, cls.energies, cls.root = pin.full_ci()

    @staticmethod
    def assert_close(actual, expected, atol=1e-12):
        np.testing.assert_equal(np.isfinite(actual), True)
        np.testing.assert_equal(np.isfinite(expected), True)
        np.testing.assert_allclose(actual, expected, rtol=0, atol=atol, strict=True)

    def test_ground_residual(self):
        self.assert_close(pin.residual(self.h, self.root), np.zeros(3))

    def test_actions(self):
        for t in (self.root, pin.TRIAL):
            response = Response(t)
            actions = {
                "J": response.right(np.eye(3)),
                "JT": response.left(np.eye(3)),
                "Jv": response.right(pin.V),
                "JTw": response.left(pin.W),
            }
            small, large = (pin.derivatives(self.h, t, step) for step in pin.STEPS)
            for key, actual in actions.items():
                with self.subTest(t=t, action=key):
                    self.assert_close(small[key], large[key])
                    self.assert_close(actual, small[key])
                    self.assert_close(actual, large[key])

    def test_adjoint_identity(self):
        for t in (self.root, pin.TRIAL):
            response = Response(t)
            self.assert_close(pin.W @ response.right(pin.V), response.left(pin.W) @ pin.V)

    def test_left_large_finite_direction(self):
        w = np.array([1e308, 1e308, 0.0])
        # At zero amplitudes, Jᵀ (1, 1, 0) = (-A, -A, 2k).
        expected = 1e308 * np.array([-0.5, -0.5, -1.6])
        response = Response(np.zeros(3))
        with np.errstate(over="raise"):
            self.assert_close(response.left(w), expected)
            self.assert_close(response.left(w[:, None]), expected[:, None])

    def test_ground_actions_cancel_before_overflow(self):
        response = Response(self.root)
        reference = pin.derivatives(self.h, self.root, pin.STEPS[0])
        for action, key, direction in (
            (response.left, "JT", [0.5, 0.5, 0.4]),
            (response.right, "J", [0.5, 0.5, -0.25]),
        ):
            # By linearity we can compare in units of the original direction.
            expected = reference[key] @ direction
            large = np.array(direction) * 1e308
            with self.subTest(action=key, shape="vector"), np.errstate(over="raise"):
                self.assert_close(action(large) / 1e308, expected)
            with self.subTest(action=key, shape="batch"), np.errstate(over="raise"):
                batch = np.column_stack((pin.V, large))
                actual = action(batch)
                self.assert_close(actual[:, 0], reference[key] @ pin.V)
                self.assert_close(actual[:, 1] / 1e308, expected)

    def test_actions_preserve_small_direction_components(self):
        response = Response([0.0, -1.25, 1e308])
        u = np.array([1e308, 0.0, 1e-20])
        # J33 vanishes. Only J32 or J31 times 1e-20 contributes to the selected entry.
        for action, direction, index in ((response.left, u, 1), (response.right, u[::-1], 2)):
            with self.subTest(action=action.__name__), np.errstate(all="raise"):
                self.assert_close(action(direction)[index] / 1e288, 1.6)
                self.assert_close(action(direction[:, None])[index, 0] / 1e288, 1.6)

    def test_small_product_survives_exact_cancellation(self):
        response = Response([0.0, 0.0, 1e308])
        # J31 = J32, so opposite singles leave only J33 times the double.
        with np.errstate(all="raise"):
            result = response.right([1e308, -1e308, 1e-100])
            self.assert_close(result[2] / 1e-100, 2.0)

    def test_off_diagonal_coefficients_cancel_before_overflow(self):
        # In units of 1e308 the large entry is 3(0.7) + 1.6(-0.5) = 1.3.
        for t, expected in (
            ([7e307, 0.0, -5e307], [-0.8, 1.3]),
            ([0.0, 7e307, -5e307], [1.3, -0.8]),
        ):
            with self.subTest(t=t), np.errstate(over="raise"):
                response = Response(t)
                self.assert_close(response.left([0.0, 0.0, 1.0])[:2] / 1e308, expected)
                self.assert_close(response.right([1.0, 1.0, 0.0])[2] / 1e308, 0.5)

    def test_scale_uses_wider_amplitude_precision(self):
        z = np.finfo(np.longdouble).max / 4
        response = Response([0.0, 0.0, z])
        # With x = y = 0 only J31 and J32 grow with z.
        with np.errstate(all="raise"):
            self.assert_close(response.right([1.0, 0.0, 0.0]), [-0.5, 0.0, 1.6 * z])
            self.assert_close(response.left([0.0, 0.0, 1.0]), [1.6 * z, 1.6 * z, 2.0])

    def test_single_amplitude_column(self):
        response = Response(pin.TRIAL[:, None])
        reference = pin.derivatives(self.h, pin.TRIAL, pin.STEPS[0])
        self.assert_close(response.right(pin.V), reference["Jv"])
        self.assert_close(response.left(pin.W), reference["JTw"])
        self.assert_close(response.right(np.eye(3)), reference["J"])
        self.assert_close(response.left(np.eye(3)), reference["JT"])

    def test_reject_multiple_amplitude_columns(self):
        with np.testing.assert_raises_regex(ValueError, "amplitudes"):
            Response(np.column_stack((self.root, pin.TRIAL)))

    def test_promote_inputs_before_arithmetic(self):
        a = np.array([100, 100, 0], dtype=np.int8)
        v = np.array([0.0, 0.0, 1.0])
        response = Response((0.0, 0.0, 0.0))
        # k * 200 = -160 and B - A - 2k * 200 = 322 Ha.
        self.assert_close(a @ response.right(v), -160.0)
        self.assert_close(response.left(a[:, None])[:, 0] @ v, -160.0)
        self.assert_close(Response(a).right(v)[2], 322.0)
        self.assert_close(Response(a.astype(float)).right(v)[2], 322.0)
        self.assert_close(response.right(v.astype(np.float32)), [-0.8, -0.8, 2.0])

    def test_boxed_int8_components(self):
        a = np.array([np.int8(100), np.int8(100), np.int8(0)], dtype=object)
        response = Response(np.zeros(3))
        with self.subTest(inputs="amplitudes"):
            self.assert_close(Response(a).right([0, 0, 1])[2], 322.0)
        with self.subTest(inputs="directions"):
            self.assert_close(response.left(a), [-50.0, -50.0, -160.0])
            self.assert_close(response.left(a[:, None]), [[-50.0], [-50.0], [-160.0]])
            self.assert_close(response.right(a), [-50.0, -50.0, 0.0])

    def test_transposed_action_fails_right_pin(self):
        response = Response(self.root)
        self.assert_close(response.right(pin.V), ROOT_JV)
        swapped = response.left(pin.V)
        np.testing.assert_equal(np.isfinite(swapped), True)
        with np.testing.assert_raises(AssertionError):
            self.assert_close(swapped, ROOT_JV)

    def test_neutral_excitation_gaps(self):
        gaps = self.energies[1:] - self.energies[0]
        self.assert_close(gaps, GAPS, 1e-11)
        response = Response(self.root)
        spectra = []
        for action in (response.right, response.left):
            matrix = action(np.eye(3))
            values, vectors = eig(matrix)
            np.testing.assert_equal(values.shape, (3,))
            self.assert_close(values.imag, np.zeros(3))
            vectors /= np.linalg.norm(vectors, axis=0)
            errors = np.linalg.norm(matrix @ vectors - vectors * values, axis=0)
            self.assert_close(errors, np.zeros(3), 1e-11)
            spectrum = np.sort(values.real)
            self.assert_close(spectrum, gaps, 1e-11)
            self.assert_close(spectrum, GAPS, 1e-11)
            spectra.append(spectrum)
        self.assert_close(*spectra, atol=1e-11)
