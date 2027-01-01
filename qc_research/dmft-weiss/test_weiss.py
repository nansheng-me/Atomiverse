"""Full complex Weiss regression for a noncommuting two-orbital self-energy."""

import json
import unittest
from functools import partial
from pathlib import Path

import numpy as np
import pin_weiss as model
from fixtures.dmft.dmft import local_matrix

_assert_close = partial(np.testing.assert_allclose, atol=1e-12, rtol=0, equal_nan=False)


class TestWeiss(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pin = json.loads(Path(__file__).with_name("weiss_pin.json").read_text())
        parts = np.array(cls.pin["weiss_inverse_eV"])
        np.testing.assert_equal(parts.shape, (4, 2, 2, 2))
        cls.expected = parts[..., 0] + 1j * parts[..., 1]
        cls.sigma = sum(
            np.outer(v, v.conj()) / (model.Z[:, None, None] - energy)
            for energy, v in zip(model.POLES, model.V.T, strict=True)
        )
        cls.g, cls.weiss = local_matrix(model.Z, model.HK, model.WEIGHTS, cls.sigma)
        cls.identity = np.broadcast_to(np.eye(2), cls.expected.shape)

    def test_spectral_pin(self):
        np.testing.assert_equal(self.pin["inputs"], model.INPUTS)
        spectral = model.spectral_weiss(model.Z, model.HK, model.POLES, model.V)
        _assert_close(spectral, self.expected)

    def test_noncommuting_inputs(self):
        sigma = self.sigma[0]
        for matrix in (*model.HK, self.g[0]):
            np.testing.assert_array_less(1e-6, np.max(np.abs(matrix @ sigma - sigma @ matrix)))

    def test_inverse_weiss(self):
        for value in (self.g, self.weiss):
            np.testing.assert_equal(value.shape, self.expected.shape)
            np.testing.assert_array_equal(np.isfinite(value), True)
        _assert_close(self.weiss, self.expected)

    def test_two_sided_dyson_identity(self):
        inverse = self.weiss - self.sigma
        for product in (self.g @ inverse, inverse @ self.g):
            _assert_close(product, self.identity)

    def test_reject_reversed_product(self):
        # G W = I + G Σ. Reverse just the product on the right.
        wrong = np.linalg.solve(self.g, self.identity + self.sigma @ self.g)
        np.testing.assert_equal(wrong.shape, self.expected.shape)
        np.testing.assert_array_equal(np.isfinite(wrong), True)
        np.testing.assert_array_less(1e-6, np.max(np.abs(wrong - self.expected)))
        with np.testing.assert_raises(AssertionError):
            _assert_close(wrong, self.expected)
