"""Full static screened interaction from direct RPA modes, in Hartree."""

import sys
import unittest
from unittest.mock import patch

import numpy as np
import pin

with patch.object(sys, "path", [str(pin.FIXTURES / "gw"), *sys.path]):
    from gw import modes


def static_w(eps, nocc, eri):
    """Reconstruct W(0) including the bare term for real, closed-shell Γ inputs."""
    _, omega, xy = modes(eps, eri, nocc)
    # Column ia has the same virtual-fast order as the rows of X+Y.
    panel = np.ascontiguousarray(eri[:, :, :nocc, nocc:]).reshape(eps.size**2, -1)
    factors = panel @ xy
    factors *= 2 / np.sqrt(omega)
    correction = (factors @ factors.T).reshape(eri.shape)
    return np.subtract(eri, correction, out=correction)


def check_tensor(actual, expected, atol):
    np.testing.assert_equal(np.shape(actual), np.shape(expected))
    for tensor in (actual, expected):
        np.testing.assert_array_equal(np.isfinite(tensor), True)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=False)


def check_case(inputs, pins, atol):
    eps, nocc, _ = inputs
    reference = pin.screen(*inputs)
    np.testing.assert_equal(reference.shape, (eps.size,) * 4)
    actual = static_w(*inputs)
    check_tensor(actual, reference, atol)
    # pin.py, Python 3.12.3 / NumPy 2.6.0, fixtures at 204de87039f5.
    for w in (actual, reference):
        check_tensor((w[0, 0, 1, 1], w[0, nocc, 0, nocc]), pins, atol)
    return actual, reference


class TestStaticW(unittest.TestCase):
    def test_rank_one(self):
        inputs = pin.rank_one()
        pins = (0.05555555555555555, 0.00925925925925926)
        # W = c V, with c = 1 / (1 + 4 y_01^2 / gap).
        analytic = inputs[2] / (1 + 4 * 0.1**2 / 0.5)
        for w in check_case(inputs, pins, pin.MODEL_ATOL):
            check_tensor(w, analytic, pin.MODEL_ATOL)

    def test_coupled(self):
        check_case(pin.coupled(), (0.011403724655257122, 0.01908313504155375), pin.MODEL_ATOL)

    def test_silicon(self):
        check_case(pin.silicon(), (0.015312963712548148, 0.016311353893642237), pin.SI_ATOL)

    def test_reject_half_residue(self):
        eps, nocc, eri = pin.coupled()
        reference = pin.screen(eps, nocc, eri)
        # Drop half the spectral correction while retaining the full bare term.
        bad = (eri + static_w(eps, nocc, eri)) / 2
        np.testing.assert_array_less(1e-8, np.max(np.abs(bad - reference)))
        with np.testing.assert_raises(AssertionError):
            check_tensor(bad, reference, pin.MODEL_ATOL)
