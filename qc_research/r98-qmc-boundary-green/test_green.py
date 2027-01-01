"""Compare open-chain hopping with the exact imaginary-time propagator."""

import unittest
from functools import partial

import numpy as np
from pin import spectral_pin
from scipy.linalg import expm

# Endpoints hop inward at rate 2. Each outward hop has rate 1/2.
_Q = np.array([[-2, 2, 0], [0.5, -1, 0.5], [0, 2, -2]], dtype=np.float64)
_PSI = np.array([1.0, 2.0, 1.0])


def _transition(q):
    # Compose half steps to avoid negative subnormal tails on long chains.
    half = expm((np.log(2.0) / 2) * q)
    return half @ half


def cpu_green():
    """Return K, row transitions G, equilibrium weights and flux for the open chain."""
    g = _transition(_Q)
    pi = _PSI**2 / (_PSI @ _PSI)
    k = _PSI[:, None] * g / _PSI
    return {"K": k, "G": g, "pi": pi, "F": pi[:, None] * g}


assert_close = partial(np.testing.assert_allclose, rtol=0, atol=1e-13, equal_nan=False, strict=True)


def _assert_finite_nonnegative(value):
    np.testing.assert_array_equal(np.isfinite(value), True)
    np.testing.assert_array_equal(value >= 0, True)


def _stationary_flux(g, pi):
    _assert_finite_nonnegative(g)
    assert_close(g.sum(axis=1), np.ones_like(pi))
    assert_close(pi @ g, pi)
    return pi[:, None] * g


class TestBoundaryGreen(unittest.TestCase):
    def test_spectral_reference(self):
        reference = spectral_pin()
        actual = cpu_green()
        for key in ("K", "G", "pi", "F"):
            with self.subTest(observable=key):
                value = actual[key]
                _assert_finite_nonnegative(value)
                assert_close(value, np.asarray(reference[key], dtype=np.float64))

    def test_long_chain_transition_tails(self):
        # Unit hopping between interior sites, with the same endpoint rates.
        q = np.eye(256, k=1) + np.eye(256, k=-1)
        q[0, 1] = q[-1, -2] = 2
        q[1, 0] = q[-2, -1] = 0.5
        np.fill_diagonal(q, -q.sum(axis=1))
        g = _transition(q)
        _assert_finite_nonnegative(g)
        assert_close(g.sum(axis=1), np.ones(len(q)))

    def test_equilibrium(self):
        actual = cpu_green()
        flux = actual["F"]
        assert_close(flux, _stationary_flux(actual["G"], actual["pi"]))
        assert_close(flux, flux.T)

    def test_stationary_cycle_breaks_detailed_balance(self):
        actual = cpu_green()
        pi = actual["pi"]
        # A circulation 0 -> 1 -> 2 -> 0 leaves both flux marginals unchanged.
        cycle = np.array([[0, 1, -1], [-1, 0, 1], [1, -1, 0]])
        g = (actual["F"] + cycle / 1024) / pi[:, None]
        np.testing.assert_array_less(0, g)
        flux = _stationary_flux(g, pi)
        np.testing.assert_raises(AssertionError, assert_close, flux, flux.T)
        assert_close(np.max(np.abs(flux - flux.T)), 1 / 512)
