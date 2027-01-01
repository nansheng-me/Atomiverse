"""Static singlet TDA dipole weights in a degenerate transition space."""

import unittest

import numpy as np
from fixtures.bse.bse import solve
from pin import reference
from scipy.linalg import dft


def singlet():
    """Screen the rank-one interaction for one occupied and four empty orbitals."""
    y = np.zeros((5, 5))
    y[0, 1:] = y[1:, 0] = 0.25
    return solve([0, 0.5, 0.5, 0.5, 0.5], np.einsum("ij,kl->ijkl", y, y), 1)


def _dipole_weights(basis, dipole):
    return np.abs(basis.conj().T @ dipole) ** 2


def spectrum(energies, weights, omega, eta):
    """Sum dipole-weighted Lorentzians at every half-width and frequency."""
    width = eta[:, None, None]
    return (width / ((omega[:, None] - energies) ** 2 + width**2)) @ weights / np.pi


def check_close(actual, expected, atol=1e-13):
    np.testing.assert_equal(np.isfinite(actual).all(), True)
    np.testing.assert_allclose(actual, expected, atol=atol, rtol=0, equal_nan=False)


class TestDarkSubspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pin = reference()
        cls.omega = np.array(cls.pin["omega_Ha"])
        cls.eta = np.array(cls.pin["hwhm_Ha"])
        cls.d = np.array(cls.pin["dipole_au"])
        cls.dense = np.array(cls.pin["dense_au2_per_Ha"])
        cls.model = singlet()
        cls.poles = cls.model["singlet"][[0, 3]]
        vectors = cls.model["singlet_vectors"]
        cls.low = vectors[:, :3]
        cls.high = vectors[:, 3:]
        cls.upper_weight = _dipole_weights(cls.high, cls.d).item()
        p = cls.low @ cls.low.T
        cls.aligned = np.column_stack(
            (
                p @ cls.d / np.sqrt(0.75),
                np.array([0, 1, -1, 0]) / np.sqrt(2),
                np.array([0, 1, 1, -2]) / np.sqrt(6),
            )
        )
        cls.mixed = cls.aligned @ dft(3, scale="sqrtn")

    def test_singlet(self):
        check_close(self.model["w"][0, 0, 1:, 1:], np.zeros((4, 4)))
        check_close(self.model["h_singlet"], self.pin["hamiltonian_Ha"])
        check_close(self.pin["poles_Ha"], [0.5, 1])
        check_close(self.model["singlet"], np.repeat(self.pin["poles_Ha"], [3, 1]))

    def test_projectors(self):
        identity = np.eye(4)
        q = np.full((4, 4), 0.25)
        p = identity - q
        upper = self.high @ self.high.T
        for basis, expected in ((self.high, q), (self.low, p), (self.aligned, p), (self.mixed, p)):
            rank = basis.shape[1]
            projector = basis @ basis.conj().T
            check_close(basis.conj().T @ basis, np.eye(rank))
            check_close(projector, expected)
            check_close(projector, projector.conj().T)
            check_close(projector @ projector, projector)
            np.testing.assert_equal(np.linalg.matrix_rank(projector, tol=1e-13), rank)
            if rank == 3:
                check_close(projector + upper, identity)
                check_close(projector @ upper, np.zeros((4, 4)))

    def test_weight_redistribution(self):
        check_close(np.linalg.norm(self.mixed.imag), 1.0)
        check_close(_dipole_weights(self.aligned, self.d), [0.75, 0, 0])
        check_close(_dipole_weights(self.mixed, self.d), [0.25] * 3)

    def test_spectra(self):
        check_close(self.omega, np.arange(9, 41) / 32)
        check_close(self.eta, [1 / 32, 1 / 8])
        check_close(self.dense, self.pin["analytic_au2_per_Ha"], 1e-12)
        for name, basis in (("fixture", self.low), ("aligned", self.aligned), ("mixed", self.mixed)):
            with self.subTest(basis=name):
                lower_weight = _dipole_weights(basis, self.d).sum()
                strengths = np.array([lower_weight, self.upper_weight])
                check_close(strengths, self.pin["weights_au2"])
                check_close(strengths.sum(), 1)
                oscillator = (2 / 3) * self.poles * strengths
                check_close(oscillator, self.pin["oscillator_strengths"])
                check_close(oscillator.sum(), 5 / 12)
                actual = spectrum(self.poles, strengths, self.omega, self.eta)
                check_close(actual, self.dense, 1e-12)

    def test_one_mixed_column_loses_weight(self):
        weights = np.array([_dipole_weights(self.mixed[:, 1], self.d), self.upper_weight])
        check_close(1 - weights.sum(), 0.5)
        partial = spectrum(self.poles, weights, self.omega, self.eta)
        peak = np.flatnonzero(self.omega == 0.5).item()
        check_close(self.dense[0, peak] - partial[0, peak], 16 / np.pi, 1e-12)
        np.testing.assert_equal(np.isfinite(partial).all(), True)
        with np.testing.assert_raises(AssertionError):
            check_close(partial, self.dense, 1e-12)
