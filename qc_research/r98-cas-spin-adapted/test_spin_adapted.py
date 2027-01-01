"""CAS(2,2) projector identities and Hubbard dimer regression, with ℏ = 1."""

import unittest
from fractions import Fraction
from functools import partial

import numpy as np
from pin import reference
from spin_adapted import hubbard, project

close = partial(np.testing.assert_allclose, rtol=0, atol=1e-12)


class SpinAdaptedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pin = reference()
        cls.q = np.array(cls.pin["Q"])
        cls.h = hubbard(0.5, 1.5)
        # project treats the last axis as a vector. Stack the images as columns.
        cls.singlet, cls.triplet = (rows.T for rows in project(np.eye(6)))

    def test_hubbard(self):
        close(self.h, self.pin["H"])
        close(self.h, self.h.T)

    def test_unsigned_hopping(self):
        h = hubbard(np.array(1, dtype=np.uint8), 1.5)
        np.testing.assert_equal(h[1, 2], -1.0)
        np.testing.assert_array_equal(h, hubbard(1, 1.5))

    def test_real_scalar_hopping(self):
        for t in (Fraction(1, 2), 10**20):
            with self.subTest(t=t):
                h = hubbard(t, 1.5)
                np.testing.assert_equal(h[1, 2], -float(t))
                np.testing.assert_array_equal(h, hubbard(float(t), 1.5))

    def test_complex_hopping_rejected(self):
        with np.testing.assert_raises(TypeError):
            hubbard(np.complex128(1j), 1.5)

    def test_pure_states_at_float64_limits(self):
        for x in (1e308, np.finfo(np.float64).max, np.finfo(np.float64).smallest_subnormal):
            with self.subTest(coefficient=x), np.errstate(over="raise"):
                states = np.array([[0, x, 0, 0, 0, 0], [0, 0, x, x, 0, 0], [0, 0, x, -x, 0, 0]])
                singlet, triplet = project(states)
                np.testing.assert_array_equal(singlet[:2], states[:2])
                np.testing.assert_array_equal(triplet[:2], 0)
                np.testing.assert_array_equal(singlet[2], 0)
                np.testing.assert_array_equal(triplet[2], states[2])

    def test_spectral_projectors(self):
        close(self.q, self.q.T)
        close(np.linalg.eigvalsh(self.q), [0, 0, 0, 2, 2, 2])
        for spin, (name, p) in enumerate([("singlet", self.singlet), ("triplet", self.triplet)]):
            with self.subTest(sector=name):
                close(p, self.pin[name]["projector"])
                close(p, p.T)
                close(p @ p, p)
                np.testing.assert_equal(np.linalg.matrix_rank(p, tol=1e-12), 3)
                close(self.q @ p, spin * (spin + 1) * p)
        close(self.singlet @ self.triplet, 0)
        close(self.triplet @ self.singlet, 0)
        close(self.singlet + self.triplet, np.eye(6))

    def test_batched_projection(self):
        # A strided batch with all six determinants populated.
        states = np.arange(1, 73).reshape(2, 3, 12)[..., ::2]
        for name, part in zip(("singlet", "triplet"), project(states), strict=True):
            np.testing.assert_equal(part.dtype, np.float64)
            close(part, states @ np.array(self.pin[name]["projector"]).T)

    def test_invalid_coefficients(self):
        for invalid in (1.0, np.zeros((6, 1)), np.ones(6) * 1j):
            with np.testing.assert_raises(ValueError):
                project(invalid)

    def test_sector_energies(self):
        # The odd double occupancy has E=U. The even pair couples with -2t.
        for name, p, expected in [
            ("singlet", self.singlet, [-0.5, 1.5, 2.0]),
            ("triplet", self.triplet, [0.0, 0.0, 0.0]),
        ]:
            with self.subTest(sector=name):
                values, vectors = np.linalg.eigh(p)
                basis = vectors[:, values > 0.5]
                energies = np.linalg.eigvalsh(basis.T @ self.h @ basis)
                close(energies, expected)
                close(energies, self.pin[name]["energies"])

    def test_remove_spin_contamination(self):
        state = np.eye(6)[2]  # |01>
        mean = state @ self.q @ state
        variance = state @ self.q @ self.q @ state - mean**2
        close([mean, variance], [1, 1])
        close([mean, variance], [self.pin["mean_01"], self.pin["variance_01"]])
        for spin, part in enumerate(project(state)):
            weight = part @ part
            close(weight, 0.5)
            close(weight, self.pin[("singlet", "triplet")[spin]]["weight_01"])
            pure = part / np.sqrt(weight)
            mean = pure @ self.q @ pure
            close(mean, spin * (spin + 1))
            close(pure @ self.q @ self.q @ pure - mean**2, 0)

    def test_spin_conservation_and_local_field(self):
        # n(0α) - n(0β) distinguishes |01> from |10> in the mixed block.
        broken = self.h + np.diag([1, 0, 1, -1, 0, -1]) / 8
        for name, op, expected in [
            ("Q", self.q, 0.25),
            ("singlet", self.singlet, 0.125),
            ("triplet", self.triplet, 0.125),
        ]:
            with self.subTest(operator=name):
                commutator = self.h @ op - op @ self.h
                close(commutator, 0)
                close(np.max(np.abs(commutator)), self.pin["commutators"][name])
                defect = broken @ op - op @ broken
                with np.testing.assert_raises(AssertionError):
                    close(defect, 0)
                close(np.max(np.abs(defect)), expected)
                close(np.max(np.abs(defect)), self.pin["field_commutators"][name])
