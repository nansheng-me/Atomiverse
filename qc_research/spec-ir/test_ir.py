"""Analytic point charges and a regression against directly displaced RHF water."""

import json
import unittest
from functools import partial
from pathlib import Path

import numpy as np
from ir import derivatives

check = partial(np.testing.assert_allclose, rtol=0, atol=1e-12, equal_nan=False)


class TestDerivatives(unittest.TestCase):
    def test_point_charges(self):
        m1, m2 = 4.0, 9.0
        masses = np.array([m1, m2])
        axis = np.array([2.0, -1.0, 2.0]) / 3
        reduced_mass = m1 * m2 / (m1 + m2)
        # Positive atom 1 displacement, fixed center of mass and unit kinetic metric.
        stretch = np.r_[np.sqrt(m2) * axis, -np.sqrt(m1) * axis] / np.sqrt(m1 + m2)
        translations = np.kron(np.sqrt(masses[:, None] / masses.sum()), np.eye(3))
        modes = np.column_stack((stretch, translations))
        check(modes.T @ modes, np.eye(4))

        for q1, q2 in [(1, -1), (1, -2)]:
            with self.subTest(charges=(q1, q2)):
                jacobian = np.vstack((q1 * np.eye(3), q2 * np.eye(3)))
                target = (q1 + q2) * np.eye(3)
                expected = np.sqrt(reduced_mass) * (q1 / m1 - q2 / m2) * axis
                weighted, signed, residual = derivatives(jacobian, masses, modes, q1 + q2)
                check(weighted, np.vstack((q1 / np.sqrt(m1) * np.eye(3), q2 / np.sqrt(m2) * np.eye(3))))
                check(signed[0], expected)
                check(signed[1:], target / np.sqrt(masses.sum()))
                check(jacobian.reshape(2, 3, 3).sum(axis=0), target)
                check(np.sqrt(masses) @ weighted.reshape(2, 9), target.ravel())
                check(residual, np.zeros((3, 3)))

    def test_negative_controls(self):
        masses = [4, 9]
        jacobian = np.vstack((np.eye(3), -np.eye(3)))
        mode = np.array([[3, 0, 0, -2, 0, 0]]).T / np.sqrt(13)
        expected = np.array([[np.sqrt(13) / 6, 0, 0]])
        _, signed, residual = derivatives(jacobian, masses, mode, 0)
        check(signed, expected)
        check(residual, np.zeros((3, 3)))

        # Omitting mass weighting changes the signed stretch derivative.
        with np.testing.assert_raises(AssertionError):
            check(mode.T @ jacobian, expected)

        jacobian[1, 2] += 1e-3
        _, _, corrupted = derivatives(jacobian, masses, mode, 0)
        expected_error = np.zeros((3, 3))
        expected_error[1, 2] = 1e-3
        check(corrupted, expected_error)
        with np.testing.assert_raises(AssertionError):
            check(corrupted, np.zeros((3, 3)))

    def test_invalid_inputs(self):
        valid = [np.ones((6, 3)), np.ones(2), np.eye(6), 0]
        invalid = [
            [np.ones((3, 6)), np.ones((2, 3, 3)), np.full((6, 3), np.nan), valid[0] + 1j],
            [[], [[1, 2]], [1, 0], [1, -2], [1, np.inf], [1, np.nan], [1, 2j]],
            [np.ones(6), np.eye(3), np.ones((6, 0)), np.ones((6, 7)), valid[2] * np.nan, valid[2] + 1j],
            [[0], np.nan, 1j],
        ]
        for index, values in enumerate(invalid):
            for value in values:
                args = valid.copy()
                args[index] = value
                with self.subTest(argument=index, value=value), np.testing.assert_raises(ValueError):
                    derivatives(*args)

    def test_water_directional_differences(self):
        pin = json.loads(Path(__file__).with_name("pin.json").read_text())
        masses = np.array(pin["masses_u"])
        modes = np.array(pin["L"])
        jacobian = np.array(pin["A_e"])
        translations = np.kron(np.sqrt(masses[:, None] / masses.sum()), np.eye(3))
        check(modes.T @ modes, np.eye(3), atol=1e-10)
        check(translations.T @ modes, np.zeros((3, 3)), atol=1e-10)
        weighted, signed, residual = derivatives(jacobian, masses, modes, pin["charge_e"])
        check(signed, pin["G_e_per_sqrt_u"], atol=5e-6)
        check(jacobian.reshape(3, 3, 3).sum(axis=0), np.zeros((3, 3)), atol=5e-6)
        check(residual, np.zeros((3, 3)), atol=5e-6)
        check(np.sqrt(masses) @ weighted.reshape(3, 9), np.zeros(9), atol=5e-6)
        check(translations.T @ weighted, np.zeros((3, 3)), atol=5e-6 / np.sqrt(masses.sum()))
