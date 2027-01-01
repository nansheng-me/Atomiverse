"""CPU projections and selection rules for real symmetric Raman tensors."""

import unittest
from fractions import Fraction
from functools import partial

import numpy as np
from pin import DIRECTIONS, reference

ATOL = 1e-13
assert_close = partial(np.testing.assert_allclose, atol=ATOL, rtol=0, equal_nan=False)

MODELS = {
    "2I": 2 * np.eye(3),
    "D": np.diag([1, -1, 0]),
    "S": [[0, 1, 0], [1, 0, 0], [0, 0, 0]],
    "mixed": [[2, 1, 1], [1, -1, -2], [1, -2, 3]],
}
TENSORS = np.array(list(MODELS.values()), dtype=np.float64)
Q = np.array([[2, 2, 1], [-1, 2, -2], [-2, 1, 2]]) / 3


def change_frame(tensors, analyzers, axes):
    """Express tensors and analyzer rows in the basis given by the columns of axes."""
    return axes.T @ tensors @ axes, analyzers @ axes


def project(tensors, analyzers):
    """Return (modes, 2) amplitudes and intensities for incidence along the first row."""
    dipoles = tensors @ analyzers[0]
    amplitudes = dipoles @ analyzers.T
    return amplitudes, amplitudes**2


class RamanSelection(unittest.TestCase):
    def test_exact_selection_rules(self):
        along_x = reference(1, 0)
        diagonal = reference(1, 1)
        oblique = reference(3, 4)
        for pins in (along_x, diagonal, oblique):
            np.testing.assert_equal(pins["2I"]["intensity"], (4, 0))
        np.testing.assert_equal(along_x["D"]["intensity"], (1, 0))
        np.testing.assert_equal(along_x["S"]["intensity"], (0, 1))
        np.testing.assert_equal(diagonal["D"]["intensity"], (0, 1))
        np.testing.assert_equal(diagonal["S"]["intensity"], (1, 0))
        np.testing.assert_equal(oblique["mixed"]["amplitude"], (Fraction(26, 25), Fraction(-43, 25)))

    def test_fixed_width_direction(self):
        for direction in ((3, 4), (30, 40)):
            with self.subTest(direction=direction):
                mixed = reference(*np.array(direction, dtype=np.int8))["mixed"]
                np.testing.assert_equal(mixed["intensity"], (Fraction(676, 625), Fraction(1849, 625)))

    def test_undefined_direction(self):
        with np.testing.assert_raises(ValueError):
            reference(0, 0)

    def test_passive_axes(self):
        for axes in (np.eye(3), Q, Q.T):
            assert_close(axes.T @ axes, np.eye(3))
            assert_close(np.linalg.det(axes), 1)
        tensors, rows = change_frame(MODELS["D"][None], np.eye(2, 3), Q)
        assert_close(rows[0], np.array([2, 2, 1]) / 3)
        assert_close(tensors[0, 0, 1], 2 / 3)

    def test_polarization_in_each_frame(self):
        for m, n in DIRECTIONS:
            pins = reference(m, n)
            analyzers = np.array([[m, n, 0], [-n, m, 0]]) / np.hypot(m, n)
            for frame, axes in (("lab", np.eye(3)), ("Q", Q), ("Q.T", Q.T)):
                amplitudes, intensities = project(*change_frame(TENSORS, analyzers, axes))
                for i, name in enumerate(MODELS):
                    with self.subTest(direction=(m, n), frame=frame, model=name):
                        pin = pins[name]
                        assert_close(amplitudes[i], np.array(pin["amplitude"], dtype=float))
                        assert_close(intensities[i], np.array(pin["intensity"], dtype=float))
                        for channel, exact in enumerate(pin["amplitude"]):
                            if exact == 0:
                                assert_close(amplitudes[i, channel], 0)
                            else:
                                np.testing.assert_array_less(ATOL, intensities[i, channel])

    def test_tensor_only_rotation_breaks_extinction(self):
        lab = np.eye(2, 3)
        rotated, _ = change_frame(MODELS["D"][None], lab, Q)
        _, intensities = project(rotated, lab)
        crossed = intensities[0, 1]
        assert_close(crossed, 4 / 9)
        with np.testing.assert_raises(AssertionError):
            assert_close(crossed, 0)
