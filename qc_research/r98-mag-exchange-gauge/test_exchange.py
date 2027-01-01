"""Unit checks and a fixed-physical-bond regression for the two-site gauge."""

import unittest
from fractions import Fraction
from functools import partial

import numpy as np
import pin
from exchange import to_global, to_local

Q_I, Q_J, REFLECTED_I, S_I, S_J = (
    np.asarray(x, dtype=float) for x in (pin.Q_I, pin.Q_J, pin.REFLECTED_I, pin.S_I, pin.S_J)
)
LOCAL = np.asarray(pin.LOCAL)
# Nine Cartesian pair energies from pin.py, written with a common denominator.
GLOBAL = np.array([[-130, -239, 1], [260, -77, 18], [-195, -235, 450]]) / 65
REFLECTED = np.array([[286, -7, 17], [-52, -251, 6], [195, 235, -450]]) / 65
CASES = ((Q_I, GLOBAL, Fraction(181, 195)), (REFLECTED_I, REFLECTED, Fraction(2471, 585)))
check_mev = partial(np.testing.assert_allclose, atol=1e-12, rtol=0, equal_nan=False)


class Exchange(unittest.TestCase):
    def test_cartesian_pins(self):
        for frame, (_, expected, energy) in zip((pin.Q_I, pin.REFLECTED_I), CASES, strict=True):
            entries, exact = pin.probe(frame, pin.Q_J, pin.LOCAL)
            np.testing.assert_array_equal(np.asarray(entries, float), expected)
            assert exact == energy

    def test_to_global(self):
        for frame, expected, energy in CASES:
            result = to_global(LOCAL, frame, Q_J)
            check_mev(result, expected)
            check_mev(S_I @ result @ S_J, float(energy))

    def test_to_local(self):
        for frame, tensor, _ in CASES:
            check_mev(to_local(tensor, frame, Q_J), LOCAL)

    def test_large_exchange_commutes_with_common_rotation(self):
        # The xy block is identity plus a quarter turn. It commutes with Q_I,
        # although either one-sided product reaches 1.4 times the input scale.
        tensor = 1.4e308 * np.array([[1, -1, 0], [1, 1, 0], [0, 0, 1]])
        for convert in (to_global, to_local):
            with self.subTest(convert=convert.__name__), np.errstate(over="raise", invalid="raise"):
                result = convert(tensor, Q_I, Q_I)
                np.testing.assert_array_max_ulp(result, tensor, maxulp=1)

    def test_isotropic_exchange_at_float64_limit_with_wide_frame(self):
        # Form Q_J in extended precision. A common rotation leaves a scalar multiple of I unchanged.
        frame = np.array([[13, 0, 0], [0, 5, -12], [0, 12, 5]], dtype=np.longdouble) / 13
        tensor = np.eye(3) * np.finfo(np.float64).max
        for convert in (to_global, to_local):
            with self.subTest(convert=convert.__name__), np.errstate(over="raise", invalid="raise"):
                np.testing.assert_array_equal(convert(tensor, frame, frame), tensor, strict=True)

    def test_wide_exchange_with_finite_float64_result(self):
        # Q_I and its transpose send the first axis to (3, ±4, 0) / 5.
        wide = np.finfo(np.longdouble).maxexp > np.finfo(np.float64).maxexp
        tensor = np.zeros((3, 3), dtype=np.longdouble)
        tensor[0, 0] = np.longdouble("2e308" if wide else "1e308")
        for convert, sign in ((to_global, 1), (to_local, -1)):
            with self.subTest(convert=convert.__name__), np.errstate(over="raise", invalid="raise"):
                expected = np.zeros((3, 3))
                expected[:, 0] = (tensor[0, 0] / 5) * np.array([3, sign * 4, 0])
                result = convert(tensor, Q_I, np.eye(3))
                assert result.dtype == np.float64
                np.testing.assert_array_max_ulp(result, expected, maxulp=1)

    def test_result_outside_float64_range(self):
        tensor = np.zeros((3, 3))
        tensor[:2, 0] = 1.4e308
        for convert in (to_global, to_local):
            with self.subTest(convert=convert.__name__), np.testing.assert_raises(ValueError):
                convert(tensor, Q_I, np.eye(3))

    def test_round_trips_with_broadcast_frames(self):
        frames = np.stack([Q_I, REFLECTED_I])
        tensors = np.stack([GLOBAL, REFLECTED])
        forward = to_global(LOCAL, frames, Q_J)
        check_mev(forward, tensors)
        check_mev(to_local(forward, frames, Q_J), np.stack([LOCAL, LOCAL]))
        check_mev(to_global(to_local(tensors, frames, Q_J), frames, Q_J), tensors)

    def test_reversed_bond(self):
        for frame, tensor, energy in CASES:
            reversed_tensor = to_global(LOCAL.T, Q_J, frame)
            check_mev(reversed_tensor, tensor.T)
            check_mev(to_local(tensor.T, Q_J, frame), LOCAL.T)
            check_mev(S_J @ reversed_tensor @ S_I, float(energy))

    def test_fixed_bond_under_reflection(self):
        # Reflecting the first spatial axis reverses the other two axial axes.
        new_local = to_local(GLOBAL, REFLECTED_I, Q_J)
        check_mev(new_local, np.diag([1, -1, -1]) @ LOCAL)
        check_mev(to_global(new_local, REFLECTED_I, Q_J), GLOBAL)
        left, right = Q_I.T @ S_I, Q_J.T @ S_J
        check_mev(left @ LOCAL @ right, 181 / 195)
        check_mev((-REFLECTED_I.T @ S_I) @ new_local @ right, 181 / 195)

    def test_missing_transpose_fails_energy_check(self):
        wrong = S_J @ to_global(LOCAL, Q_J, Q_I) @ S_I
        check_mev(wrong, -13 / 3)
        with np.testing.assert_raises(AssertionError):
            check_mev(wrong, 181 / 195)

    def test_polar_spin_fails_energy_check(self):
        wrong = (S_I @ REFLECTED_I) @ LOCAL @ (Q_J.T @ S_J)
        check_mev(wrong, -2471 / 585)
        with np.testing.assert_raises(AssertionError):
            check_mev(wrong, 2471 / 585)

    def test_invalid_matrices(self):
        for convert in (to_global, to_local):
            for bad in (np.ones(3), np.ones((2, 3)), Q_I + 1j, Q_I.astype(str), Q_I * np.nan, np.full((3, 3), np.inf)):
                for index in range(3):
                    args = [LOCAL, Q_I, Q_J]
                    args[index] = bad
                    with (
                        self.subTest(convert=convert.__name__, index=index, bad=bad),
                        np.testing.assert_raises(ValueError),
                    ):
                        convert(*args)

    def test_nonorthogonal_frames(self):
        shear = np.eye(3)
        shear[0, 1] = 2e-12
        # Each squared length passes, but the volume error exceeds 1e-12.
        dilated = np.eye(3) * (1 + 4e-13)
        for bad in (np.zeros((3, 3)), shear, dilated):
            for convert in (to_global, to_local):
                with np.testing.assert_raises(ValueError):
                    convert(LOCAL, np.stack([Q_I, bad]), Q_J)
                with np.testing.assert_raises(ValueError):
                    convert(LOCAL, Q_I, bad)
