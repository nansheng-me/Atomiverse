"""Analytic limits and independent powder quadrature for static model tensors."""

import unittest

import numpy as np
import pin
from numpy.testing import assert_allclose, assert_array_equal, assert_raises
from raman import powder

TOL = 2e-13
TENSORS = np.array(list(pin.MODELS.values()), dtype=np.float64)


class PowderTest(unittest.TestCase):
    def test_orientation_frames_and_weights(self):
        for shape in (pin.GRID, (5, 9, 9)):
            n, m, weights = pin.orientations(*shape)
            assert weights.size == np.prod(shape)
            assert np.all(weights > 0)
            assert_allclose(weights.sum(), 1, rtol=0, atol=TOL)
            assert_allclose(np.linalg.norm(n, axis=1), 1, rtol=0, atol=TOL)
            assert_allclose(np.linalg.norm(m, axis=1), 1, rtol=0, atol=TOL)
            assert_allclose((n * m).sum(axis=1), 0, rtol=0, atol=TOL)

    def test_channels_converge_and_detect_missing_fourth_moment(self):
        coarse = pin.average(TENSORS, pin.orientations(*pin.GRID))
        fine = pin.average(TENSORS, pin.orientations(5, 9, 9))
        short = pin.average([pin.MODELS["mixed"]], pin.orientations(2, 5, 5))
        mixed = list(pin.MODELS).index("mixed")
        for key, wrong in (("VV", 13 / 6), ("VH", 3 / 4)):
            assert_allclose(coarse[key], fine[key], rtol=0, atol=TOL)
            assert_allclose(short[key][0], wrong, rtol=0, atol=TOL)
            with assert_raises(AssertionError):
                assert_allclose(short[key][0], fine[key][mixed], rtol=0, atol=TOL)

    def test_powder_matches_labeled_pin_in_both_units(self):
        reference = pin.pin()
        for unit in ("bohr", "angstrom"):
            modes = reference[unit]["modes"]
            values = powder(TENSORS, length_unit=unit)
            assert modes["zero"]["rho"] is None
            for key in ("a", "gamma2", "VV", "VH", "S", "rho"):
                with self.subTest(unit=unit, quantity=key):
                    expected = np.array([modes[name][key] for name in pin.MODELS], dtype=float)
                    assert_allclose(values[key], expected, rtol=0 if key == "rho" else TOL, atol=TOL)

    def test_polarized_limits_and_silent_mode(self):
        values = powder([pin.MODELS[name] for name in ("isotropic", "traceless", "xy", "zero")])
        assert_array_equal(values["rho"][:3], [0, 0.75, 0.75])
        assert_array_equal(values["S"], [180, 21, 21, 0])
        assert np.isnan(values["rho"][3])
        for key in ("a", "gamma2", "VV", "VH", "S"):
            assert values[key][3] == 0

    def test_ratio_with_subnormal_intensities(self):
        # For diag(t, 0, 0), a = t/3 and gamma² = t², so rho = 1/3.
        tensors = [np.diag([4e-161, 0, 0]), np.diag([1e-200, 0, 0]), np.eye(3), pin.MODELS["zero"]]
        for unit in ("bohr", "angstrom"):
            with self.subTest(unit=unit):
                values = powder(tensors, length_unit=unit)
                for channel in ("VV", "VH"):
                    assert 0 < values[channel][0] < np.finfo(float).tiny
                assert_allclose(values["rho"], [1 / 3, 1 / 3, 0, np.nan], rtol=0, atol=TOL)

    def test_mixed_mode_regression(self):
        # Exact second and fourth moments for the mixed tensor in the README.
        values = powder([pin.MODELS["mixed"]])
        for key, expected in (("a", 1), ("gamma2", 12), ("VV", 31 / 15), ("VH", 4 / 5), ("S", 129)):
            assert_allclose(values[key], expected, rtol=TOL, atol=TOL)
        assert_allclose(values["rho"], 12 / 31, rtol=0, atol=TOL)

    def test_volume_and_mass_weighted_coordinate_conversion(self):
        b = 0.52917721092
        atomic = powder(TENSORS)
        converted = powder(TENSORS, length_unit="angstrom")
        assert_allclose(converted["a"], atomic["a"] * b**2, rtol=TOL, atol=TOL)
        for key in ("gamma2", "VV", "VH", "S"):
            assert_allclose(converted[key], atomic[key] * b**4, rtol=TOL, atol=TOL)
        assert_allclose(converted["rho"], atomic["rho"], rtol=0, atol=TOL)

        mixed = np.array([pin.MODELS["mixed"]])
        activity = 10.115660429974211
        assert_allclose(powder(mixed, length_unit="angstrom")["S"], activity, rtol=TOL, atol=TOL)
        with assert_raises(AssertionError):
            assert_allclose(powder(mixed * b**3)["S"], activity, rtol=TOL, atol=TOL)

    def test_proper_rotations_and_mode_phase(self):
        rotation = np.array([[-20, 4, 22], [20, -10, 20], [10, 28, 4]]) / 30
        assert_allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=TOL)
        assert_allclose(np.linalg.det(rotation), 1, rtol=0, atol=TOL)
        reference = powder(TENSORS)
        grid = pin.orientations(*pin.GRID)
        for transform in (rotation, rotation.T, np.eye(3)):
            for sign in (1, -1):
                tensors = sign * (transform @ TENSORS @ transform.T)
                for result in (powder(tensors), pin.average(tensors, grid)):
                    for key, original in reference.items():
                        expected = sign * original if key == "a" else original
                        assert_allclose(result[key], expected, rtol=0 if key == "rho" else TOL, atol=TOL)

    def test_invalid_inputs(self):
        for invalid in (np.eye(3), TENSORS * 1j, [np.triu(np.ones((3, 3)))], [np.full((3, 3), np.nan)]):
            with assert_raises(ValueError):
                powder(invalid)
        with assert_raises(ValueError):
            powder(TENSORS, length_unit="nm")
