"""CPU regression and input checks for a single restricted CC2 singles update."""

import unittest

import numpy as np
from cc2 import singles_update
from pin import deck, determinant_update

# Offline pin.py, separable-2o3v-exchange, JSON field t1new.
PIN = np.array([[0.6302083333333333, 0.0234375, -0.34375], [1.59375, 2.5104166666666665, 1.03515625]])


def check_update(actual, expected):
    assert actual.shape == expected.shape
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0, equal_nan=False)


class TestSinglesUpdate(unittest.TestCase):
    def test_determinant_pin(self):
        check_update(determinant_update(*deck()), PIN)

    def test_determinant_float32_fock_cancellation(self):
        eps = np.array([-2.0, -1.0, 1.0])
        m = np.array([[0.7, 0.2, 0.1], [0.2, 0.5, 0.3], [0.1, 0.3, 0.6]], dtype=np.float32)
        eri = np.multiply.outer(m, m)
        t1 = np.zeros((2, 1))
        # The occupied–virtual Fock block vanishes for canonical orbitals.
        check_update(determinant_update(eps, eri, t1, np.zeros((2, 2, 1, 1))), np.zeros_like(t1))

    def test_determinant_unsigned_energy_shift(self):
        eps, eri, t1, t2 = deck()
        # A common energy shift leaves all orbital gaps unchanged.
        check_update(determinant_update((eps + 3).astype(np.uint8), eri, t1, t2), PIN)

    def test_unmixed_update_preserves_inputs(self):
        inputs = deck()
        for value in inputs:
            value.setflags(write=False)
        check_update(singles_update(*inputs), PIN)

    def test_virtual_exchange_fails_pin(self):
        eps, eri, t1, t2 = deck()
        wrong = singles_update(eps, eri, t1, t2.swapaxes(2, 3))
        assert wrong.shape == PIN.shape
        assert np.isfinite(wrong).all()
        assert np.max(np.abs(wrong - PIN)) > 1e-8
        with np.testing.assert_raises(AssertionError):
            check_update(wrong, PIN)

    def test_nonseparable_integrals(self):
        # Excite all pairs and include a second, independent integral factor.
        eps, eri, t1, t2 = deck()
        extra = np.diag([1, 3, -1, 2, -2]) + 0.25
        eri += np.multiply.outer(extra, extra)
        values = np.arange(t2.size).reshape(t2.shape) / 1024
        t2 += values + values.transpose(1, 0, 3, 2)
        check_update(singles_update(eps, eri, t1, t2), determinant_update(eps, eri, t1, t2))

    def test_single_excitation(self):
        # tests/cpu/scf/test_ccsd_spatial.cpp:56-65, numerator -18+9+18-2+3-6 = 4 Ha.
        eps, eri, t1, t2 = deck()
        t1.fill(0)
        t1[0, 0] = 1
        t2.fill(0)
        np.testing.assert_allclose(singles_update(eps, eri, t1, t2)[0, 0], -4 / 3, atol=1e-12, rtol=0, equal_nan=False)

    def test_zero_amplitudes(self):
        eps, eri, t1, t2 = deck()
        t1.fill(0)
        t2.fill(0)
        check_update(singles_update(eps, eri, t1, t2), np.zeros_like(t1))

    def test_invalid_gap(self):
        eps, eri, t1, t2 = deck()
        for energy in (-1.0, -1.5):
            eps[2] = energy
            with np.testing.assert_raises_regex(ValueError, "gap"):
                singles_update(eps, eri, t1, t2)

    def test_invalid_dimensions(self):
        eps, eri, t1, t2 = deck()
        for bad in (
            (eps[:-1], eri, t1, t2),
            (eps, eri[:, :, :, :-1], t1, t2),
            (eps, eri, t1.ravel(), t2),
            (eps, eri, t1, t2.swapaxes(1, 2)),
        ):
            with np.testing.assert_raises(ValueError):
                singles_update(*bad)
        for o, v in ((0, 5), (5, 0)):
            with np.testing.assert_raises_regex(ValueError, "nonempty"):
                singles_update(eps, eri, np.zeros((o, v)), np.zeros((o, o, v, v)))

    def test_invalid_values(self):
        for i in range(4):
            inputs = list(deck())
            inputs[i].flat[0] = np.nan
            with np.testing.assert_raises(ValueError):
                singles_update(*inputs)
            inputs[i] = deck()[i].astype(complex)
            with np.testing.assert_raises_regex(ValueError, "real"):
                singles_update(*inputs)

    def test_broken_symmetry(self):
        eps, eri, t1, t2 = deck()
        t2[0, 1, 0, 1] += 0.1
        with np.testing.assert_raises_regex(ValueError, "t2"):
            singles_update(eps, eri, t1, t2)
        eps, eri, t1, t2 = deck()
        eri[0, 0, 1, 1] += 0.1
        with np.testing.assert_raises_regex(ValueError, "ERI"):
            singles_update(eps, eri, t1, t2)
