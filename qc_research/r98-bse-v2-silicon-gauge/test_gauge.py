"""Gauge covariance of the finite Si TDA-BSE spectrum and optical probe."""

import sys
import unittest
from pathlib import Path

import numpy as np
import pin

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qc_research.fixtures.bse.bse import solve

PERMUTATION = np.array([2, 0, 3, 1, 8, 11, 6, 4, 9, 7, 5, 10])
SIGNS = np.array([-1, 1, 1, -1, 1, -1, 1, -1, -1, 1, 1, -1])
HA_TOL = 1e-12
STRENGTH_TOL = 1e-10


def grouped_strengths(result, spin, dipole):
    """Sum root strengths within adjacent-gap groups using solver columns."""
    energies = result[spin]
    amplitudes = result[spin + "_vectors"].T @ dipole
    # The two spin amplitudes add for a singlet and cancel for a triplet.
    sign = 1 if spin == "singlet" else -1
    transition = (amplitudes + sign * amplitudes) / np.sqrt(2)
    roots = (2 / 3) * energies * np.sum(transition**2, axis=1)
    starts = np.r_[0, np.flatnonzero(np.diff(energies) > pin.GROUP_GAP) + 1]
    return np.diff(starts, append=energies.size), np.add.reduceat(roots, starts)


def transform(eps, eri, nocc, dipole, p, signs):
    """Gather new slots from old ones and attach phases in the new basis."""
    rotated = eri[np.ix_(p, p, p, p)]
    phases = np.multiply.outer(signs, signs)
    rotated *= phases[:, :, None, None]
    rotated *= phases[None, None, :, :]

    nvir = eps.size - nocc
    spatial = dipole.reshape(nocc, nvir, 3)
    unsigned = spatial[p[:nocc, None], p[None, nocc:] - nocc]
    signed = unsigned * phases[:nocc, nocc:, None]

    # Construct Q independently of the two-axis dipole gather.
    rows = np.arange(nocc * nvir)
    i, a = np.divmod(rows, nvir)
    a += nocc
    q = np.zeros((rows.size, rows.size))
    q[rows, p[i] * nvir + p[a] - nocc] = signs[i] * signs[a]
    return eps[p], rotated, signed.reshape(-1, 3), unsigned.reshape(-1, 3), q


class TestSiliconGauge(unittest.TestCase):
    def test_split_pair(self):
        # Only the second root carries intensity. Averaging the energies fails.
        energies = np.array([0.2, 0.2 + 8e-9, 0.4])
        result = {"singlet": energies, "singlet_vectors": np.eye(3)}
        probe = np.zeros((3, 3))
        probe[1, 0] = 1
        sizes, strengths = grouped_strengths(result, "singlet", probe)
        np.testing.assert_array_equal(sizes, [2, 1])
        np.testing.assert_allclose(strengths, [4 / 3 * energies[1], 0], atol=STRENGTH_TOL, rtol=0)

    def test_silicon(self):
        eps, eri, nocc, dipole = pin.silicon()
        ref = pin.reference(eps, eri, nocc, dipole)
        original = solve(eps, eri, nocc)
        assert (eps.size, nocc, len(dipole)) == (12, 4, 32)
        # Independent pin.py output from the immutable Si KS input.
        for spin, lowest in (("singlet", 0.09685750203357456), ("triplet", 0.054972055905473764)):
            _, energies, sizes, strengths = ref[spin]
            assert len(sizes) == 24
            np.testing.assert_allclose(energies[0], lowest, atol=HA_TOL, rtol=0)
            if spin == "singlet":
                np.testing.assert_allclose(
                    [strengths[0], strengths.sum()],
                    [0.04214235454990213, 1.3496030958765686],
                    atol=STRENGTH_TOL,
                    rtol=0,
                )

        identity = np.arange(eps.size)
        positive = np.ones_like(SIGNS)
        gauges = (
            ("original", identity, positive),
            ("signs", identity, SIGNS),
            ("permutation", PERMUTATION, positive),
            ("combined", PERMUTATION, SIGNS),
        )
        for gauge, p, signs in gauges:
            e, v, probe, unsigned, q = transform(eps, eri, nocc, dipole, p, signs)
            result = original if gauge == "original" else solve(e, v, nocc)
            np.testing.assert_array_equal(probe, q @ dipole)
            for spin, (h, energies, sizes, strengths) in ref.items():
                with self.subTest(gauge=gauge, spin=spin):
                    for key in (spin, "h_" + spin, spin + "_vectors"):
                        assert np.isfinite(result[key]).all()
                    for expected in (h, original["h_" + spin]):
                        np.testing.assert_allclose(
                            result["h_" + spin], q @ expected @ q.T, atol=HA_TOL, rtol=0, equal_nan=False
                        )
                    for expected in (energies, original[spin]):
                        np.testing.assert_allclose(result[spin], expected, atol=HA_TOL, rtol=0, equal_nan=False)
                    counts, actual = grouped_strengths(result, spin, probe)
                    np.testing.assert_array_equal(counts, sizes)
                    np.testing.assert_allclose(actual, strengths, atol=STRENGTH_TOL, rtol=0, equal_nan=False)
                    assert np.isfinite(actual).all()
                    if spin == "triplet":
                        np.testing.assert_array_equal(actual, np.zeros_like(actual))
                    else:
                        np.testing.assert_allclose(actual.sum(), strengths.sum(), atol=STRENGTH_TOL, rtol=0)

            if gauge == "combined":
                # Keep exactly the same eigensystem. Drop only dipole signs.
                _, wrong = grouped_strengths(result, "singlet", unsigned)
                assert np.isfinite(wrong).all()
                assert np.max(abs(wrong - ref["singlet"][3])) > 1e-3
