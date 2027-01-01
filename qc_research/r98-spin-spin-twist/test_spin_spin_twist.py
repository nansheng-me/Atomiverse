"""Fixed-magnetization CPU calculation and transverse spectrum regressions."""

import unittest
from math import cos, sqrt

import numpy as np
import pin
from pin import DARK, TOL
from scipy.linalg import dft, schur

NEAR_CROSSING = np.pi / 4 + 6e-11
SMALL_TWIST = 2e-10
CROSSINGS = ((4, NEAR_CROSSING, 1), (6, np.pi / 6 + 1e-9, 1), (6, SMALL_TWIST, 1))


def sector(length, phi, up):
    """Diagonalize one fixed-up-spin block with bit j representing site j."""
    states = (s for s in range(1 << length) if s.bit_count() == up)
    index = {state: i for i, state in enumerate(states)}
    # A twisted swap P_j gives the bond energy h_j = P_j / 2 - I / 4.
    h = -length / 4 * np.eye(len(index), dtype=complex)
    phase = np.exp(1j * float(phi))
    swaps = []
    for j in range(length):
        left = 1 << j
        right = 1 << ((j + 1) % length)
        swap = np.zeros_like(h)
        for state, col in index.items():
            if bool(state & left) == bool(state & right):
                swap[col, col] = 1
            else:
                row = index[state ^ left ^ right]
                swap[row, col] = phase.conjugate() if state & left else phase
        h += swap / 2
        if j < 2:
            swaps.append(swap)
    np.testing.assert_allclose(h, h.conj().T, rtol=0, atol=TOL, equal_nan=False)
    # Fourier transform each distinct cycle of the one-site bit rotation.
    basis = np.zeros_like(h)
    momenta = np.empty(len(index), dtype=int)
    seen = set()
    for seed in index:
        if seed in seen:
            continue
        state = seed
        cycle = []
        while state not in seen:
            seen.add(state)
            cycle.append(index[state])
            state = (state >> 1) | ((state & 1) << (length - 1))
        period = len(cycle)
        basis[np.ix_(cycle, cycle)] = dft(period, scale="sqrtn")
        momenta[cycle] = np.arange(period) * (length // period)

    # Project H - i Q into each momentum block, with Q the conserved energy current.
    product = swaps[0] @ swaps[1]
    joint = h + length / 4 * (product - product.conj().T)
    energies = np.empty(len(index))
    vectors = np.empty_like(h)
    for m in np.unique(momenta):
        cols = momenta == m
        b = basis[:, cols]
        triangular, block = schur(b.conj().T @ joint @ b)
        energies[cols] = triangular.diagonal().real
        vectors[:, cols] = b @ block
    order = energies.argsort()
    if not np.isfinite(energies).all():
        raise ValueError("Nonfinite sector energies")
    np.testing.assert_allclose(h @ vectors, vectors * energies, atol=TOL, rtol=0, equal_nan=False)
    return index, energies[order], vectors[:, order]


def sector_spectrum(length, phi):
    """Return E0 and bright (gap, weight) lines keyed by (sigma, m).

    Raise ValueError if the ground-state splitting is at most TOL.
    """
    half = length // 2
    initial, energies, vectors = sector(length, phi, half)
    e0 = energies[0]
    if energies[1] - e0 <= TOL:
        raise ValueError("Expected a finite spectrum with a unique ground state")
    bins = {}
    for sigma in (1, -1):
        final, levels, basis = sector(length, phi, half + sigma)
        flips = np.zeros((len(final), length), dtype=np.complex128)
        for state, col in initial.items():
            for j in range(length):
                target = state ^ (1 << j)
                if target in final:
                    flips[final[target], j] = vectors[col, 0]
        amplitudes = np.fft.fft(basis.conj().T @ flips, axis=-1, norm="ortho")
        weights = np.abs(amplitudes) ** 2
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Invalid sector weight")
        norms = np.sum(abs(np.fft.fft(flips, axis=-1, norm="ortho")) ** 2, axis=0)
        np.testing.assert_allclose(weights.sum(axis=0), norms, rtol=0, atol=TOL)
        anchor = levels[0]
        groups = {anchor: np.zeros(length)}
        for level, row in zip(levels, weights, strict=True):
            if level - anchor > TOL:
                anchor = level
                groups[anchor] = np.zeros(length)
            groups[anchor] += row
        retained = []
        for m in range(length):
            bins[sigma, m] = [(level - e0, w[m]) for level, w in groups.items() if w[m] > DARK]
            retained.append(sum(w for _, w in bins[sigma, m]))
        np.testing.assert_allclose(retained, norms, atol=TOL, rtol=0)
        np.testing.assert_allclose(sum(retained), half, atol=TOL, rtol=0)
    return e0, bins


class SpinTwistTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cases = list(pin.CASES)
        for length, phi, k in CROSSINGS:
            cases.extend(((length, phi), (length, phi + 2 * np.pi * k / length)))
        cls.reference = {case: pin.spectrum(*case) for case in cases}
        cls.cpu = {case: sector_spectrum(*case) for case in cases}

    def assert_lines(self, actual, expected):
        assert len(actual) == len(expected)
        np.testing.assert_allclose(actual, expected, atol=TOL, rtol=0, equal_nan=False)

    def test_all_transitions_against_full_space(self):
        for (length, phi), (energy, bins) in self.cpu.items():
            expected, reference = self.reference[length, phi]
            with self.subTest(length=length, phi=phi):
                np.testing.assert_allclose(energy, expected, atol=TOL, rtol=0)
                assert set(bins) == {(s, m) for s in (-1, 1) for m in range(length)}
                assert bins.keys() == reference.keys()
            for key, lines in bins.items():
                with self.subTest(length=length, phi=phi, channel_momentum=key):
                    self.assert_lines(lines, reference[key])

    def test_four_site_singlet(self):
        for spectra in (self.reference, self.cpu):
            energy, bins = spectra[4, 0.0]
            np.testing.assert_allclose(energy, -2, atol=TOL, rtol=0)
            for sigma in (-1, 1):
                assert bins[sigma, 0] == []
                self.assert_lines(bins[sigma, 2], [(1, 4 / 3)])

    def test_unresolved_ground_state(self):
        for length, phi in ((6, np.pi / 6), (6, np.pi / 2), (4, np.pi / 4 + 5e-11)):
            for solve in (pin.spectrum, sector_spectrum):
                with self.subTest(length=length, phi=phi, method=solve.__name__):
                    np.testing.assert_raises_regex(ValueError, "unique ground state", solve, length, phi)

    def test_resolved_crossing_has_one_bright_line(self):
        # The three-up sector has just one state per momentum.
        for spectra in (self.reference, self.cpu):
            for phi, m in ((NEAR_CROSSING, 3), (NEAR_CROSSING + np.pi / 2, 0)):
                _, bins = spectra[4, phi]
                assert len(bins[1, m]) == 1

    def test_resolved_six_site_raising_lines(self):
        for spectra in (self.reference, self.cpu):
            for phi, m in ((SMALL_TWIST, 1), (SMALL_TWIST + np.pi / 3, 2)):
                _, bins = spectra[6, phi]
                assert len(bins[1, m]) == 2

    def test_float32_twist(self):
        phi = np.float32(0.23)
        exact = -0.5 - sqrt(0.25 + 2 * cos(phi) ** 2)
        for solve in (pin.spectrum, sector_spectrum):
            shifted_energy, shifted = solve(4, float(phi) + np.pi / 2)
            np.testing.assert_allclose(shifted_energy, exact, atol=TOL, rtol=0)
            for angle in (phi, float(phi)):
                with self.subTest(method=solve.__name__, scalar=type(angle).__name__):
                    energy, bins = solve(4, angle)
                    np.testing.assert_allclose(energy, exact, atol=TOL, rtol=0)
                    for (sigma, m), lines in bins.items():
                        self.assert_lines(lines, shifted[sigma, (m + sigma) % 4])

    def test_signed_momentum_shift(self):
        for length, base, k in ((4, 0, 1), (4, 0, -1), (6, 0, 1), (6, 0, -1), (6, 0.23, 1), *CROSSINGS):
            phi = base + 2 * np.pi * k / length
            for name, spectra in (("dense", self.reference), ("sector", self.cpu)):
                initial, original = spectra[length, base]
                energy, shifted = spectra[length, phi]
                np.testing.assert_allclose(energy, initial, atol=TOL, rtol=0)
                for (sigma, m), lines in shifted.items():
                    with self.subTest(method=name, length=length, phi=phi, sigma=sigma, m=m):
                        self.assert_lines(lines, original[sigma, (m - sigma * k) % length])

    def test_reversed_shift_misses_the_peak(self):
        _, shifted = self.cpu[4, np.pi / 2]
        _, original = self.reference[4, 0.0]
        observed = shifted[1, 3]
        wrong = original[1, (3 + 1) % 4]
        self.assert_lines(observed, [(1, 4 / 3)])
        assert wrong == []
        assert sum(w for _, w in observed) - sum(w for _, w in wrong) > 1
