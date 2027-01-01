"""Fixed-geometry isotope regression, assignment controls and fixture arithmetic."""

import csv
import json
import unittest
from itertools import permutations, product
from pathlib import Path

import numpy as np
from isotopes import BentTriatomic, Spectrum, isotope_shifts, match_modes
from numpy.testing import assert_allclose, assert_array_equal, assert_raises_regex

HERE = Path(__file__).resolve().parent
REFERENCE = json.loads((HERE / "reference.json").read_text())
LABELS = ("bend", "symmetric stretch", "antisymmetric stretch")
PAIRS = [REFERENCE["pairs"][label] for label in LABELS]
MASSES = REFERENCE["masses_u"]


def check_mass_orthonormality(modes, masses):
    gram = modes.T @ (np.repeat(masses, 3)[:, None] * modes)
    assert_allclose(gram, np.eye(3), rtol=0, atol=1e-10, equal_nan=False)


def check_pairs(h, d):
    """Check the paired spectra against internal-coordinate labels, allowing arbitrary phases."""
    assignments = {}
    for key, spectrum in (("H", h), ("D", d)):
        modes = spectrum.modes
        oracle = np.array([pair[key]["mode"] for pair in PAIRS]).reshape(3, 9)
        cosines = (oracle @ modes) / np.outer(np.linalg.norm(oracle, axis=1), np.linalg.norm(modes, axis=0))
        indices = np.argmax(cosines**2, axis=0)
        assert_array_equal(np.sort(indices), np.arange(3))
        assignments[key] = indices
        if key == "D":
            assert_array_equal(indices, assignments["H"], err_msg="D mode identity")
        expected = [PAIRS[i][key]["frequency_cm"] for i in indices]
        assert_allclose(
            spectrum.frequency_cm, expected, rtol=0, atol=1e-6, equal_nan=False, err_msg=f"{key} frequencies"
        )
        assert_allclose(1 - cosines[indices, np.arange(3)] ** 2, 0, rtol=0, atol=1e-9, equal_nan=False)
        check_mass_orthonormality(modes, MASSES[key])
    shift, ratio = isotope_shifts(h.frequency_cm, d.frequency_cm)
    ordered = [PAIRS[i] for i in assignments["H"]]
    assert_allclose(shift, [p["shift_cm"] for p in ordered], atol=2e-6, rtol=0, equal_nan=False)
    assert_allclose(ratio, [p["ratio"] for p in ordered], atol=1e-9, rtol=0, equal_nan=False)
    np.testing.assert_array_less(0, shift)


class TestIsotopes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.water = BentTriatomic(REFERENCE["xyz_angstrom"], REFERENCE["hessian_Eh_bohr2"])
        cls.h = cls.water.spectrum(MASSES["H"])
        cls.d = cls.water.spectrum(MASSES["D"])

    def test_water_mass_substitution(self):
        check_pairs(self.h, match_modes(self.h, self.d))

    def test_nearly_linear_bend(self):
        self.check_nearly_linear_bend(1e-7)

    def test_bend_at_1e_minus_12_angstrom(self):
        self.check_nearly_linear_bend(1e-12)

    def test_rotated_bend_with_hydrogen_midpoint_at_origin(self):
        e = 1e-12
        # Oxygen carries two offsets of half a float64 spacing at the H coordinates.
        t = 2**-54 / e
        x = np.array([1, 1, 0]) / np.sqrt(2)
        z = np.array([t, -t, np.sqrt(1 - 2 * t**2)])
        self.check_dense_bend([-e * z, x, -x], e, x, z)

    def check_nearly_linear_bend(self, e):
        x, _, z = np.eye(3)
        self.check_dense_bend([[0, 0, 0], x + e * z, -x + e * z], e, x, z)

    def check_dense_bend(self, xyz, e, x, z):
        # These gradients annihilate all six rigid motions, so the full
        # Cartesian problem has exactly three positive vibrational roots.
        gradients = np.array(
            [
                [-2 * z, z - e * x, z + e * x],
                [-2 * e * z, x + e * z, -x + e * z],
                [-2 * x, x + e * z, x - e * z],
            ]
        ).reshape(3, 9)
        hessian = gradients.T @ np.diag([0.025, 0.4, 0.4]) @ gradients
        water = BentTriatomic(xyz, hessian)
        c = REFERENCE["constants"]
        to_cm = np.sqrt(c["hartree_J"] / c["u_kg"]) / (2 * np.pi * 100 * c["c_m_s"] * c["bohr_m"])
        spectra = {}
        expected = {}
        for isotope, masses in MASSES.items():
            with self.subTest(isotope=isotope):
                mass = np.repeat(masses, 3)
                weighted = hessian / np.sqrt(np.outer(mass, mass))
                expected[isotope] = np.sqrt(np.linalg.eigvalsh(weighted)[-3:]) * to_cm
                spectra[isotope] = water.spectrum(masses)
                frequencies, modes = spectra[isotope]
                assert_allclose(frequencies, expected[isotope], rtol=0, atol=1e-6, equal_nan=False)
                check_mass_orthonormality(modes, masses)
        h = spectra["H"]
        d = match_modes(h, spectra["D"])
        shift, ratio = isotope_shifts(h.frequency_cm, d.frequency_cm)
        assert_allclose(shift, expected["H"] - expected["D"], rtol=0, atol=2e-6, equal_nan=False)
        assert_allclose(ratio, expected["D"] / expected["H"], rtol=0, atol=1e-9, equal_nan=False)

    def test_independent_signs_and_permutations(self):
        for order, signs in product(permutations(range(3)), product((-1, 1), repeat=3)):
            with self.subTest(order=order, signs=signs):
                permuted = Spectrum(self.d.frequency_cm[list(order)], self.d.modes[:, order] * signs)
                check_pairs(self.h, match_modes(self.h, permuted))

    def test_unchanged_masses_fail_frequency_check(self):
        unchanged = self.water.spectrum(MASSES["H"])
        with assert_raises_regex(AssertionError, "D frequencies"):
            check_pairs(self.h, match_modes(self.h, unchanged))

    def test_swapped_stretches_fail_identity_check(self):
        paired = match_modes(self.h, self.d)
        order = [0, 2, 1]  # Ascending H eigenvalues here are bend, symmetric, antisymmetric.
        swapped = Spectrum(paired.frequency_cm[order], paired.modes[:, order])
        with assert_raises_regex(AssertionError, "D mode identity"):
            check_pairs(self.h, swapped)

    def test_csv_by_label(self):
        with (HERE.parent / "fixtures" / "isotopes.csv").open(newline="") as stream:
            rows = sorted(csv.DictReader(stream), key=lambda row: row["mode"])
        assert_array_equal([r["mode"] for r in rows], sorted(LABELS))
        h, d, expected_shift, expected_ratio = [
            [float(row[key]) for row in rows] for key in ("H_cm-1", "D_cm-1", "redshift_cm-1", "D_over_H")
        ]
        shift, ratio = isotope_shifts(h, d)
        assert_allclose(shift, expected_shift, atol=1e-9, rtol=0, equal_nan=False)
        assert_allclose(ratio, expected_ratio, atol=1e-12, rtol=0, equal_nan=False)

    def test_invalid_hessian_or_geometry(self):
        xyz = REFERENCE["xyz_angstrom"]
        for bad in (np.eye(8), np.full((9, 9), np.nan), np.triu(np.ones((9, 9)))):
            with assert_raises_regex(ValueError, "Hessian"):
                BentTriatomic(xyz, bad)
        for bad in (np.zeros((2, 3)), np.full((3, 3), np.inf), np.arange(9).reshape(3, 3)):
            with assert_raises_regex(ValueError, "geometry|bent"):
                BentTriatomic(bad, np.eye(9))
        with assert_raises_regex(ValueError, "positive vibrational"):
            BentTriatomic(xyz, -np.eye(9)).spectrum(MASSES["H"])

    def test_invalid_masses(self):
        for bad in ([16, 1], [16, -1, 1], [16, 0, 1], [16, np.inf, 1], [16, 1j, 1]):
            with assert_raises_regex(ValueError, "(?i)masses"):
                self.water.spectrum(bad)

    def test_frequency_crossing_uses_vectors(self):
        crossed = Spectrum(self.d.frequency_cm[::-1], self.d.modes)
        paired = match_modes(self.h, crossed)
        assert_array_equal(paired.frequency_cm, crossed.frequency_cm)
        assert_array_equal(paired.modes, crossed.modes)

    def test_global_assignment_beats_greedy(self):
        # Both first rows prefer column zero. Assigning it to row one gives
        # 0.40 + 0.45 instead of 0.55 + 0.10, with column two fixed.
        basis = np.eye(9, 3)
        modes = np.zeros_like(basis)
        modes[:4] = np.sqrt([[0.55, 0.40, 0], [0.45, 0.10, 0], [0, 0, 1], [0, 0.50, 0]])
        paired = match_modes(Spectrum(self.h.frequency_cm, basis), Spectrum(self.d.frequency_cm, modes))
        assert_array_equal(paired.modes, modes[:, [1, 0, 2]])
        assert_array_equal(paired.frequency_cm, self.d.frequency_cm[[1, 0, 2]])

    def test_ambiguous_assignment(self):
        basis = np.eye(9, 3)
        rotated = basis @ np.array([[1, 1, 0], [1, -1, 0], [0, 0, 1]])
        with assert_raises_regex(ValueError, "Ambiguous"):
            match_modes(Spectrum(self.h.frequency_cm, basis), Spectrum(self.d.frequency_cm, rotated))

    def test_invalid_spectra(self):
        for bad in (np.zeros((9, 3)), np.full((9, 3), np.nan), np.eye(3)):
            with assert_raises_regex(ValueError, "modes"):
                match_modes(self.h, Spectrum(self.d.frequency_cm, bad))
        with assert_raises_regex(ValueError, "No overlap"):
            match_modes(
                Spectrum(self.h.frequency_cm, np.eye(9, 3)), Spectrum(self.d.frequency_cm, np.eye(9)[:, [0, 1, 3]])
            )
        for bad in ([1, 2], [0, 1, 2], [1, 2, np.nan]):
            with assert_raises_regex(ValueError, "frequencies"):
                isotope_shifts(bad, self.d.frequency_cm)
